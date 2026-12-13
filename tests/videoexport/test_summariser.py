import json

import pytest

from domain.llm_usage import LLMResponse
from llm.rate_limit_tracker import RateLimitThrottled
from videoexport.cache import JsonCache
from videoexport.config import VideoConfig
from videoexport.export_model import ExportAnnotation, ExportFactCheck, ExportFinding, ExportJob
from videoexport.summariser import Summariser, build_summariser

JOB = ExportJob(id="j", title="A Speech", speakers="Jo", date_and_time="2026-01-01", location="Davos",
                background="", analysis_date="2026-01-02", timed=True)


class FakeClient:
    """Returns the queued replies in order (the last one repeats), recording each prompt."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.prompts = []

    def send(self, prompt):
        self.prompts.append(prompt)
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        return LLMResponse(text=reply if isinstance(reply, str) else json.dumps(reply))


def _claim(ref, verdict="false"):
    return ExportAnnotation(id=f"a{ref}", ref=ref, type="CLAIM", notes=f"notes {ref}",
                            fact_check=ExportFactCheck("complete", verdict, f"fact check {ref}", ()))


def _summariser(tmp_path, client, **config):
    return Summariser(client, JsonCache(tmp_path / "cache"), VideoConfig(**config), JOB,
                      sleep=lambda seconds: None)


def _reply(headline="Unemployment fell, it did not rise", **details):
    return {"headline": headline, "details": details}


def test_headline_gets_label_and_details_keyed_by_ref(tmp_path):
    client = FakeClient(_reply(**{"84": "It fell by 2%.", "85": "Also wrong."}))

    summary = _summariser(tmp_path, client).summarise_group([_claim(84), _claim(85, "misleading")], ["text"])

    assert summary.headline == "FALSE CLAIM: Unemployment fell, it did not rise"
    assert summary.details == {84: "It fell by 2%.", 85: "Also wrong."}
    assert summary.warnings == []
    sent = client.prompts[0]
    assert "fact check 84" in sent.user_prompt and "notes 85" in sent.user_prompt


def test_over_limit_retried_then_accepted(tmp_path):
    client = FakeClient(_reply(**{"84": "x" * 500}), _reply(**{"84": "y" * 300}))

    summary = _summariser(tmp_path, client).summarise_group([_claim(84)], ["text"])

    assert summary.details[84] == "y" * 300
    assert len(client.prompts) == 2
    assert "500" in client.prompts[1].user_prompt   # the retry says how long it was


def test_over_limit_twice_is_trimmed_with_warning(tmp_path):
    long = " ".join(["word"] * 100)   # 499 characters
    client = FakeClient(_reply(**{"84": long}))

    summary = _summariser(tmp_path, client, summary_attempts=2).summarise_group([_claim(84)], ["text"])

    assert len(summary.details[84]) <= 400
    assert summary.details[84].endswith("…")
    assert summary.details[84][:-1].split() == ["word"] * len(summary.details[84][:-1].split())
    assert len(summary.warnings) == 1 and "#84" in summary.warnings[0]
    assert len(client.prompts) == 2


def test_long_headline_trimmed_including_label(tmp_path):
    client = FakeClient(_reply(headline=" ".join(["word"] * 40), **{"84": "ok"}))

    summary = _summariser(tmp_path, client, summary_attempts=1).summarise_group([_claim(84)], ["text"])

    assert summary.headline.startswith("FALSE CLAIM: ")
    assert len(summary.headline) <= 90


def test_missing_ref_in_reply_is_retried(tmp_path):
    client = FakeClient(_reply(**{"99": "wrong ref"}), _reply(**{"84": "right"}))
    summary = _summariser(tmp_path, client).summarise_group([_claim(84)], ["text"])
    assert summary.details == {84: "right"} and len(client.prompts) == 2


def test_cached_group_not_resent(tmp_path):
    client = FakeClient(_reply(**{"84": "ok"}))
    _summariser(tmp_path, client).summarise_group([_claim(84)], ["text"])
    again = _summariser(tmp_path, client).summarise_group([_claim(84)], ["text"])
    assert again.details == {84: "ok"}
    assert len(client.prompts) == 1


def test_changed_limit_misses_cache(tmp_path):
    client = FakeClient(_reply(**{"84": "ok"}))
    _summariser(tmp_path, client).summarise_group([_claim(84)], ["text"])
    _summariser(tmp_path, client, detail_max_chars=200).summarise_group([_claim(84)], ["text"])
    assert len(client.prompts) == 2


def test_rate_limit_waits_and_retries(tmp_path):
    waits = []
    client = FakeClient(RateLimitThrottled("limit", retry_in_seconds=30), _reply(**{"84": "ok"}))
    summariser = Summariser(client, JsonCache(tmp_path), VideoConfig(), JOB, sleep=waits.append)

    assert summariser.summarise_group([_claim(84)], ["text"]).details == {84: "ok"}
    assert waits == [30]


def test_finding_summary(tmp_path):
    client = FakeClient({"summary": "Says both things."})
    finding = ExportFinding(id="f", type="FALLACY", technique="Contradiction", summary="Long summary",
                            refs=("a1",), excerpt=None)

    summary, warnings = _summariser(tmp_path, client).summarise_finding(finding)

    assert summary == "Says both things." and warnings == []
    assert "Long summary" in client.prompts[0].user_prompt


class _Config:
    def __init__(self, values):
        self.values = values

    def get(self, key, default=None):
        return self.values.get(key, default)


def test_refuses_api_provider_without_opt_in(tmp_path):
    with pytest.raises(SystemExit, match="LLM__PROVIDER=subscription"):
        build_summariser(_Config({"llm.provider": "api"}), VideoConfig(), JsonCache(tmp_path), JOB)


def test_api_provider_allowed_with_opt_in(tmp_path):
    config = _Config({"llm.provider": "api", "llm.anthropic.api_key": "x", "llm.anthropic.max_retries": 1,
                      "llm.anthropic.request_timeout": 10})
    assert isinstance(build_summariser(config, VideoConfig(allow_api=True), JsonCache(tmp_path), JOB), Summariser)


def test_subscription_provider_allowed(tmp_path):
    summariser = build_summariser(_Config({"llm.provider": "subscription"}), VideoConfig(), JsonCache(tmp_path), JOB)
    assert isinstance(summariser, Summariser)


def test_request_gives_target_lengths_under_the_limits(tmp_path):
    client = FakeClient(_reply(**{"84": "ok"}))
    _summariser(tmp_path, client).summarise_group([_claim(84)], ["text"])
    limits = json.loads(client.prompts[0].user_prompt)["limits"]
    assert limits["headline_characters"] == 90 - len("FALSE CLAIM") - 2
    assert limits["aim_for_headline_characters"] == int(0.75 * limits["headline_characters"])
    assert limits["aim_for_detail_characters"] == 300
