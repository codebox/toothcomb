"""Has the LLM write the on-screen text: a headline for each group of items, a short summary of
each item's detail, and a short version of each review finding, all within configured lengths.

Every result is cached, so re-running prepare only calls the LLM for what has changed."""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from config import Config
from domain.llm_response_error import LLMResponseError
from domain.prompt import Prompt
from llm.client_factory import build_claude_client, uses_claude_subscription
from llm.json_utils import parse_llm_json
from llm.llm_client import LLMClient
from llm.rate_limit_tracker import RateLimitThrottled
from videoexport.cache import JsonCache
from videoexport.config import VideoConfig
from videoexport.export_model import ExportAnnotation, ExportFinding, ExportJob
from videoexport.grouping import most_serious_label

log = logging.getLogger(__name__)

_PROMPTS_DIR = Path("resources/prompts")
_MAX_TOKENS = 4096


@dataclass(frozen=True)
class GroupSummary:
    headline: str                 # including its label, e.g. "FALSE CLAIM: ..."
    details: dict[int, str]       # by ref
    warnings: list[str] = field(default_factory=list)


def build_summariser(config: Config, video_config: VideoConfig, cache: JsonCache, context: ExportJob) -> "Summariser":
    if not uses_claude_subscription(config) and not video_config.allow_api:
        raise SystemExit("video prepare uses your Claude plan: set LLM__PROVIDER=subscription "
                         "(or video.allow_api: true)")
    client = build_claude_client(config, video_config.summary_model, max_tokens=_MAX_TOKENS)
    return Summariser(client, cache, video_config, context)


class Summariser:
    def __init__(self, client: LLMClient, cache: JsonCache, config: VideoConfig, context: ExportJob,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self._client = client
        self._cache = cache
        self._config = config
        self._context = context
        self._sleep = sleep
        self._group_prompt = (_PROMPTS_DIR / "video_summary.txt").read_text()
        self._finding_prompt = (_PROMPTS_DIR / "video_finding_summary.txt").read_text()

    def summarise_group(self, items: list[ExportAnnotation], part_texts: list[str]) -> GroupSummary:
        label = most_serious_label([(a.type, a.fact_check.verdict if a.fact_check else None) for a in items])
        limits = {"headline": self._config.headline_max_chars - len(label) - 2}
        limits.update({_detail_key(a.ref): self._config.detail_max_chars for a in items})
        payload = {
            "speech": self._speech(),
            "limits": {"headline_characters": limits["headline"],
                       "aim_for_headline_characters": _target(limits["headline"]),
                       "detail_characters_per_item": self._config.detail_max_chars,
                       "aim_for_detail_characters": _target(self._config.detail_max_chars)},
            "passage": " ".join(part_texts),
            "items": [_item(a) for a in items],
        }
        refs = [a.ref for a in items]

        def parse(text: str) -> dict[str, str]:
            data = parse_llm_json(text, ["headline", "details"], context="Video summary: ")
            details = data["details"] if isinstance(data["details"], dict) else {}
            missing = [ref for ref in refs if not str(details.get(str(ref), "")).strip()]
            if missing:
                raise LLMResponseError(f"no details for refs {missing}", text)
            texts = {"headline": _strip_label(str(data["headline"]).strip(), label)}
            texts.update({_detail_key(ref): str(details[str(ref)]).strip() for ref in refs})
            return texts

        texts, warnings = self._cached("group", self._group_prompt, payload, limits, parse)
        return GroupSummary(headline=f"{label}: {texts['headline']}",
                            details={ref: texts[_detail_key(ref)] for ref in refs},
                            warnings=warnings)

    def summarise_finding(self, finding: ExportFinding) -> tuple[str, list[str]]:
        limits = {"summary": self._config.finding_max_chars}
        payload = {
            "speech": self._speech(),
            "limits": {"summary_characters": limits["summary"], "aim_for_summary_characters": _target(limits["summary"])},
            "finding": {"type": finding.type, "technique": finding.technique, "summary": finding.summary},
        }

        def parse(text: str) -> dict[str, str]:
            data = parse_llm_json(text, ["summary"], context="Video finding summary: ")
            return {"summary": str(data["summary"]).strip()}

        texts, warnings = self._cached("finding", self._finding_prompt, payload, limits, parse)
        return texts["summary"], warnings

    def _speech(self) -> dict:
        c = self._context
        return {"title": c.title, "speakers": c.speakers, "date_and_time": c.date_and_time, "location": c.location}

    def _cached(self, kind: str, system: str, payload: dict, limits: dict[str, int],
                parse: Callable[[str], dict[str, str]]) -> tuple[dict[str, str], list[str]]:
        key = self._cache.key(kind, system, self._config.summary_model, json.dumps(limits, sort_keys=True),
                              json.dumps(payload, sort_keys=True, ensure_ascii=False))
        cached = self._cache.get(key)
        if cached is not None:
            return cached["texts"], cached["warnings"]
        texts, warnings = self._ask(system, payload, limits, parse)
        self._cache.put(key, {"texts": texts, "warnings": warnings})
        return texts, warnings

    def _ask(self, system: str, payload: dict, limits: dict[str, int],
             parse: Callable[[str], dict[str, str]]) -> tuple[dict[str, str], list[str]]:
        """Ask until every text fits its limit, up to summary_attempts times, telling the model
        what was too long each time. Whatever is still too long after that is cut to fit."""
        request = json.dumps(payload, indent=1, ensure_ascii=False)
        feedback = ""
        texts = None
        last_reply = ""
        for _ in range(self._config.summary_attempts):
            last_reply = self._send(Prompt(system, request + feedback))
            try:
                texts = parse(last_reply)
            except LLMResponseError as e:
                log.warning("Unusable summary reply, asking again: %s", e.reason)
                feedback = f"\n\nYour previous reply could not be used ({e.reason}). Reply with JSON in the shape described."
                continue
            over = {name: len(text) for name, text in texts.items() if len(text) > limits[name]}
            if not over:
                return texts, []
            log.info("Summary too long (%s), asking again", ", ".join(f"{n} {c} chars" for n, c in over.items()))
            feedback = ("\n\nYour previous reply was too long: "
                        + "; ".join(f"{_describe(name)} was {chars} characters, but the limit is {limits[name]}"
                                    for name, chars in over.items())
                        + ". Write it again, shorter.")

        if texts is None:
            raise LLMResponseError(f"no usable summary after {self._config.summary_attempts} attempts", last_reply)

        warnings = []
        for name, text in list(texts.items()):
            if len(text) > limits[name]:
                texts[name] = _trim(text, limits[name])
                warnings.append(f"{_describe(name)} was still {len(text)} characters after "
                                f"{self._config.summary_attempts} attempts, so it was cut to {limits[name]}")
        return texts, warnings

    def _send(self, prompt: Prompt) -> str:
        while True:
            try:
                return self._client.send(prompt).text
            except RateLimitThrottled as e:
                wait = e.retry_in_seconds or 30
                log.warning("Claude usage limit reached, waiting %.0fs before trying again", wait)
                self._sleep(wait)


def _item(a: ExportAnnotation) -> dict:
    item = {"ref": a.ref, "type": a.type, "notes": a.notes}
    if a.fact_check:
        item["verdict"] = a.fact_check.verdict
        item["fact_check"] = a.fact_check.note
    return item


def _target(limit: int) -> int:
    """The length to ask for: models overshoot, so aim well under the hard limit."""
    return int(0.75 * limit)


def _detail_key(ref: int) -> str:
    return f"#{ref}"


def _describe(name: str) -> str:
    return f"the detail for {name}" if name.startswith("#") else f"the {name}"


def _strip_label(headline: str, label: str) -> str:
    """The label is added in code; drop it if the model wrote it anyway."""
    if headline.upper().startswith(label):
        headline = headline[len(label):].lstrip(" :-")
    return headline


def _trim(text: str, limit: int) -> str:
    cut = text[:limit - 1]
    if " " in cut:
        cut = cut[:cut.rfind(" ")]
    return cut.rstrip(" ,;:.") + "…"
