import json
import wave

import numpy as np
import pytest

from domain.llm_usage import LLMResponse
from videoexport.prepare import run_prepare
from videoexport.script import load_script
from videoexport.word_transcriber import TimedWord

BASE = "https://toothcomb.example"


class _Config:
    def __init__(self, tmp_path):
        self.values = {"video.cache_dir": str(tmp_path / "cache"), "llm.provider": "subscription"}

    def get(self, key, default=None):
        return self.values.get(key, default)


class FakeClient:
    """Answers every summary request with a reply covering exactly the refs it was asked about."""

    def __init__(self):
        self.calls = 0

    def send(self, prompt):
        self.calls += 1
        request = json.loads(prompt.user_prompt)
        if "finding" in request:
            return LLMResponse(text=json.dumps({"summary": "Short finding."}))
        details = {str(item["ref"]): f"Detail {item['ref']}." for item in request["items"]}
        return LLMResponse(text=json.dumps({"headline": "it was wrong", "details": details}))


def _claim(ref, verdict="false", failed=False):
    fc = {"status": "failed", "verdict": None, "note": "search failed", "sources": []} if failed else \
        {"status": "complete", "verdict": verdict, "note": f"fact check {ref}",
         "sources": [{"url": "https://www.bbc.co.uk/n/1", "title": "Jobs"}]}
    return {"id": f"a{ref}", "ref": ref, "type": "CLAIM", "notes": f"notes {ref}", "fact_check": fc}


def _export(tmp_path):
    data = {
        "format_version": 1,
        "job": {"id": "job", "title": "A Speech", "speakers": "Jo", "date_and_time": "2026-01-01",
                "location": "Davos", "background": "bg", "analysis_date": "2026-01-02", "timed": False},
        "utterances": [{"seq": 1, "text": "x", "offset_seconds": None}],
        "parts": [
            {"index": 0, "utterance_seq": 1, "text": "We built the wall.", "annotations": [_claim(1)]},
            {"index": 1, "utterance_seq": 1, "text": "Words that were never said aloud at all.",
             "annotations": [_claim(2)]},
            {"index": 2, "utterance_seq": 1, "text": "Mexico paid for it.", "annotations": [_claim(3, failed=True)]},
            {"index": 3, "utterance_seq": 1, "text": "Then we cut taxes.",
             "annotations": [{"id": "a4", "ref": 4, "type": "RHETORIC", "notes": "notes 4", "fact_check": None}]},
        ],
        "review": {"findings": [
            {"id": "f1", "type": "FALLACY", "technique": "t", "summary": "s1", "refs": ["a1", "a2"], "excerpt": None},
            {"id": "f2", "type": "TACTIC", "technique": "t", "summary": "s2", "refs": ["a2", "a3"], "excerpt": None},
        ]},
    }
    path = tmp_path / "export.json"
    path.write_text(json.dumps(data))
    return path


def _video(tmp_path, seconds=20):
    path = tmp_path / "speech.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(np.zeros(seconds * 16000, dtype=np.int16).tobytes())
    return path


def _transcribe(start=5.0):
    words = "we built the wall mexico paid for it then we cut taxes".split()
    timed = [TimedWord(w, start + i * 0.5, start + (i + 1) * 0.5) for i, w in enumerate(words)]
    return lambda video, config, cache: timed


@pytest.fixture
def prepared(tmp_path):
    out = tmp_path / "script.yaml"
    report = run_prepare(_export(tmp_path), _video(tmp_path), out, _Config(tmp_path), BASE,
                         transcribe=_transcribe(), client=FakeClient())
    return report, load_script(out)


def test_prepare_writes_loadable_script(prepared):
    _, script = prepared
    items = {i.ref: i for i in script.items}
    assert sorted(items) == [1, 4]
    assert (items[1].start, items[1].end) == (5.0, 7.0)      # "we built the wall"
    assert (items[4].start, items[4].end) == (9.0, 11.0)     # "then we cut taxes"
    assert items[1].summary == "Detail 1." and items[1].verdict == "false"
    assert items[1].link == f"{BASE}/#job/1"
    assert items[1].sources[0].publication == "bbc.co.uk"
    assert "notes 1" in items[1].full_text and "fact check 1" in items[1].full_text
    assert script.opening.title == "A Speech"
    assert [h.items for h in script.headlines] == [[1], [4]]
    assert script.headlines[0].text == "FALSE CLAIM: it was wrong"
    assert script.headlines[1].text == "RHETORIC: it was wrong"
    assert [h.quote for h in script.headlines] == ["We built the wall.", "Then we cut taxes."]


def test_failed_fact_check_reported_and_left_out(prepared):
    report, script = prepared
    assert report.failed_fact_checks == [(3, "Mexico paid for it.")]
    assert script.dropped["failed_fact_checks"] == [{"ref": 3, "text": "Mexico paid for it."}]
    assert 3 not in [i.ref for i in script.items]


def test_unplaced_reported_and_left_out(prepared):
    report, script = prepared
    assert report.unplaced == [(2, "Words that were never said aloud at all.")]
    assert script.dropped["unplaced"] == [{"ref": 2, "text": "Words that were never said aloud at all."}]


def test_trim_points_from_placed_parts(prepared):
    _, script = prepared
    # First placed part starts at 5.0, last ends at 11.0; padding 2s; audio is 20s long
    assert (script.video_start, script.video_end) == (3.0, 13.0)


def test_trim_end_capped_at_audio_length(tmp_path):
    out = tmp_path / "script.yaml"
    run_prepare(_export(tmp_path), _video(tmp_path, seconds=12), out, _Config(tmp_path), BASE,
                transcribe=_transcribe(start=5.0), client=FakeClient())
    assert load_script(out).video_end == 12.0


def test_findings_keep_placed_refs_only(prepared):
    report, script = prepared
    assert [(f.id, f.refs, f.summary, f.full_summary) for f in script.findings] == [
        ("f1", [1], "Short finding.", "s1"), ("f2", [], "Short finding.", "s2")]
    assert any("finding 2" in w for w in report.warnings)


def test_report_format_lists_everything(prepared):
    report, _ = prepared
    text = report.format()
    assert "#2" in text and "never said aloud" in text
    assert "#3" in text and "Mexico paid for it." in text


def test_second_run_uses_cache(tmp_path):
    client = FakeClient()
    for _ in range(2):
        run_prepare(_export(tmp_path), _video(tmp_path), tmp_path / "s.yaml", _Config(tmp_path), BASE,
                    transcribe=_transcribe(), client=client)
    assert client.calls == 4   # two headline groups and two findings, the first time only


def test_one_card_per_passage_with_all_its_items(tmp_path):
    # items 1 and 4 come from passages said 4s apart: each passage keeps its own card,
    # and a passage with several items shows them all on one card
    export = _export(tmp_path)
    data = json.loads(export.read_text())
    data["parts"][0]["annotations"].append({"id": "a5", "ref": 5, "type": "RHETORIC", "notes": "notes 5",
                                            "fact_check": None})
    export.write_text(json.dumps(data))
    out = tmp_path / "script.yaml"
    run_prepare(export, _video(tmp_path), out, _Config(tmp_path), BASE, transcribe=_transcribe(), client=FakeClient())
    script = load_script(out)
    assert [(h.items, h.quote) for h in script.headlines] == [([1, 5], "We built the wall."),
                                                               ([4], "Then we cut taxes.")]
    assert script.headlines[0].text.startswith("FALSE CLAIM: ")


def test_prediction_with_verdict_survives_render_checks(tmp_path):
    # Toothcomb checks predictions whose timeframe has passed, so they can carry a verdict
    export = _export(tmp_path)
    data = json.loads(export.read_text())
    data["parts"][3]["annotations"] = [{"id": "a4", "ref": 4, "type": "PREDICTION", "notes": "notes 4",
                                        "fact_check": {"status": "complete", "verdict": "false", "note": "n",
                                                       "sources": []}}]
    export.write_text(json.dumps(data))
    out = tmp_path / "script.yaml"
    run_prepare(export, _video(tmp_path), out, _Config(tmp_path), BASE, transcribe=_transcribe(), client=FakeClient())
    items = {i.ref: i for i in load_script(out).items}
    assert (items[4].type, items[4].verdict) == ("PREDICTION", "false")


def test_transcript_has_every_spoken_part_with_word_times(prepared):
    _, script = prepared
    assert [(t.text, t.refs, t.words) for t in script.transcript] == [
        ("We built the wall.", [1], [5.0, 5.5, 6.0, 6.5]),
        # said, but its claim's fact check failed, so it shows no item
        ("Mexico paid for it.", [], [7.0, 7.5, 8.0, 8.5]),
        ("Then we cut taxes.", [4], [9.0, 9.5, 10.0, 10.5]),
    ]   # "Words that were never said aloud at all." isn't in the audio, so it isn't shown
