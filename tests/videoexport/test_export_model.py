import json

import pytest

from config import Config
from videoexport.config import VideoConfig
from videoexport.export_model import (ExportAnnotation, ExportData, ExportFactCheck, ExportFinding,
                                      ExportSource, load_export)


def _export(**overrides):
    data = {
        "format_version": 1,
        "job": {"id": "job-1", "title": "A Speech", "speakers": "Jo", "date_and_time": "2026-01-01",
                "location": "Davos", "background": "bg", "analysis_date": "2026-01-02", "timed": True},
        "utterances": [{"seq": 1, "text": "hello there", "offset_seconds": 1.5}],
        "parts": [{"index": 0, "utterance_seq": 1, "text": "Hello there.",
                   "annotations": [
                       {"id": "a", "ref": 7, "type": "CLAIM", "notes": "n",
                        "fact_check": {"status": "complete", "verdict": "false", "note": "fc",
                                       "sources": [{"url": "https://x.org/1", "title": "T"}]}},
                       {"id": "b", "ref": 8, "type": "RHETORIC", "notes": "r", "fact_check": None}]}],
        "review": {"findings": [{"id": "f", "type": "FALLACY", "technique": "t", "summary": "s",
                                 "refs": ["a", "b"], "excerpt": None}]},
    }
    data.update(overrides)
    return data


def _write(tmp_path, data):
    path = tmp_path / "export.json"
    path.write_text(json.dumps(data))
    return path


def test_loads_round_trip(tmp_path):
    export = load_export(_write(tmp_path, _export()))

    assert isinstance(export, ExportData)
    assert export.job.title == "A Speech" and export.job.timed is True
    assert export.utterances[0].offset_seconds == 1.5
    claim, rhetoric = export.parts[0].annotations
    assert claim == ExportAnnotation(id="a", ref=7, type="CLAIM", notes="n",
                                     fact_check=ExportFactCheck(status="complete", verdict="false", note="fc",
                                                                sources=(ExportSource("https://x.org/1", "T"),)))
    assert rhetoric.fact_check is None
    assert export.findings == (ExportFinding(id="f", type="FALLACY", technique="t", summary="s",
                                             refs=("a", "b"), excerpt=None),)


def test_null_review_gives_no_findings(tmp_path):
    assert load_export(_write(tmp_path, _export(review=None))).findings == ()


def test_rejects_other_format_version(tmp_path):
    with pytest.raises(ValueError, match="unsupported format_version 2, expected 1"):
        load_export(_write(tmp_path, _export(format_version=2)))


def test_video_config_defaults(tmp_path):
    vc = VideoConfig.from_config(Config(str(tmp_path / "missing.yaml")))
    assert vc.headline_max_chars == 90
    assert vc.allow_api is False
    assert vc.summary_model == "claude-sonnet-5-5"
    assert vc.cache_dir == "work/video-cache"


def test_video_config_reads_values(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("video:\n  headline_max_chars: 70\n  base_url: https://example.org\n")
    vc = VideoConfig.from_config(Config(str(path)))
    assert vc.headline_max_chars == 70
    assert vc.base_url == "https://example.org"
    assert vc.detail_max_chars == 400


def test_prepare_needs_base_url(tmp_path, monkeypatch, capsys):
    from videoexport.__main__ import main
    monkeypatch.chdir(tmp_path)  # no resources/config.yaml here, so no base_url
    assert main(["prepare", "e.json", "v.mp4", "-o", "s.yaml"]) == 2
    assert "base URL" in capsys.readouterr().err


def test_render_reports_script_mistakes(tmp_path, monkeypatch, capsys):
    from videoexport.__main__ import main
    monkeypatch.chdir(tmp_path)
    (tmp_path / "s.yaml").write_text("script_version: 1\n")
    assert main(["render", "s.yaml", "v.mp4", "-o", "o.mp4"]) == 1
    assert "is missing 'items'" in capsys.readouterr().err


def test_render_says_where_the_youtube_chapters_are(tmp_path, monkeypatch, capsys):
    from videoexport.__main__ import main
    import videoexport.render.compose as compose

    def fake_render(script, video, out, config):
        compose.youtube_chapters_path(out).write_text("0:00 Introduction\n")
        return []

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(compose, "run_render", fake_render)
    assert main(["render", "s.yaml", "v.mp4", "-o", "o.mp4"]) == 0
    assert "YouTube description: o-youtube-chapters.txt" in capsys.readouterr().out
