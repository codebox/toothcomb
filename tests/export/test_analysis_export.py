import json

import pytest

from db.sqlite_database import SQLiteDatabase
from domain.analysed_text import Annotation, AnnotationType
from domain.job import Job
from domain.transcript import Utterance
from domain.types import AnalysisResultId, AnnotationId, JobId, JobStatus, UtteranceId
from export.analysis_export import FORMAT_VERSION, ExportError, build_export

JOB = JobId("job-1")


@pytest.fixture
def db(tmp_path):
    return SQLiteDatabase(str(tmp_path / "test.db"))


def _make_job(db, is_transcribed=True, status=JobStatus.COMPLETE):
    config = {
        "id": JOB, "title": "A Speech",
        "context": {"speakers": "Jo Bloggs", "date_and_time": "2026-01-01 10:00", "location": "Davos",
                    "background": "Annual meeting", "analysis_date": "2026-01-02"},
        "source": {"type": "mp3" if is_transcribed else "file", "path": "x"},
        "is_transcribed": is_transcribed,
    }
    db.create_job(Job(id=JOB, title="A Speech", config=json.dumps(config)))
    db.update_job_status(JOB, status)


def _utterance(db, seq, text="words", offset=0.0, failed=False):
    utt_id = UtteranceId(f"utt-{seq}")
    db.create_utterance(Utterance(id=utt_id, speaker="", text=text, seq=seq, job_id=JOB,
                                  offset_seconds=offset))
    if failed:
        db.fail_utterance_analysis(utt_id, "boom")
    else:
        db.complete_utterance_analysis(utt_id, "")
    return utt_id


def _part(db, utt_id, result_id, seq, text, annotations=()):
    db.create_analysis_result(AnalysisResultId(result_id), utt_id, seq=seq, corrected_text=text)
    for ann in annotations:
        db.create_annotation(ann, AnalysisResultId(result_id))


def _claim(ann_id):
    return Annotation(id=AnnotationId(ann_id), type=AnnotationType.CLAIM, notes=f"note {ann_id}",
                      fact_check_query="q", job_id=JOB)


def _rhetoric(ann_id):
    return Annotation(id=AnnotationId(ann_id), type=AnnotationType.RHETORIC, notes=f"note {ann_id}", job_id=JOB)


def _refs(export):
    return {a["id"]: a["ref"] for p in export["parts"] for a in p["annotations"]}


def test_refusing_incomplete_job(db):
    _make_job(db, status=JobStatus.ANALYSING)
    with pytest.raises(ExportError, match="complete"):
        build_export(db, JOB)


def test_unknown_job_refused(db):
    with pytest.raises(ExportError, match="no job"):
        build_export(db, JobId("nope"))


def test_job_details_and_format_version(db):
    _make_job(db)
    export = build_export(db, JOB)
    assert export["format_version"] == FORMAT_VERSION == 1
    assert export["job"] == {"id": JOB, "title": "A Speech", "speakers": "Jo Bloggs",
                             "date_and_time": "2026-01-01 10:00", "location": "Davos",
                             "background": "Annual meeting", "analysis_date": "2026-01-02", "timed": True}


def test_refs_skip_failed_utterances(db):
    _make_job(db)
    u1 = _utterance(db, 1)
    _part(db, u1, "ar-1", 1, "first", [_claim("a"), _rhetoric("b")])
    u2 = _utterance(db, 2, failed=True)
    # A failed utterance can be left holding parts from an earlier attempt; the web UI skips them
    _part(db, u2, "ar-2", 1, "stale", [_claim("stale")])
    u3 = _utterance(db, 3)
    _part(db, u3, "ar-3", 1, "third", [_claim("c")])

    export = build_export(db, JOB)

    assert _refs(export) == {"a": 1, "b": 2, "c": 3}
    assert [p["text"] for p in export["parts"]] == ["first", "third"]


def test_part_spanning_utterances_listed_once(db):
    _make_job(db)
    u1 = _utterance(db, 1)
    _part(db, u1, "ar-1", 1, "one")
    _part(db, u1, "ar-2", 2, "two")
    u2 = _utterance(db, 2)
    _part(db, u2, "ar-3", 1, "three, carried over from utterance one")

    export = build_export(db, JOB)

    assert [(p["index"], p["utterance_seq"], p["text"]) for p in export["parts"]] == [
        (0, 1, "one"), (1, 1, "two"), (2, 2, "three, carried over from utterance one")]


def test_completed_fact_check_exported_with_sources(db):
    _make_job(db)
    u1 = _utterance(db, 1)
    _part(db, u1, "ar-1", 1, "text", [_claim("a")])
    db.complete_fact_check(AnnotationId("a"), "false", "It fell.",
                           citations=[{"url": "https://www.bbc.co.uk/x", "title": "Jobs data"}])

    ann = build_export(db, JOB)["parts"][0]["annotations"][0]

    assert ann == {"id": "a", "ref": 1, "type": "CLAIM", "notes": "note a",
                   "fact_check": {"status": "complete", "verdict": "false", "note": "It fell.",
                                  "sources": [{"url": "https://www.bbc.co.uk/x", "title": "Jobs data"}]}}


def test_failed_fact_check_exported_as_failed(db):
    _make_job(db)
    u1 = _utterance(db, 1)
    _part(db, u1, "ar-1", 1, "text", [_claim("a")])
    db.fail_fact_check(AnnotationId("a"), "search failed")

    fc = build_export(db, JOB)["parts"][0]["annotations"][0]["fact_check"]

    assert fc == {"status": "failed", "verdict": None, "note": "search failed", "sources": []}


def test_annotation_without_fact_check_has_null(db):
    _make_job(db)
    u1 = _utterance(db, 1)
    _part(db, u1, "ar-1", 1, "text", [_rhetoric("b")])
    assert build_export(db, JOB)["parts"][0]["annotations"][0]["fact_check"] is None


def test_timed_job_keeps_offsets(db):
    _make_job(db, is_transcribed=True)
    _utterance(db, 1, text="hello", offset=12.5)
    assert build_export(db, JOB)["utterances"] == [{"seq": 1, "text": "hello", "offset_seconds": 12.5}]


def test_untimed_job_has_null_offsets(db):
    _make_job(db, is_transcribed=False)
    _utterance(db, 1, text="hello", offset=0.0)
    export = build_export(db, JOB)
    assert export["job"]["timed"] is False
    assert export["utterances"] == [{"seq": 1, "text": "hello", "offset_seconds": None}]


def test_review_refs_are_annotation_ids(db):
    _make_job(db)
    u1 = _utterance(db, 1)
    _part(db, u1, "ar-1", 1, "text", [_claim("a"), _claim("b")])
    finding = {"id": "f1", "type": "FALLACY", "technique": "Contradiction", "summary": "Says both.",
               "refs": ["a", "b"], "excerpt": None}
    db.complete_review(JOB, json.dumps({"job_id": JOB, "findings": [finding], "failed": False}))

    assert build_export(db, JOB)["review"] == {"findings": [finding]}


def test_no_review_is_null(db):
    _make_job(db)
    assert build_export(db, JOB)["review"] is None
