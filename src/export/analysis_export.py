"""Exports a finished analysis to a self-contained, versioned dict (written out as JSON).

The video tool (src/videoexport) reads only this export, never the database, so the format
here is the contract between the two. Bump FORMAT_VERSION when it changes incompatibly.
"""
from __future__ import annotations

from db.database import Database
from domain.analysed_text import AnalysedPart, Annotation
from domain.transcript import Utterance
from domain.types import AnalysisStatus, AnnotationId, FactCheckStatus, JobId, JobStatus, UtteranceId

FORMAT_VERSION = 1


class ExportError(Exception):
    pass


def build_export(database: Database, job_id: JobId) -> dict:
    job = database.get_job(job_id)
    if job is None:
        raise ExportError(f"There is no job with id {job_id}")
    if job.status != JobStatus.COMPLETE:
        raise ExportError(f"Job {job_id} is {job.status.value}: only complete jobs can be exported")

    config = job.config_data
    context = config.get("context", {})
    timed = bool(config.get("is_transcribed", False))

    utterances = sorted(database.get_utterances(job_id), key=lambda u: u.seq)
    parts_by_utterance = {u.id: database.get_analysed_parts(u.id) for u in utterances}
    refs = assign_refs(utterances, parts_by_utterance)

    parts = []
    for utt in utterances:
        if not _shown_in_web_ui(utt, parts_by_utterance):
            continue
        for part in parts_by_utterance[utt.id]:
            parts.append({
                "index": len(parts),
                "utterance_seq": utt.seq,
                "text": part.corrected_text,
                "annotations": [_annotation(a, refs[a.id]) for a in part.annotations],
            })

    return {
        "format_version": FORMAT_VERSION,
        "job": {
            "id": job.id,
            "title": job.title,
            "speakers": context.get("speakers", ""),
            "date_and_time": context.get("date_and_time", ""),
            "location": context.get("location", ""),
            "background": context.get("background", ""),
            "analysis_date": context.get("analysis_date", ""),
            "timed": timed,
        },
        "utterances": [
            {"seq": u.seq, "text": u.text, "offset_seconds": u.offset_seconds if timed else None}
            for u in utterances
        ],
        "parts": parts,
        "review": _review(database.get_review(job_id)),
    }


def assign_refs(utterances: list[Utterance],
                parts_by_utterance: dict[UtteranceId, list[AnalysedPart]]) -> dict[AnnotationId, int]:
    """The reference number of each annotation, as the web UI shows it in the margin and uses
    in deep links (#<job id>/<ref>).

    Mirrors the numbering in web/ts/view/marginalia.ts (the loop over utterances in render):
    keep the two in step, or the video's numbers and QR codes stop matching the online analysis.
    """
    refs: dict[AnnotationId, int] = {}
    for utt in sorted(utterances, key=lambda u: u.seq):
        if not _shown_in_web_ui(utt, parts_by_utterance):
            continue
        for part in parts_by_utterance[utt.id]:
            for annotation in part.annotations:
                refs[annotation.id] = len(refs) + 1
    return refs


def _shown_in_web_ui(utt: Utterance, parts_by_utterance: dict[UtteranceId, list[AnalysedPart]]) -> bool:
    return utt.analysis_status != AnalysisStatus.FAILED and bool(parts_by_utterance.get(utt.id))


def _annotation(annotation: Annotation, ref: int) -> dict:
    return {
        "id": annotation.id,
        "ref": ref,
        "type": annotation.type.value,
        "notes": annotation.notes,
        "fact_check": _fact_check(annotation),
    }


def _fact_check(annotation: Annotation) -> dict | None:
    status = annotation.fact_check_status
    if status == FactCheckStatus.COMPLETE:
        return {
            "status": "complete",
            "verdict": annotation.fact_check_verdict,
            "note": annotation.fact_check_note or "",
            "sources": [{"url": c.get("url", ""), "title": c.get("title", "")}
                        for c in annotation.fact_check_citations or []],
        }
    if status == FactCheckStatus.FAILED:
        return {"status": "failed", "verdict": None, "note": annotation.fact_check_note or "", "sources": []}
    return None


def _review(review_data: dict | None) -> dict | None:
    if not review_data or review_data.get("failed") or not review_data.get("findings"):
        return None
    return {"findings": review_data["findings"]}
