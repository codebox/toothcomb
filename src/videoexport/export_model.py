"""Reads the analysis export written by `make export` (src/export/analysis_export.py)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

SUPPORTED_FORMAT_VERSION = 1


@dataclass(frozen=True)
class ExportJob:
    id: str
    title: str
    speakers: str
    date_and_time: str
    location: str
    background: str
    analysis_date: str
    timed: bool


@dataclass(frozen=True)
class ExportSource:
    url: str
    title: str


@dataclass(frozen=True)
class ExportFactCheck:
    status: str               # "complete" or "failed"
    verdict: Optional[str]    # established / misleading / unsupported / false; None when failed
    note: str
    sources: tuple[ExportSource, ...]


@dataclass(frozen=True)
class ExportAnnotation:
    id: str
    ref: int
    type: str                 # CLAIM, PREDICTION, COMMITMENT, FALLACY, RHETORIC, TACTIC
    notes: str
    fact_check: Optional[ExportFactCheck]


@dataclass(frozen=True)
class ExportPart:
    index: int
    utterance_seq: int
    text: str
    annotations: tuple[ExportAnnotation, ...]


@dataclass(frozen=True)
class ExportUtterance:
    seq: int
    text: str
    offset_seconds: Optional[float]


@dataclass(frozen=True)
class ExportFinding:
    id: str
    type: str
    technique: str
    summary: str
    refs: tuple[str, ...]     # annotation ids
    excerpt: Optional[str]


@dataclass(frozen=True)
class ExportData:
    job: ExportJob
    utterances: tuple[ExportUtterance, ...]
    parts: tuple[ExportPart, ...]
    findings: tuple[ExportFinding, ...]


def load_export(path: Path) -> ExportData:
    data = json.loads(Path(path).read_text())
    version = data.get("format_version")
    if version != SUPPORTED_FORMAT_VERSION:
        raise ValueError(f"unsupported format_version {version}, expected {SUPPORTED_FORMAT_VERSION}")

    return ExportData(
        job=ExportJob(**data["job"]),
        utterances=tuple(ExportUtterance(**u) for u in data["utterances"]),
        parts=tuple(_part(p) for p in data["parts"]),
        findings=tuple(_finding(f) for f in (data.get("review") or {}).get("findings", [])),
    )


def _part(p: dict) -> ExportPart:
    return ExportPart(index=p["index"], utterance_seq=p["utterance_seq"], text=p["text"],
                      annotations=tuple(_annotation(a) for a in p["annotations"]))


def _annotation(a: dict) -> ExportAnnotation:
    fc = a.get("fact_check")
    fact_check = None
    if fc is not None:
        fact_check = ExportFactCheck(status=fc["status"], verdict=fc.get("verdict"), note=fc.get("note", ""),
                                     sources=tuple(ExportSource(s.get("url", ""), s.get("title", ""))
                                                   for s in fc.get("sources", [])))
    return ExportAnnotation(id=a["id"], ref=a["ref"], type=a["type"], notes=a["notes"], fact_check=fact_check)


def _finding(f: dict) -> ExportFinding:
    return ExportFinding(id=f["id"], type=f["type"], technique=f.get("technique", ""), summary=f["summary"],
                         refs=tuple(f.get("refs", [])), excerpt=f.get("excerpt"))
