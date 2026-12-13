"""prepare: turns an analysis export and the source video into a script file.

This is where all the slow and LLM-backed work happens (transcription, alignment, summaries),
once, with every result cached; render then works from the script alone."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from config import Config
from llm.llm_client import LLMClient
from videoexport.align import PartTiming, align_parts, check_against_stored
from videoexport.audio import media_duration
from videoexport.cache import JsonCache
from videoexport.config import VideoConfig
from videoexport.export_model import ExportAnnotation, ExportPart, load_export
from videoexport.script import (SCRIPT_VERSION, Finding, Headline, Opening, Script, ScriptItem, ScriptSource,
                                TranscriptPart, item_link, publication_from_url, save_script)
from videoexport.summariser import Summariser, build_summariser
from videoexport.word_transcriber import TimedWord, transcribe_video_cached

log = logging.getLogger(__name__)

Transcribe = Callable[[Path, Config, JsonCache], list[TimedWord]]


@dataclass
class PrepareReport:
    unplaced: list[tuple[int, str]] = field(default_factory=list)            # (ref, passage)
    failed_fact_checks: list[tuple[int, str]] = field(default_factory=list)  # (ref, passage)
    warnings: list[str] = field(default_factory=list)

    def format(self) -> str:
        lines = []
        if self.unplaced:
            lines.append(f"Left out, as the passage couldn't be found in the audio ({len(self.unplaced)}):")
            lines += [f"  #{ref}: {_short(text)}" for ref, text in self.unplaced]
        if self.failed_fact_checks:
            lines.append(f"Left out, as the fact check failed ({len(self.failed_fact_checks)}):")
            lines += [f"  #{ref}: {_short(text)}" for ref, text in self.failed_fact_checks]
        if self.warnings:
            lines.append(f"Warnings ({len(self.warnings)}):")
            lines += [f"  {w}" for w in self.warnings]
        return "\n".join(lines) if lines else "Nothing was left out."


def run_prepare(export_path: Path, video_path: Path, out_path: Path, config: Config, base_url: str,
                transcribe: Transcribe = transcribe_video_cached,
                client: Optional[LLMClient] = None) -> PrepareReport:
    video_config = VideoConfig.from_config(config)
    cache = JsonCache(Path(video_config.cache_dir))
    export = load_export(export_path)
    report = PrepareReport()

    # Check the LLM can be used before the slow transcription, not after it
    summariser = (Summariser(client, cache, video_config, export.job) if client is not None
                  else build_summariser(config, video_config, cache, export.job))

    words = transcribe(Path(video_path), config, cache)
    parts = list(export.parts)
    timings = align_parts(parts, words, video_config.min_match_ratio)
    report.warnings += check_against_stored(timings, parts, list(export.utterances))
    placed = [t for t in timings if t.start is not None]
    if not placed:
        raise SystemExit("None of the analysed text could be found in the video's audio: "
                         "is it the right video for this analysis?")
    log.info("Placed %d of %d parts in the audio", len(placed), len(parts))

    # Items to show, with the part each comes from
    shown: list[tuple[ExportAnnotation, ExportPart, PartTiming]] = []
    for part, timing in zip(parts, timings):
        for annotation in part.annotations:
            if timing.start is None:
                report.unplaced.append((annotation.ref, part.text))
            elif annotation.type == "CLAIM" and (annotation.fact_check is None
                                                 or annotation.fact_check.status != "complete"):
                report.failed_fact_checks.append((annotation.ref, part.text))
            else:
                shown.append((annotation, part, timing))

    # One card per passage: every item found in a part is shown together, under one headline
    passages: dict[int, list[tuple[ExportAnnotation, ExportPart, PartTiming]]] = {}
    for entry in shown:
        passages.setdefault(entry[1].index, []).append(entry)
    groups = sorted(passages.values(), key=lambda group: group[0][2].end)
    items: list[ScriptItem] = []
    headlines: list[Headline] = []
    for i, group in enumerate(groups, 1):
        refs = [a.ref for a, _, _ in group]
        log.info("Summarising passage %d/%d (items %s)", i, len(groups), ", ".join(f"#{r}" for r in refs))
        quote = group[0][1].text
        summary = summariser.summarise_group([a for a, _, _ in group], [quote])
        report.warnings += summary.warnings
        headlines.append(Headline(items=refs, text=summary.headline, quote=quote))
        for annotation, _, timing in group:
            items.append(_item(annotation, timing, summary.details[annotation.ref], base_url, export.job.id))

    findings = []
    id_to_ref = {a.id: a.ref for a, _, _ in shown}
    for i, f in enumerate(export.findings, 1):
        refs = [id_to_ref[r] for r in f.refs if r in id_to_ref]
        if f.refs and not refs:
            report.warnings.append(f"finding {i} ({f.technique}) rests only on items that were left out, "
                                   f"so it has no passages to show")
        summary, warnings = summariser.summarise_finding(f)
        report.warnings += warnings
        findings.append(Finding(id=f.id, type=f.type, technique=f.technique, summary=summary,
                                full_summary=f.summary, refs=refs))

    # Everything that was said, word by word, for the video's transcript
    shown_refs = {a.ref for a, _, _ in shown}
    transcript = [TranscriptPart(text=part.text, refs=[a.ref for a in part.annotations if a.ref in shown_refs],
                                 words=list(timing.word_starts))
                  for part, timing in zip(parts, timings) if timing.start is not None]

    padding = video_config.trim_padding_seconds
    video_start = max(0.0, min(t.start for t in placed) - padding)
    video_end = min(media_duration(video_path), max(t.end for t in placed) + padding)

    job = export.job
    script = Script(
        script_version=SCRIPT_VERSION, base_url=base_url, job_id=job.id, short_link=video_config.short_link,
        video_start=video_start, video_end=video_end,
        opening=Opening(title=job.title, speakers=job.speakers, date_and_time=job.date_and_time,
                        location=job.location, background=job.background),
        items=sorted(items, key=lambda item: (item.end, item.ref)), headlines=headlines, findings=findings, transcript=transcript,
        dropped={"unplaced": [{"ref": r, "text": t} for r, t in report.unplaced],
                 "failed_fact_checks": [{"ref": r, "text": t} for r, t in report.failed_fact_checks]},
        warnings=report.warnings,
    )
    save_script(script, out_path)
    log.info("Wrote %s: %d items, %d headlines, %d findings", out_path, len(items), len(headlines), len(findings))
    return report


def _item(annotation: ExportAnnotation, timing: PartTiming, summary: str, base_url: str, job_id: str) -> ScriptItem:
    fc = annotation.fact_check
    full_text = annotation.notes
    sources = []
    if fc is not None:
        full_text += f"\n\nFact check: {fc.note}"
        sources = [ScriptSource(publication_from_url(s.url), s.title, s.url) for s in fc.sources]
    return ScriptItem(ref=annotation.ref, type=annotation.type, verdict=fc.verdict if fc else None,
                      start=timing.start, end=timing.end, summary=summary, full_text=full_text,
                      sources=sources, link=item_link(base_url, job_id, annotation.ref))


def _short(text: str, limit: int = 100) -> str:
    return text if len(text) <= limit else text[:limit - 1] + "…"
