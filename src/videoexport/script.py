"""The script file: everything render needs, written by prepare and edited by hand in between.

It is the contract between prepare and render. Times are in seconds of the source video; an
item appears on screen at its `end`, when the passage it comes from has been said."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

import yaml

SCRIPT_VERSION = 1
ITEM_TYPES = ("CLAIM", "PREDICTION", "COMMITMENT", "FALLACY", "RHETORIC", "TACTIC")
VERDICTS = ("established", "misleading", "unsupported", "false")

_HEADER = """\
# Toothcomb video script, written by `make video-prepare` and read by `make video-render`.
# Edit it freely: delete items, reword headlines and summaries, change times (seconds of the
# source video; an item appears at its `end`), reorder findings. Render checks it and lists any
# mistakes. The `dropped` and `warnings` sections are for reference only: render ignores them.
# The `transcript` is the speech as the video shows it, with the time each word was said: a
# corrected word is fine, but each word of a part's text needs one time in its `words`.
"""


class ScriptError(Exception):
    pass


@dataclass(frozen=True)
class ScriptSource:
    publication: str
    title: str
    url: str


@dataclass(frozen=True)
class ScriptItem:
    ref: int
    type: str
    verdict: Optional[str]
    start: float
    end: float
    summary: str
    full_text: str
    sources: list[ScriptSource]
    link: str


@dataclass(frozen=True)
class Headline:
    """One analysed passage: what was said (quote), the verdict on it (text) and its items."""
    items: list[int]
    text: str
    quote: str = ""


@dataclass(frozen=True)
class Finding:
    id: str
    type: str
    technique: str
    summary: str
    full_summary: str
    refs: list[int]


@dataclass(frozen=True)
class TranscriptPart:
    """A stretch of the speech as it is shown in the video's transcript: its text, the items found
    in it (refs) and, for each word of the text (split on spaces), when it was said."""
    text: str
    refs: list[int]
    words: list[float]


@dataclass(frozen=True)
class Opening:
    title: str
    speakers: str
    date_and_time: str
    location: str
    background: str


@dataclass(frozen=True)
class Script:
    script_version: int
    base_url: str
    job_id: str
    short_link: str
    video_start: float
    video_end: float
    opening: Opening
    items: list[ScriptItem]
    headlines: list[Headline]
    findings: list[Finding]
    transcript: list[TranscriptPart] = field(default_factory=list)
    dropped: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def publication_from_url(url: str) -> str:
    host = urlparse(url).hostname or ""
    return host[4:] if host.startswith("www.") else host


def item_link(base_url: str, job_id: str, ref: int) -> str:
    return f"{base_url.rstrip('/')}/#{job_id}/{ref}"


def analysis_link(base_url: str, job_id: str) -> str:
    return f"{base_url.rstrip('/')}/#{job_id}"


def headline_time(headline: Headline, items_by_ref: dict[int, ScriptItem]) -> float:
    return max(items_by_ref[ref].end for ref in headline.items)


# ── saving ──

def save_script(script: Script, path: Path) -> None:
    data = _rounded(dataclasses.asdict(script))
    for part in data["transcript"]:
        part["words"] = _OneLine(part["words"])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = yaml.dump(data, Dumper=_Dumper, sort_keys=False, allow_unicode=True, default_flow_style=False, width=100)
    path.write_text(_HEADER + "\n" + body)


class _OneLine(list):
    """A list written on one line, such as a transcript part's word times."""


class _Dumper(yaml.SafeDumper):
    pass


_Dumper.add_representer(_OneLine, lambda dumper, data: dumper.represent_sequence(
    "tag:yaml.org,2002:seq", data, flow_style=True))


def _rounded(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 2)
    if isinstance(value, dict):
        return {k: _rounded(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_rounded(v) for v in value]
    return value


# ── loading ──

def load_script(path: Path) -> Script:
    try:
        data = yaml.safe_load(Path(path).read_text())
    except yaml.YAMLError as e:
        raise ScriptError(f"{path} is not valid YAML: {e}") from e
    if not isinstance(data, dict):
        raise ScriptError(f"{path} doesn't look like a video script")

    errors: list[str] = []
    top = _fields(data, "the script", ["script_version", "base_url", "job_id", "video_start", "video_end",
                                         "opening", "items", "headlines", "findings"], errors)
    if errors:
        raise ScriptError("\n".join(errors))

    if top["script_version"] != SCRIPT_VERSION:
        errors.append(f"unknown script_version {top['script_version']} (this tool reads version {SCRIPT_VERSION})")
    video_start = _seconds(top["video_start"], "video_start", errors)
    video_end = _seconds(top["video_end"], "video_end", errors)
    if video_start is None or video_end is None:
        video_start = video_end = None
    elif video_start >= video_end:
        errors.append(f"video_start {_mmss(video_start)} is not before video_end {_mmss(video_end)}")

    opening_data = _fields(top["opening"] or {}, "opening",
                           ["title", "speakers", "date_and_time", "location", "background"], errors)
    items = [item for raw in _list(top["items"], "items", errors) if (item := _item(raw, errors)) is not None]
    headlines = [h for i, raw in enumerate(_list(top["headlines"], "headlines", errors), 1)
                 if (h := _headline(raw, i, errors))]
    findings = [f for i, raw in enumerate(_list(top["findings"], "findings", errors), 1)
                if (f := _finding(raw, i, errors))]
    transcript = [t for i, raw in enumerate(_list(data.get("transcript"), "transcript", errors), 1)
                  if (t := _transcript_part(raw, i, errors))]

    seen: set[int] = set()
    for item in items:
        if item.ref in seen:
            errors.append(f"item #{item.ref} appears more than once")
        seen.add(item.ref)
        if video_start is None:
            continue
        if item.end < video_start:
            errors.append(f"item #{item.ref} at {_mmss(item.end)} is before video_start {_mmss(video_start)}")
        if item.end > video_end:
            errors.append(f"item #{item.ref} at {_mmss(item.end)} is after video_end {_mmss(video_end)}")
    for i, headline in enumerate(headlines, 1):
        if not headline.items:
            errors.append(f"headline {i} has no items")
        for ref in headline.items:
            if ref not in seen:
                errors.append(f"headline {i} refers to item #{ref}, which isn't in items")
    for i, finding in enumerate(findings, 1):
        for ref in finding.refs:
            if ref not in seen:
                errors.append(f"finding {i} refers to item #{ref}, which isn't in items")

    if errors:
        raise ScriptError("\n".join(errors))

    return Script(script_version=top["script_version"], base_url=top["base_url"], job_id=top["job_id"],
                  short_link=data.get("short_link") or "", video_start=video_start, video_end=video_end,
                  opening=Opening(**{k: str(v or "") for k, v in opening_data.items()}),
                  items=items, headlines=headlines, findings=findings, transcript=transcript,
                  dropped=data.get("dropped") or {}, warnings=data.get("warnings") or [])


def _fields(raw: Any, where: str, names: list[str], errors: list[str]) -> dict:
    if not isinstance(raw, dict):
        errors.append(f"{where} should be a set of fields")
        return {}
    missing = [n for n in names if n not in raw]
    for name in missing:
        errors.append(f"{where} is missing '{name}'")
    return {} if missing else {n: raw[n] for n in names}


def _item(raw: Any, errors: list[str]) -> Optional[ScriptItem]:
    where = f"item #{raw.get('ref', '?')}" if isinstance(raw, dict) else "an item"
    f = _fields(raw, where, ["ref", "type", "verdict", "start", "end", "summary", "full_text", "sources", "link"],
                errors)
    if not f:
        return None
    if f["verdict"] is False:   # a bare `false` in YAML is a boolean
        f["verdict"] = "false"
    ok = True
    if f["type"] not in ITEM_TYPES:
        errors.append(f"{where} has unknown type '{f['type']}' (expected one of {', '.join(ITEM_TYPES)})")
        ok = False
    elif f["type"] == "CLAIM" and f["verdict"] not in VERDICTS:
        errors.append(f"{where} has unknown verdict '{f['verdict']}' (expected one of {', '.join(VERDICTS)})")
        ok = False
    elif f["type"] == "PREDICTION" and f["verdict"] not in (None, *VERDICTS):
        # predictions whose timeframe has passed are fact-checked like claims
        errors.append(f"{where} has unknown verdict '{f['verdict']}' (expected one of {', '.join(VERDICTS)})")
        ok = False
    elif f["type"] not in ("CLAIM", "PREDICTION") and f["verdict"] is not None:
        errors.append(f"{where} is a {f['type']}, so it can't have a verdict")
        ok = False
    ref = _whole(f["ref"])
    if ref is None:
        errors.append(f"an item has ref '{_shown(f['ref'])}', which is not a whole number")
        ok = False
    start = _seconds(f["start"], f"{where}: start", errors)
    end = _seconds(f["end"], f"{where}: end", errors)
    if start is None or end is None:
        ok = False
    sources = []
    for s in f["sources"] or []:
        sf = _fields(s, f"a source of {where}", ["publication", "title", "url"], errors)
        if not sf:
            ok = False
            continue
        sources.append(ScriptSource(str(sf["publication"] or ""), str(sf["title"] or ""), str(sf["url"] or "")))
    if not ok:
        return None
    return ScriptItem(ref=ref, type=f["type"], verdict=f["verdict"], start=start,
                      end=end, summary=str(f["summary"]), full_text=str(f["full_text"] or ""),
                      sources=sources, link=str(f["link"]))


def _headline(raw: Any, number: int, errors: list[str]) -> Optional[Headline]:
    f = _fields(raw, f"headline {number}", ["items", "text"], errors)
    if not f:
        return None
    return Headline(items=_refs(f["items"], f"headline {number}", errors), text=str(f["text"]),
                    quote=_shown(raw.get("quote")))


def _finding(raw: Any, number: int, errors: list[str]) -> Optional[Finding]:
    where = f"finding {number}"
    f = _fields(raw, where, ["id", "type", "technique", "summary", "full_summary", "refs"], errors)
    if not f:
        return None
    if f["type"] not in ITEM_TYPES:
        errors.append(f"{where} has unknown type '{f['type']}' (expected one of {', '.join(ITEM_TYPES)})")
        return None
    return Finding(id=str(f["id"]), type=f["type"], technique=str(f["technique"] or ""), summary=str(f["summary"]),
                   full_summary=str(f["full_summary"] or ""), refs=_refs(f["refs"], where, errors))


def _transcript_part(raw: Any, number: int, errors: list[str]) -> Optional[TranscriptPart]:
    """Refs to items that have been deleted are kept: render ignores them."""
    where = f"transcript part {number}"
    f = _fields(raw, where, ["text", "refs", "words"], errors)
    if not f:
        return None
    text = _shown(f["text"])
    times = [_seconds(t, f"{where}: word {i}", errors) for i, t in enumerate(_list(f["words"], where, errors), 1)]
    if None in times:
        return None
    if len(times) != len(text.split()):
        errors.append(f"{where} has {len(text.split())} words but {len(times)} word times")
        return None
    return TranscriptPart(text=text, refs=_refs(f["refs"], where, errors), words=times)


def _shown(value: Any) -> str:
    return "" if value is None else str(value)


def _seconds(value: Any, where: str, errors: list[str]) -> Optional[float]:
    """A time in seconds, as written by prepare. Anything else (such as '0:07') is reported."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            pass
    errors.append(f"{where} '{_shown(value)}' is not a number of seconds")
    return None


def _whole(value: Any) -> Optional[int]:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value)
    return None


def _list(value: Any, where: str, errors: list[str]) -> list:
    if value is None:
        return []
    if not isinstance(value, list):
        errors.append(f"{where} should be a list")
        return []
    return value


def _refs(value: Any, where: str, errors: list[str]) -> list[int]:
    refs = []
    for raw in _list(value, f"{where}: items", errors):
        ref = _whole(raw)
        if ref is None:
            errors.append(f"{where}: item '{_shown(raw)}' is not a whole number")
        else:
            refs.append(ref)
    return refs


def _mmss(seconds: float) -> str:
    seconds = int(round(seconds))
    return f"{seconds // 60:02d}:{seconds % 60:02d}"
