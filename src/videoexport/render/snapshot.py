"""Draws screen states as transparent 1920x1080 PNGs, by laying each one out as an HTML page and
screenshotting it in headless Chromium. HTML does the hard part: fitting a lot of text."""
from __future__ import annotations

import hashlib
import logging
import tempfile
from functools import lru_cache
from pathlib import Path

import segno
from jinja2 import Environment, FileSystemLoader, select_autoescape
from markupsafe import Markup

from videoexport.grouping import severity_rank
from videoexport.render.layout import SAFE_STRIP, VIDEO_BOX
from videoexport.render.states import COUNTER_KEYS, ScreenState, Segment, passage_times
from videoexport.script import Headline, Script, ScriptItem, analysis_link

log = logging.getLogger(__name__)

_ROOT = Path(__file__).resolve().parents[3]
_TEMPLATES = Path(__file__).resolve().parents[1] / "templates"
_WEB = _ROOT / "web"

# Colours as the web app uses them (web/css/styles.css: verdict variables, and .anno-mark for types)
_VERDICT_COLOURS = {"established": "var(--green)", "misleading": "var(--amber)",
                    "unsupported": "var(--orange)", "false": "var(--red)"}
_TYPE_COLOURS = {"CLAIM": "rgb(46, 80, 144)", "PREDICTION": "rgb(107, 76, 138)", "COMMITMENT": "rgb(184, 134, 11)",
                 "FALLACY": "rgb(192, 57, 43)", "RHETORIC": "rgb(198, 98, 16)", "TACTIC": "rgb(26, 122, 106)"}
_TYPE_NAMES = {"CLAIM": "Claim", "PREDICTION": "Prediction", "COMMITMENT": "Commitment", "FALLACY": "Fallacy",
               "RHETORIC": "Rhetoric", "TACTIC": "Tactic"}
_COUNTER_LABELS = {"established": "Established", "misleading": "Misleading", "unsupported": "Unsupported",
                   "false": "False claims", "FALLACY": "Fallacies", "RHETORIC": "Rhetoric", "TACTIC": "Tactics",
                   "COMMITMENT": "Commitments", "PREDICTION": "Predictions"}
# Transcript highlights, in the web UI's highlighter colours (web/css/styles.css, .anno-mark), take the
# colour of the passage's most serious item: the one on its top card, which its label comes from
_MARK_RGB = {"false": "192, 57, 43", "misleading": "184, 134, 11", "unsupported": "198, 98, 16",
             "established": "30, 122, 74", "CLAIM": "46, 80, 144", "PREDICTION": "107, 76, 138",
             "COMMITMENT": "184, 134, 11", "FALLACY": "192, 57, 43", "RHETORIC": "198, 98, 16",
             "TACTIC": "26, 122, 106"}
# How many of the latest transcript parts are laid out; the rest are long gone off the top
_TRANSCRIPT_PARTS = 15
# Passages from the speech shown under a finding of the whole-speech review
_MAX_FINDING_PASSAGES = 4

# Text that may be long is drawn at its full size, then made smaller, a pixel at a time, until
# it fits (or reaches the smallest size it is given). Whatever still doesn't fit is reported.
_SHRINK_JS = """() => {
  for (const box of document.querySelectorAll('[data-shrink]')) {
    const smallest = parseFloat(box.dataset.shrink);
    const overflowing = () => [box, ...box.querySelectorAll('.fit')]
      .some(e => e.scrollHeight > e.clientHeight + 1);
    let size = parseFloat(getComputedStyle(box).fontSize);
    while (overflowing() && size > smallest) {
      size -= 1;
      box.style.fontSize = size + 'px';
    }
  }
}"""

_OVERFLOW_JS = """() => [...document.querySelectorAll('.fit')]
    .filter(e => e.scrollHeight > e.clientHeight + 1)
    .map(e => e.dataset.label)"""


def _colour(key: str) -> str:
    return _VERDICT_COLOURS.get(key) or _TYPE_COLOURS.get(key, "var(--ink)")


def _item_colour(item: ScriptItem) -> str:
    return _colour(item.verdict if item.type == "CLAIM" else item.type)


@lru_cache(maxsize=512)
def _qr(link: str) -> Markup:
    return Markup(segno.make(link, error="m").svg_inline(dark="#1a1a2e", light=None, border=0, omitsize=True))


def _mmss(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def _ensure_rgba(path: Path) -> None:
    """Chromium saves a fully opaque screenshot without an alpha channel. Every image must have
    the same format: ffmpeg rebuilds its filters when the format changes partway through the
    image sequence, and drops frames when it does."""
    from PIL import Image
    with Image.open(path) as image:
        if image.mode == "RGBA":
            return
        rgba = image.convert("RGBA")
    rgba.save(path)


def state_key(state: ScreenState) -> str:
    """A stable name for a state's image."""
    text = repr((state.mode, state.passage, state.words, state.counts, sorted(state.highlighted), state.finding))
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


class Snapshotter:
    def __init__(self) -> None:
        env = Environment(loader=FileSystemLoader(str(_TEMPLATES)), autoescape=select_autoescape(["html"]))
        self._template = env.get_template("frame.html")
        self.warnings: list[str] = []

    def __enter__(self) -> "Snapshotter":
        from playwright.sync_api import sync_playwright
        self._playwright = sync_playwright().start()
        self._browser = self._playwright.chromium.launch()
        self._page = self._browser.new_page(viewport={"width": 1920, "height": 1080}, device_scale_factor=1)
        self._tmp = tempfile.TemporaryDirectory(prefix="toothcomb-frames-")
        self._html = Path(self._tmp.name) / "frame.html"
        return self

    def __exit__(self, *exc) -> None:
        self._browser.close()
        self._playwright.stop()
        self._tmp.cleanup()

    def render(self, state: ScreenState, script: Script, out: Path, opening_seconds: float = 0.0) -> list[str]:
        """Draw one state to a PNG. Returns a warning for each piece of text that doesn't fit.
        opening_seconds (the opening card's length) turns source times into times in the output video."""
        self._html.write_text(self._template.render(**self._context(state, script, opening_seconds)))
        self._page.goto(self._html.as_uri())
        self._page.evaluate("document.fonts.ready")
        self._page.evaluate(_SHRINK_JS)
        overflowing = self._page.evaluate(_OVERFLOW_JS)
        self._page.screenshot(path=str(out), omit_background=True)
        _ensure_rgba(Path(out))
        return [f"{label} doesn't fit on screen" for label in overflowing]

    def render_all(self, segments: list[Segment], script: Script, out_dir: Path,
                   opening_seconds: float = 0.0) -> dict[ScreenState, Path]:
        """Draw each distinct state once. Overflow warnings are collected in self.warnings."""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        paths: dict[ScreenState, Path] = {}
        distinct = list(dict.fromkeys(s.state for s in segments))
        for i, state in enumerate(distinct, 1):
            if i % 50 == 0 or i == len(distinct):
                log.info("Drawn %d/%d screens", i, len(distinct))
            path = out_dir / f"{state_key(state)}.png"
            for warning in self.render(state, script, path, opening_seconds):
                if warning not in self.warnings:
                    self.warnings.append(warning)
            paths[state] = path
        return paths

    def _context(self, state: ScreenState, script: Script, opening_seconds: float = 0.0) -> dict:
        items = {item.ref: item for item in script.items}
        counts = dict(state.counts)
        o = script.opening
        link = analysis_link(script.base_url, script.job_id)

        def output_time(item: ScriptItem) -> str:
            """When an item was said, as a time in the finished video (after the opening card)."""
            return _mmss(opening_seconds + item.start - script.video_start)

        left, top, width, height = VIDEO_BOX
        context = {
            "styles_css": (_WEB / "css" / "styles.css").as_uri(),
            "video_css": (_TEMPLATES / "video.css").as_uri(),
            "fonts": (_WEB / "fonts").as_uri(),
            "layout": {"left": left, "top": top, "width": width, "height": height, "safe": SAFE_STRIP},
            "state": state, "script": script, "items": items,
            "qr": _qr, "colour": _item_colour, "type_name": lambda t: _TYPE_NAMES.get(t, t.title()),
            "label": _item_label,
            "analysis_link": link, "link_text": script.short_link or link,
            "meta": " · ".join(x for x in (o.speakers, o.location, o.date_and_time) if x),
            "counters": [{"label": _COUNTER_LABELS[key], "count": counts.get(key, 0), "colour": _colour(key),
                          "highlighted": key in state.highlighted} for key in COUNTER_KEYS],
            "passage": None, "finding": None, "transcript": [],
        }
        if state.mode == "main":
            context["transcript"] = _transcript(state, script, items)
        if state.passage is not None:
            headline = script.headlines[state.passage]
            shown = _most_serious_first([items[ref] for ref in headline.items if ref in items])
            label, _, text = headline.text.partition(": ")
            if not text:
                label, text = "", headline.text
            verdict = label.split()[0].lower() if label.endswith(" CLAIM") else label
            context["passage"] = {
                "quote": headline.quote, "label": label, "text": text, "colour": _colour(verdict),
                "items": shown, "time": output_time(min(shown, key=lambda i: i.start)) if shown else "",
                "link": shown[0].link if shown else link,
            }
        if state.finding is not None:
            f = script.findings[state.finding]
            context["finding"] = {"type": f.type, "technique": f.technique, "summary": f.summary,
                                  "colour": _colour(f.type),
                                  "passages": _finding_passages(f.refs, script, items, output_time)}
        return context


def _transcript(state: ScreenState, script: Script, items: dict[int, ScriptItem]) -> list[dict]:
    """The latest parts of the transcript, as far as has been said. A part is highlighted once
    its passage has appeared; the passage on screen now is the active one."""
    shown_refs: set[int] = set()
    active_refs: set[int] = set()
    if state.passage is not None:
        order = [i for _, i in passage_times(script, lambda t: t)]
        for i in order[:order.index(state.passage) + 1]:
            shown_refs.update(script.headlines[i].items)
        active_refs = set(script.headlines[state.passage].items)

    said, remaining = [], state.words
    for part in script.transcript:
        if remaining <= 0:
            break
        words = part.text.split()[:remaining]
        remaining -= len(words)
        refs = [r for r in part.refs if r in items]
        marked = bool(refs) and len(words) == len(part.words) and any(r in shown_refs for r in refs)
        said.append({"text": " ".join(words), "marked": marked, "active": marked and any(r in active_refs for r in refs),
                     "refs": refs if marked else [], "rgb": _mark_rgb([items[r] for r in refs]), "current": False})
    if said:
        said[-1]["current"] = True
    return said[-_TRANSCRIPT_PARTS:]


def _most_serious_first(items: list[ScriptItem]) -> list[ScriptItem]:
    return sorted(items, key=lambda item: severity_rank(item.type, item.verdict))


def _mark_rgb(items: list[ScriptItem]) -> str:
    if not items:
        return _MARK_RGB["CLAIM"]
    top = _most_serious_first(items)[0]
    return _MARK_RGB.get(top.verdict if top.type == "CLAIM" else top.type, _MARK_RGB["CLAIM"])


def _item_label(item: ScriptItem) -> str:
    return f"{item.verdict} claim" if item.type == "CLAIM" and item.verdict else _TYPE_NAMES.get(item.type, item.type)


def _finding_passages(refs: list[int], script: Script, items: dict[int, ScriptItem],
                      output_time) -> list[tuple[str, str, ScriptItem]]:
    """(time, quote, item) for each passage a finding rests on, once each, in the order they were said.
    An item that is in no passage (its headline was deleted) is shown with no quote."""
    passage_of: dict[int, Headline] = {ref: h for h in script.headlines for ref in h.items}
    shown, seen = [], set()
    for ref in sorted((r for r in refs if r in items), key=lambda r: items[r].start):
        headline = passage_of.get(ref)
        if headline is not None and id(headline) in seen:
            continue
        if headline is not None:
            seen.add(id(headline))
        shown.append((output_time(items[ref]), headline.quote if headline else "", items[ref]))
    return shown[:_MAX_FINDING_PASSAGES]
