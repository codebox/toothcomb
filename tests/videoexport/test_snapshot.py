import pytest

pytest.importorskip("playwright")
from PIL import Image

from videoexport.render.layout import VIDEO_BOX
from videoexport.render.snapshot import Snapshotter
from videoexport.render.states import COUNTER_KEYS, ScreenState, Segment
from videoexport.script import Finding, Headline, Opening, Script, ScriptItem, ScriptSource, TranscriptPart

COUNTS = tuple((k, 0) for k in COUNTER_KEYS)
LONG_QUOTE = ("We are lifting up forgotten communities, creating exciting new opportunities, and helping every "
              "American find their path to the American dream, the dream of a great job, a safe home and a better "
              "life for their children, and we are doing it faster than anyone thought was possible.")


def _item(ref, summary="The speaker said unemployment fell. It rose by 2% over the period.", type="CLAIM",
          verdict="false"):
    return ScriptItem(ref=ref, type=type, verdict=verdict if type == "CLAIM" else None, start=10.0, end=14.0,
                      summary=summary, full_text="",
                      sources=[ScriptSource("bbc.co.uk", "Jobs figures", "https://www.bbc.co.uk/n/1")],
                      link=f"https://toothcomb.example/#job/{ref}")


def _script(items=None, quote="Unemployment is the lowest it has been in decades.", transcript=None):
    items = items or [_item(84)]
    if transcript is None:
        transcript = [TranscriptPart("Thank you all for coming.", [], [1.0, 1.5, 2.0, 2.5, 3.0]),
                      TranscriptPart(quote, [i.ref for i in items], [10.0 + 0.3 * k for k in range(len(quote.split()))])]
    return Script(script_version=1, base_url="https://toothcomb.example", job_id="job", short_link="",
                  video_start=0.0, video_end=100.0,
                  opening=Opening("A Speech", "Jo Bloggs", "1 January 2026", "Davos", "Some background."),
                  items=items, headlines=[Headline([i.ref for i in items], "FALSE CLAIM: it rose", quote)],
                  findings=[Finding("f", "FALLACY", "Contradiction", "Says both things.", "", [84])],
                  transcript=transcript)


def _state(mode="main", passage=0, finding=None, words=None):
    if words is None:
        words = 100 if mode == "main" else 0
    return ScreenState(mode=mode, passage=passage if mode == "main" else None, words=words, counts=COUNTS,
                       highlighted=frozenset(), finding=finding)


ALL_MODES = (("opening", None), ("main", None), ("ending", 0), ("closing", None))


@pytest.fixture(scope="module")
def snapshotter():
    with Snapshotter() as s:
        yield s


def test_png_is_1920x1080_with_transparent_hole_for_the_video(snapshotter, tmp_path):
    snapshotter.render(_state(), _script(), tmp_path / "main.png")
    snapshotter.render(_state(mode="opening"), _script(), tmp_path / "opening.png")

    left, top, width, height = VIDEO_BOX
    main = Image.open(tmp_path / "main.png")
    assert main.size == (1920, 1080) and main.mode == "RGBA"
    assert main.getpixel((left + width // 2, top + height // 2))[3] == 0     # the video shows through here
    assert main.getpixel((left + width + 2, top + height // 2))[3] == 255    # and nowhere else
    assert main.getpixel((960, 600))[3] == 255
    assert Image.open(tmp_path / "opening.png").getpixel((left + width // 2, top + height // 2))[3] == 255


def test_bottom_strip_left_clear_of_text(snapshotter, tmp_path):
    for mode, finding in ALL_MODES:
        snapshotter.render(_state(mode=mode, finding=finding), _script(), tmp_path / f"{mode}.png")
        strip = Image.open(tmp_path / f"{mode}.png").convert("RGB").crop((0, 1080 - 108, 1920, 1080))
        assert len(strip.getcolors(maxcolors=4) or [None] * 5) == 1, mode   # one flat colour: nothing drawn


def test_overflow_reported(snapshotter, tmp_path):
    script = _script([_item(84, summary="word " * 3000)])
    warnings = snapshotter.render(_state(), script, tmp_path / "long.png")
    assert len(warnings) == 1 and "#84" in warnings[0]


def test_normal_text_fits(snapshotter, tmp_path):
    assert snapshotter.render(_state(), _script(), tmp_path / "ok.png") == []


def test_long_transcript_fits(snapshotter, tmp_path):
    # the transcript scrolls: older text goes off the top, so it never counts as not fitting
    parts = [TranscriptPart(LONG_QUOTE, [], [float(k) for k in range(len(LONG_QUOTE.split()))])] * 12
    assert snapshotter.render(_state(words=10_000), _script(transcript=parts), tmp_path / "long.png") == []


def test_six_findings_with_long_summaries_fit(snapshotter, tmp_path):
    summary = ("The speaker said the US economy had suffered years of stagnation before his presidency. Real GDP "
               "grew every year from 2010 to 2016, and unemployment fell from about 10% to about 4.7%. The "
               "recovery was slower than average, but stagnation overstates it, by a long way.")
    items = [_item(ref, summary=summary) for ref in range(1, 7)]
    assert snapshotter.render(_state(), _script(items, quote=LONG_QUOTE), tmp_path / "six.png") == []


def test_every_mode_renders(snapshotter, tmp_path):
    for mode, finding in ALL_MODES:
        warnings = snapshotter.render(_state(mode=mode, finding=finding), _script(), tmp_path / f"{mode}.png")
        assert warnings == [], mode


def test_main_screen_before_first_passage_renders(snapshotter, tmp_path):
    assert snapshotter.render(_state(passage=None), _script(), tmp_path / "empty.png") == []


def test_identical_states_drawn_once(snapshotter, tmp_path):
    a, b = _state(), _state(passage=None)
    segments = [Segment(0, 1, a), Segment(1, 2, b), Segment(2, 3, a)]

    paths = snapshotter.render_all(segments, _script(), tmp_path)

    assert set(paths) == {a, b}
    assert len(list(tmp_path.glob("*.png"))) == 2


def test_qr_code_drawn_at_full_size(snapshotter, tmp_path):
    snapshotter.render(_state(), _script(), tmp_path / "main.png")
    image = Image.open(tmp_path / "main.png").convert("RGB")
    # Find the dark modules top right, where the QR code sits
    dark = [(x, y) for x in range(1500, 1920, 2) for y in range(0, 400, 2) if sum(image.getpixel((x, y))) < 150]
    width = max(x for x, _ in dark) - min(x for x, _ in dark)
    assert width >= 110


def test_every_screen_saved_as_rgba(snapshotter, tmp_path):
    # ffmpeg rebuilds its filters (and drops frames) if the image format changes mid-sequence,
    # and Chromium saves fully opaque screenshots as RGB
    for mode, finding in ALL_MODES:
        snapshotter.render(_state(mode=mode, finding=finding), _script(), tmp_path / f"{mode}.png")
        assert Image.open(tmp_path / f"{mode}.png").mode == "RGBA", mode


def test_passage_shows_verdict_and_every_item(snapshotter):
    items = [_item(84), _item(85, type="RHETORIC")]
    context = snapshotter._context(_state(), _script(items), opening_seconds=20.0)
    passage = context["passage"]
    assert (passage["label"], passage["text"]) == ("FALSE CLAIM", "it rose")
    assert [i.ref for i in passage["items"]] == [84, 85]
    assert passage["link"] == "https://toothcomb.example/#job/84"
    # item 84 starts at 10.0s in the source; the output has a 20s opening card before the trimmed video
    assert passage["time"] == "00:30"


def test_finding_passage_time_is_time_in_output_video(snapshotter):
    context = snapshotter._context(_state(mode="ending", finding=0), _script(), opening_seconds=20.0)
    time, quote, item = context["finding"]["passages"][0]
    assert (time, quote, item.ref) == ("00:30", "Unemployment is the lowest it has been in decades.", 84)


# ── the transcript ──

def _transcript(snapshotter, state, script):
    return snapshotter._context(state, script)["transcript"]


def test_transcript_shows_only_the_words_said_so_far(snapshotter):
    lines = _transcript(snapshotter, _state(passage=None, words=7), _script())
    assert [(p["text"], p["marked"], p["current"]) for p in lines] == [
        ("Thank you all for coming.", False, False), ("Unemployment is", False, True)]


def test_passage_highlighted_once_it_appears_with_its_refs(snapshotter):
    items = [_item(84), _item(85, type="RHETORIC")]
    before = _transcript(snapshotter, _state(passage=None), _script(items))[-1]
    assert not before["marked"] and before["refs"] == []
    after = _transcript(snapshotter, _state(passage=0), _script(items))[-1]
    assert after["marked"] and after["active"] and after["current"]
    assert after["refs"] == [84, 85]
    assert after["rgb"] == "192, 57, 43"        # false claim red, as in the web UI


def test_earlier_passage_stays_highlighted_but_not_active(snapshotter):
    items = [_item(84), _item(85, type="RHETORIC")]
    items[1] = ScriptItem(85, "RHETORIC", None, 20.0, 24.0, "s", "", [], "l")
    script = _script(items, transcript=[TranscriptPart("One two.", [84], [10.0, 11.0]),
                                        TranscriptPart("Three four.", [85], [20.0, 21.0])])
    script = Script(**{**script.__dict__, "headlines": [Headline([84], "FALSE CLAIM: a"),
                                                        Headline([85], "RHETORIC: b")]})
    first, second = _transcript(snapshotter, _state(passage=1), script)
    assert first["marked"] and not first["active"] and not first["current"]
    assert second["marked"] and second["active"]


def test_cards_ordered_most_serious_first(snapshotter):
    # the ranking the headline's label comes from: an established claim goes below rhetoric
    items = [_item(84, verdict="established"), _item(85, type="RHETORIC"), _item(86, verdict="misleading")]
    context = snapshotter._context(_state(), _script(items))
    assert [i.ref for i in context["passage"]["items"]] == [86, 85, 84]


def test_highlight_takes_the_colour_of_the_top_card(snapshotter):
    def rgb(items):
        return _transcript(snapshotter, _state(), _script(items))[-1]["rgb"]
    assert rgb([_item(84, verdict="established"), _item(85, type="RHETORIC")]) == "198, 98, 16"   # rhetoric
    assert rgb([_item(84, type="RHETORIC"), _item(85, type="FALLACY")]) == "192, 57, 43"         # fallacy
    assert rgb([_item(84, verdict="established"), _item(85, verdict="misleading")]) == "184, 134, 11"
    assert rgb([_item(84, verdict="established")]) == "30, 122, 74"


def test_deleted_item_not_shown_in_transcript(snapshotter):
    script = _script([_item(84)], transcript=[TranscriptPart("One two.", [84, 99], [10.0, 11.0])])
    assert _transcript(snapshotter, _state(), script)[-1]["refs"] == [84]


def test_title_always_on_screen_with_branding_under_the_qr_caption(snapshotter, tmp_path):
    for mode, finding, passage in (("main", None, 0), ("main", None, None), ("ending", 0, None)):
        state = _state(mode=mode, finding=finding, passage=passage)
        assert snapshotter.render(state, _script(), tmp_path / "t.png") == [], mode
        layout = snapshotter._page.evaluate("""() => {
            const title = document.querySelector('.corner-title'), qr = document.querySelector('.scan svg'),
                  brand = document.querySelector('.scan figcaption .branding');
            return {title: title && title.textContent.trim(), titleAboveQr: title && qr &&
                    title.getBoundingClientRect().bottom <= qr.getBoundingClientRect().top,
                    brandRightOfQr: brand && qr && brand.getBoundingClientRect().left >= qr.getBoundingClientRect().right}
        }""")
        assert layout == {"title": "A Speech", "titleAboveQr": True, "brandRightOfQr": True}, (mode, passage)
