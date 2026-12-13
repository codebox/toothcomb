import pytest

from videoexport.config import VideoConfig
from videoexport.render.chapters import Chapter, ffmetadata, video_chapters, youtube_chapters
from videoexport.render.states import build_states
from videoexport.script import Finding, Headline, Opening, Script, ScriptItem

CONFIG = VideoConfig(card_base_seconds=5.0, card_seconds_per_word=0.0, closing_seconds=8.0)
OPEN_S = 5.0


def _item(ref, end, verdict="false"):
    return ScriptItem(ref=ref, type="CLAIM", verdict=verdict, start=end - 2, end=end, summary="s", full_text="",
                      sources=[], link="")


def _script(headlines, items, findings=(), video_end=200.0):
    return Script(script_version=1, base_url="b", job_id="j", short_link="", video_start=0.0, video_end=video_end,
                  opening=Opening("A Speech", "", "", "", ""), items=items, headlines=headlines,
                  findings=list(findings))


def _chapters(script):
    _, timeline = build_states(script, CONFIG)
    return video_chapters(script, timeline), timeline


def test_a_chapter_for_each_passage_between_opening_and_ending():
    items = [_item(1, 30.0), _item(2, 60.0, verdict="established")]
    script = _script([Headline([1], "FALSE CLAIM: it rose"), Headline([2], "ESTABLISHED CLAIM: right")], items,
                     findings=[Finding("f", "FALLACY", "t", "s", "", [1])])
    chapters, timeline = _chapters(script)
    main_end = OPEN_S + 200.0
    assert [(c.start, c.title) for c in chapters] == [
        (0.0, "Introduction"),
        (OPEN_S + 30.0, "False claim: it rose"),
        (OPEN_S + 60.0, "Established claim: right"),
        (main_end, "Review of the whole speech"),
        (main_end + timeline.ending_seconds, "Full analysis"),
    ]
    assert [c.notable for c in chapters] == [True, True, False, True, True]


def test_no_review_chapter_without_findings():
    chapters, _ = _chapters(_script([Headline([1], "FALSE CLAIM: x")], [_item(1, 30.0)]))
    assert "Review of the whole speech" not in [c.title for c in chapters]


def test_passages_at_the_same_moment_share_one_chapter():
    # only the last of them is ever on screen there
    items = [_item(1, 30.0), _item(2, 30.0)]
    chapters, _ = _chapters(_script([Headline([1], "FALSE CLAIM: a"), Headline([2], "FALSE CLAIM: b")], items))
    assert [c.title for c in chapters if c.start == OPEN_S + 30.0] == ["False claim: b"]


def test_ffmetadata_chapters_in_milliseconds_with_escaped_titles():
    text = ffmetadata([Chapter(0.0, "Introduction", True), Chapter(12.3456, "False claim: a=b; c#d", True)], 20.0)
    assert text.startswith(";FFMETADATA1\n")
    assert "[CHAPTER]\nTIMEBASE=1/1000\nSTART=0\nEND=12346\ntitle=Introduction\n" in text
    assert "START=12346\nEND=20000\ntitle=False claim: a\\=b\\; c\\#d\n" in text


def test_youtube_list_keeps_notable_chapters_at_least_ten_seconds_apart():
    chapters = [Chapter(0.0, "Introduction", True), Chapter(30.0, "False claim: a", True),
                Chapter(35.0, "False claim: b", True),          # too soon after a
                Chapter(50.0, "Rhetoric: c", False),            # not notable
                Chapter(65.0, "Misleading claim: d", True),
                Chapter(4000.0, "Review of the whole speech", True)]
    assert youtube_chapters(chapters, total=4100.0) == (
        "0:00 Introduction\n0:30 False claim: a\n1:05 Misleading claim: d\n1:06:40 Review of the whole speech\n")


def test_youtube_list_drops_a_last_chapter_shorter_than_ten_seconds():
    chapters = [Chapter(0.0, "Introduction", True), Chapter(30.0, "False claim: a", True),
                Chapter(60.0, "Review of the whole speech", True), Chapter(95.0, "Full analysis", True)]
    assert youtube_chapters(chapters, total=103.0).splitlines()[-1] == "1:00 Review of the whole speech"


def test_youtube_list_empty_when_fewer_than_three_chapters():
    assert youtube_chapters([Chapter(0.0, "Introduction", True), Chapter(30.0, "Full analysis", True)], 60.0) == ""
