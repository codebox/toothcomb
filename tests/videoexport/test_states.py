import pytest

from videoexport.config import VideoConfig
from videoexport.render.states import COUNTER_KEYS, ScreenState, build_states
from videoexport.script import Finding, Headline, Opening, Script, ScriptItem, TranscriptPart

# Short, round numbers so the arithmetic in the tests is easy to follow
CONFIG = VideoConfig(card_base_seconds=5.0, card_seconds_per_word=0.5, closing_seconds=8.0, highlight_seconds=1.5)
OPENING = Opening(title="A Speech", speakers="Jo", date_and_time="", location="", background="")  # 3 words
OPEN_S = 5.0 + 0.5 * 3


def _item(ref, end, type="CLAIM", verdict="false"):
    return ScriptItem(ref=ref, type=type, verdict=verdict if type == "CLAIM" else None, start=end - 2, end=end,
                      summary="s", full_text="", sources=[], link="")


def _script(items=(), headlines=(), findings=(), video_start=0.0, video_end=100.0, transcript=()):
    return Script(script_version=1, base_url="b", job_id="j", short_link="", video_start=video_start,
                  video_end=video_end, opening=OPENING, items=list(items), headlines=list(headlines),
                  findings=list(findings), transcript=list(transcript))


def _at(segments, t):
    """The state on screen at output time t."""
    for s in segments:
        if s.start <= t < s.end:
            return s.state
    raise AssertionError(f"no segment at {t}")


def _count(state, key):
    return dict(state.counts)[key]


def test_opening_duration_scales_with_words():
    segments, timeline = build_states(_script(), CONFIG)
    assert timeline.opening_seconds == OPEN_S
    assert segments[0] == segments[0].__class__(0.0, OPEN_S, segments[0].state)
    assert segments[0].state.mode == "opening"


def test_nothing_shown_before_first_passage():
    segments, _ = build_states(_script([_item(1, 30.0)], [Headline([1], "h")], video_start=10.0), CONFIG)
    before = _at(segments, OPEN_S + 30.0 - 10.0 - 0.01)
    assert before.mode == "main" and before.passage is None and _count(before, "false") == 0


def test_passage_appears_when_its_last_item_has_been_said():
    items = [_item(1, 10.0), _item(2, 12.0)]
    segments, _ = build_states(_script(items, [Headline([1, 2], "both")]), CONFIG)
    assert _at(segments, OPEN_S + 11.0).passage is None
    assert _at(segments, OPEN_S + 12.0).passage == 0


def test_passage_stays_until_the_next_however_soon_it_comes():
    # every passage is shown, however briefly: someone interested can pause and rewind
    items = [_item(1, 10.0), _item(2, 11.0), _item(3, 50.0)]
    headlines = [Headline([1], "first"), Headline([2], "second"), Headline([3], "third")]
    segments, _ = build_states(_script(items, headlines), CONFIG)
    assert _at(segments, OPEN_S + 10.0).passage == 0
    assert _at(segments, OPEN_S + 10.99).passage == 0
    assert _at(segments, OPEN_S + 11.0).passage == 1
    assert _at(segments, OPEN_S + 49.9).passage == 1
    assert _at(segments, OPEN_S + 50.0).passage == 2


def test_passages_shown_in_time_order_whatever_the_script_order():
    items = [_item(1, 10.0), _item(2, 20.0)]
    segments, _ = build_states(_script(items, [Headline([2], "later"), Headline([1], "sooner")]), CONFIG)
    assert _at(segments, OPEN_S + 15.0).passage == 1
    assert _at(segments, OPEN_S + 25.0).passage == 0


def test_last_passage_stays_until_the_video_ends():
    segments, _ = build_states(_script([_item(1, 10.0)], [Headline([1], "only")], video_end=100.0), CONFIG)
    assert _at(segments, OPEN_S + 99.9).passage == 0
    assert _at(segments, OPEN_S + 100.0).mode == "closing"


def test_items_counted_when_their_passage_appears():
    items = [_item(1, 10.0), _item(2, 12.0, type="FALLACY")]
    segments, _ = build_states(_script(items, [Headline([1, 2], "both")]), CONFIG)
    assert _count(_at(segments, OPEN_S + 11.0), "false") == 0
    shown = _at(segments, OPEN_S + 12.0)
    assert (_count(shown, "false"), _count(shown, "FALLACY")) == (1, 1)
    assert shown.highlighted == frozenset({"false", "FALLACY"})


def test_item_in_no_passage_counted_when_said():
    # a headline deleted by hand leaves its items without a card; they still count
    segments, _ = build_states(_script([_item(84, 30.0)], video_start=10.0), CONFIG)
    appears = OPEN_S + 30.0 - 10.0
    assert _count(_at(segments, appears - 0.01), "false") == 0
    after = _at(segments, appears)
    assert _count(after, "false") == 1 and after.passage is None and after.mode == "main"


def test_counter_highlight_clears():
    segments, _ = build_states(_script([_item(1, 20.0, type="FALLACY")]), CONFIG)
    t = OPEN_S + 20.0
    assert _at(segments, t).highlighted == frozenset({"FALLACY"})
    assert _at(segments, t + 1.49).highlighted == frozenset({"FALLACY"})
    assert _at(segments, t + 1.5).highlighted == frozenset()
    assert _count(_at(segments, t + 1.5), "FALLACY") == 1


def test_counters_by_verdict_and_type():
    items = [_item(1, 10.0), _item(2, 11.0, verdict="established"), _item(3, 12.0, type="TACTIC"),
             _item(4, 13.0)]
    segments, _ = build_states(_script(items), CONFIG)
    state = _at(segments, OPEN_S + 50.0)
    assert dict(state.counts) == {**{k: 0 for k in COUNTER_KEYS}, "false": 2, "established": 1, "TACTIC": 1}
    assert [k for k, _ in state.counts] == list(COUNTER_KEYS)


def test_ending_one_finding_per_segment_with_final_counts():
    findings = [Finding("f1", "FALLACY", "t", "one two three four", "", [1]),   # 4 words
                Finding("f2", "TACTIC", "t", "one two", "", [])]                 # 2 words
    segments, timeline = build_states(_script([_item(1, 10.0)], findings=findings, video_end=50.0), CONFIG)
    main_end = OPEN_S + 50.0
    first, second = _at(segments, main_end), _at(segments, main_end + 7.0)
    assert (first.mode, first.finding, second.finding) == ("ending", 0, 1)
    assert first.passage is None and first.highlighted == frozenset()
    assert _count(first, "false") == 1
    assert timeline.ending_seconds == (5.0 + 0.5 * 4) + (5.0 + 0.5 * 2)
    closing = _at(segments, main_end + timeline.ending_seconds)
    assert closing.mode == "closing" and _count(closing, "false") == 1


def test_equal_neighbours_merged():
    segments, _ = build_states(_script([_item(1, 10.0)]), CONFIG)
    for a, b in zip(segments, segments[1:]):
        assert a.state != b.state
    # opening, before the item, item highlighted, item settled, closing
    assert [s.state.mode for s in segments] == ["opening", "main", "main", "main", "closing"]


def test_segments_contiguous_and_cover_total():
    items = [_item(1, 10.0), _item(2, 11.0), _item(3, 40.0)]
    findings = [Finding("f1", "FALLACY", "t", "s", "", [1])]
    segments, timeline = build_states(_script(items, [Headline([1, 2], "h"), Headline([3], "g")], findings,
                                              video_start=5.0, video_end=60.0), CONFIG)
    assert segments[0].start == 0.0
    for a, b in zip(segments, segments[1:]):
        assert a.end == pytest.approx(b.start)
        assert a.end > a.start
    assert segments[-1].end == pytest.approx(timeline.total_seconds)
    assert timeline.main_seconds == 55.0
    assert timeline.total_seconds == pytest.approx(OPEN_S + 55.0 + timeline.ending_seconds + 8.0)


def test_states_are_hashable():
    segments, _ = build_states(_script([_item(1, 10.0)]), CONFIG)
    assert len({s.state for s in segments}) == len(segments)
    assert isinstance(segments[0].state, ScreenState)


# ── the transcript, word by word ──

TRANSCRIPT = [TranscriptPart("We built it.", [], [10.0, 10.5, 11.0]),
              TranscriptPart("Then taxes.", [], [20.0, 20.5])]


def test_each_word_appears_when_it_is_said():
    segments, _ = build_states(_script(transcript=TRANSCRIPT, video_start=5.0), CONFIG)
    def words(source_time):
        return _at(segments, OPEN_S + source_time - 5.0).words
    assert words(9.99) == 0
    assert (words(10.0), words(10.49), words(10.5), words(11.0)) == (1, 1, 2, 3)
    assert (words(19.99), words(20.0), words(20.5), words(90.0)) == (3, 4, 5, 5)


def test_no_transcript_words_outside_the_speech():
    findings = [Finding("f1", "FALLACY", "t", "s", "", [])]
    segments, timeline = build_states(_script(transcript=TRANSCRIPT, findings=findings, video_end=50.0), CONFIG)
    assert segments[0].state.words == 0
    assert _at(segments, OPEN_S + 50.0).mode == "ending" and _at(segments, OPEN_S + 50.0).words == 0
    assert segments[-1].state.words == 0
