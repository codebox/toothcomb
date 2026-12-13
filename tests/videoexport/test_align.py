from videoexport.align import PartTiming, align_parts, check_against_stored
from videoexport.export_model import ExportPart, ExportUtterance
from videoexport.word_transcriber import TimedWord


def _part(index, text, utterance_seq=1):
    return ExportPart(index=index, utterance_seq=utterance_seq, text=text, annotations=())


def _words(text, start=0.0, step=0.5):
    """One TimedWord per word, each `step` seconds long, back to back from `start`."""
    return [TimedWord(w, start + i * step, start + (i + 1) * step) for i, w in enumerate(text.split())]


def test_digits_and_words_match():
    timings = align_parts([_part(0, "It rose 2%.")], _words("it rose two percent"), 0.5)
    assert timings == [PartTiming(0, 0.0, 2.0, 1.0)]


def test_parts_get_first_and_last_word_times():
    words = _words("we built the wall and mexico paid for it then we cut taxes")
    parts = [_part(0, "We built the wall."), _part(1, "And Mexico paid for it."), _part(2, "Then we cut taxes.")]

    timings = align_parts(parts, words, 0.5)

    assert [(t.start, t.end) for t in timings] == [(0.0, 2.0), (2.0, 4.5), (4.5, 6.5)]
    assert all(t.match_ratio == 1.0 for t in timings)


def test_small_differences_tolerated():
    # Corrected text rarely matches the spoken words exactly
    words = _words("so we we built uh the big wall")
    timings = align_parts([_part(0, "We built the wall.")], words, 0.5)
    assert timings[0].start == 1.0 and timings[0].end == 4.0


def test_unsaid_part_is_unplaced():
    words = _words("we built the wall then we cut taxes")
    parts = [_part(0, "We built the wall."), _part(1, "As prepared for delivery, never spoken aloud."),
             _part(2, "Then we cut taxes.")]

    timings = align_parts(parts, words, 0.5)

    assert timings[1] == PartTiming(1, None, None, 0.0)
    assert (timings[0].start, timings[0].end) == (0.0, 2.0)
    assert (timings[2].start, timings[2].end) == (2.0, 4.0)


def test_unplaced_first_and_last_parts():
    words = _words("applause and then we cut taxes and more applause")
    parts = [_part(0, "Opening remarks that were never said."), _part(1, "We cut taxes."),
             _part(2, "Closing remarks that were never said either.")]

    timings = align_parts(parts, words, 0.5)

    assert [t.start is not None for t in timings] == [False, True, False]
    assert (timings[1].start, timings[1].end) == (1.5, 3.0)


def test_empty_part_is_unplaced():
    assert align_parts([_part(0, "...")], _words("hello"), 0.5) == [PartTiming(0, None, None, 0.0)]


def test_stored_timings_agreeing_gives_no_warnings():
    parts = [_part(0, "a", 1), _part(1, "b", 2), _part(2, "c", 3)]
    utterances = [ExportUtterance(1, "a", 0.0), ExportUtterance(2, "b", 10.0), ExportUtterance(3, "c", 20.0)]
    # The video starts 5s before the stored recording did
    timings = [PartTiming(0, 5.0, 6.0, 1.0), PartTiming(1, 15.0, 16.0, 1.0), PartTiming(2, 25.0, 26.0, 1.0)]
    assert check_against_stored(timings, parts, utterances) == []


def test_stored_timings_disagreement_warns():
    parts = [_part(i, "x", i + 1) for i in range(4)]
    utterances = [ExportUtterance(i + 1, "x", i * 10.0) for i in range(4)]
    timings = [PartTiming(0, 5.0, 6.0, 1.0), PartTiming(1, 15.0, 16.0, 1.0),
               PartTiming(2, 192.0, 193.0, 1.0), PartTiming(3, 35.0, 36.0, 1.0)]

    warnings = check_against_stored(timings, parts, utterances)

    assert warnings == ["part 2 is at 03:12 in the video but 00:25 in the stored timings"]


def test_untimed_job_not_checked():
    parts = [_part(0, "x", 1)]
    utterances = [ExportUtterance(1, "x", None)]
    assert check_against_stored([PartTiming(0, 500.0, 501.0, 1.0)], parts, utterances) == []


def test_scattered_match_is_unplaced():
    # Common words from a part turning up far apart in a different speech are not a match
    filler = " ".join(f"filler{i}" for i in range(60))
    words = _words(f"the stock market {filler} has set {filler} all time high records")
    timings = align_parts([_part(0, "The stock market has set all-time high records.")], words, 0.5)
    assert timings[0].start is None
    assert timings[0].match_ratio < 0.5   # every word matched somewhere, but no tight group has half


def test_pause_inside_part_still_placed():
    # Applause in the middle of a passage adds time but no words
    words = _words("we built the wall") + _words("and mexico paid for it", start=40.0)
    timings = align_parts([_part(0, "We built the wall and Mexico paid for it.")], words, 0.5)
    assert (timings[0].start, timings[0].end) == (0.0, 42.5)


def test_stray_far_match_ignored():
    # One word of the part ("taxes") also matches far away; the passage itself is still found
    filler = " ".join(f"filler{i}" for i in range(60))
    words = _words(f"then we cut {filler} taxes")
    timings = align_parts([_part(0, "Then we cut taxes.")], words, 0.5)
    assert (timings[0].start, timings[0].end) == (0.0, 1.5)
    assert timings[0].match_ratio == 0.75


# ── a time for every word, so the video's transcript can show each word as it is said ──

def test_each_displayed_word_gets_the_time_it_was_said():
    words = _words("we built the wall and mexico paid for it")
    parts = [_part(0, "We built the wall."), _part(1, "And Mexico paid for it.")]
    timings = align_parts(parts, words, 0.5)
    assert timings[0].word_starts == (0.0, 0.5, 1.0, 1.5)
    assert timings[1].word_starts == (2.0, 2.5, 3.0, 3.5, 4.0)


def test_word_spoken_as_several_tokens_starts_with_its_first():
    # "2%" is said as "two percent"
    timings = align_parts([_part(0, "It rose 2% again.")], _words("it rose two percent again"), 0.5)
    assert timings[0].word_starts == (0.0, 0.5, 1.0, 2.0)


def test_unheard_words_placed_between_their_neighbours():
    # "big" and "red" were not heard: they share the gap between "the" (1.0) and "wall" (2.0)
    words = [TimedWord("we", 0.0, 0.5), TimedWord("built", 0.5, 1.0), TimedWord("the", 1.0, 1.5),
             TimedWord("wall", 2.0, 2.5)]
    timings = align_parts([_part(0, "We built the big red wall.")], words, 0.5)
    starts = timings[0].word_starts
    assert starts[:3] == (0.0, 0.5, 1.0) and starts[5] == 2.0
    assert 1.0 < starts[3] < starts[4] < 2.0


def test_unheard_words_at_the_edges_take_the_nearest_time():
    words = _words("built the wall")
    timings = align_parts([_part(0, "We built the wall today.")], words, 0.5)
    assert timings[0].word_starts == (0.0, 0.0, 0.5, 1.0, 1.0)


def test_unplaced_part_has_no_word_times():
    timings = align_parts([_part(0, "Never said aloud at all.")], _words("something else"), 0.5)
    assert timings[0].word_starts == ()
