import dataclasses

import pytest
import yaml

from videoexport.script import (Finding, Headline, Opening, Script, ScriptError, ScriptItem, ScriptSource,
                                TranscriptPart, analysis_link, item_link, load_script, publication_from_url, save_script)


def _item(ref, end, type="CLAIM", verdict="false"):
    return ScriptItem(ref=ref, type=type, verdict=verdict if type == "CLAIM" else None, start=end - 3.5, end=end,
                      summary=f"Summary {ref}. It said “this”, with an accent: é.", full_text=f"Full text {ref}",
                      sources=[ScriptSource("bbc.co.uk", "Jobs figures", "https://www.bbc.co.uk/news/1")],
                      link=f"https://toothcomb.example/#job/{ref}")


def _script(**overrides):
    script = Script(
        script_version=1, base_url="https://toothcomb.example", job_id="job", short_link="",
        video_start=10.0, video_end=120.0,
        opening=Opening(title="A Speech", speakers="Jo", date_and_time="2026-01-01", location="Davos",
                        background="Some background."),
        items=[_item(84, 41.25), _item(85, 43.5, type="RHETORIC"), _item(90, 100.0, verdict="misleading")],
        headlines=[Headline(items=[84, 85], text="FALSE CLAIM: it fell", quote="Unemployment fell. We did that."),
                   Headline(items=[90], text="MISLEADING CLAIM: x", quote="Growth is up.")],
        findings=[Finding(id="f1", type="FALLACY", technique="Contradiction", summary="Short.",
                          full_summary="Longer summary.", refs=[84, 90])],
        transcript=[TranscriptPart(text="Thank you all.", refs=[], words=[30.0, 30.5, 31.25]),
                    TranscriptPart(text="Unemployment fell. We did that.", refs=[84, 85],
                                   words=[37.75, 38.5, 39.0, 39.5, 40.0])],
        dropped={"unplaced": [{"ref": 3, "text": "never said"}], "failed_fact_checks": []},
        warnings=["part 12 is at 03:12 in the video but 05:40 in the stored timings"],
    )
    return dataclasses.replace(script, **overrides)


def _errors(tmp_path, script=None, edit=None):
    path = tmp_path / "s.yaml"
    save_script(script or _script(), path)
    if edit:
        data = yaml.safe_load(path.read_text())
        edit(data)
        path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
    with pytest.raises(ScriptError) as e:
        load_script(path)
    return str(e.value)


def test_round_trip(tmp_path):
    path = tmp_path / "s.yaml"
    save_script(_script(), path)
    assert load_script(path) == _script()


def test_file_is_readable_yaml_with_header(tmp_path):
    path = tmp_path / "s.yaml"
    save_script(_script(video_start=10.123456), path)
    text = path.read_text()
    assert text.startswith("#")
    assert "for reference only" in text.split("\n\n")[0]
    assert "video_start: 10.12\n" in text
    assert "é" in text and "\\u" not in text
    assert "{" not in text   # block style throughout


def test_publication_from_url():
    assert publication_from_url("https://www.bbc.co.uk/news/1") == "bbc.co.uk"
    assert publication_from_url("http://reuters.com/x?y=1") == "reuters.com"
    assert publication_from_url("not a url") == ""


def test_links():
    assert item_link("https://t.example/", "job", 84) == "https://t.example/#job/84"
    assert analysis_link("https://t.example", "job") == "https://t.example/#job"


def test_deleted_item_still_referenced(tmp_path):
    message = _errors(tmp_path, edit=lambda d: d["items"].pop(0))
    assert "headline 1 refers to item #84, which isn't in items" in message
    assert "finding 1 refers to item #84, which isn't in items" in message


def test_item_outside_trim(tmp_path):
    message = _errors(tmp_path, _script(video_start=45.0))
    assert "item #84 at 00:41 is before video_start 00:45" in message


def test_item_after_trim(tmp_path):
    assert "item #90 at 01:40 is after video_end 01:30" in _errors(tmp_path, _script(video_end=90.0))


def test_all_errors_reported_together(tmp_path):
    def edit(d):
        d["video_end"] = 5.0
        d["items"][1]["type"] = "BANTER"

    lines = _errors(tmp_path, edit=edit).splitlines()
    assert any("video_start 00:10 is not before video_end 00:05" in line for line in lines)
    assert any("item #85 has unknown type 'BANTER'" in line for line in lines)


def test_unknown_verdict(tmp_path):
    message = _errors(tmp_path, edit=lambda d: d["items"][0].update(verdict="dubious"))
    assert "item #84 has unknown verdict 'dubious'" in message


def test_verdict_on_non_claim(tmp_path):
    message = _errors(tmp_path, edit=lambda d: d["items"][1].update(verdict="false"))
    assert "item #85 is a RHETORIC, so it can't have a verdict" in message


def test_duplicate_refs(tmp_path):
    message = _errors(tmp_path, edit=lambda d: d["items"].append(dict(d["items"][0])))
    assert "item #84 appears more than once" in message


def test_missing_field(tmp_path):
    message = _errors(tmp_path, edit=lambda d: d["items"][0].pop("summary"))
    assert "item #84 is missing 'summary'" in message


def test_unknown_script_version(tmp_path):
    assert "unknown script_version 7" in _errors(tmp_path, edit=lambda d: d.update(script_version=7))


def test_yaml_syntax_error(tmp_path):
    path = tmp_path / "s.yaml"
    path.write_text("items: [\n")
    with pytest.raises(ScriptError, match="not valid YAML"):
        load_script(path)


def test_unquoted_false_verdict_accepted(tmp_path):
    # In YAML a bare `false` is a boolean; someone editing by hand will easily write it that way
    path = tmp_path / "s.yaml"
    save_script(_script(), path)
    path.write_text(path.read_text().replace("verdict: 'false'", "verdict: false"))
    assert load_script(path).items[0].verdict == "false"


def test_prediction_may_have_verdict(tmp_path):
    path = tmp_path / "s.yaml"
    script = _script()
    script.items[1] = dataclasses.replace(script.items[1], type="PREDICTION", verdict="false")
    save_script(script, path)
    assert load_script(path).items[1].verdict == "false"


def test_prediction_verdict_checked(tmp_path):
    def edit(d):
        d["items"][1].update(type="PREDICTION", verdict="dubious")
    assert "item #85 has unknown verdict 'dubious'" in _errors(tmp_path, edit=edit)


@pytest.mark.parametrize("edit, expected", [
    (lambda d: d["items"][0].update(end="0:07"), "item #84: end '0:07' is not a number of seconds"),
    (lambda d: d["items"][0].update(end=None), "item #84: end '' is not a number of seconds"),
    (lambda d: d["items"][0].update(ref="eighty"), "an item has ref 'eighty', which is not a whole number"),
    (lambda d: d.update(video_start="soon"), "video_start 'soon' is not a number of seconds"),
    (lambda d: d["headlines"][0].update(items=[84, "four"]), "headline 1: item 'four' is not a whole number"),
    (lambda d: d["headlines"][0].update(items=84), "headline 1: items should be a list"),
    (lambda d: d["findings"][0].update(refs=["x"]), "finding 1: item 'x' is not a whole number"),
    (lambda d: d.update(items={"ref": 84}), "items should be a list"),
], ids=["mmss", "empty", "ref", "video_start", "headline-ref", "headline-not-list", "finding-ref", "items-not-list"])
def test_bad_values_reported_not_crashed(tmp_path, edit, expected):
    assert expected in _errors(tmp_path, edit=edit)


def test_headline_without_quote_loads_with_empty_quote(tmp_path):
    # a headline written by hand may leave the quote out; the passage is then shown without one
    path = tmp_path / "s.yaml"
    save_script(_script(), path)
    data = yaml.safe_load(path.read_text())
    del data["headlines"][0]["quote"]
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
    assert load_script(path).headlines[0].quote == ""


def test_transcript_word_times_written_on_one_line(tmp_path):
    path = tmp_path / "s.yaml"
    save_script(_script(), path)
    assert "words: [30.0, 30.5, 31.25]" in path.read_text()


def test_script_without_transcript_loads_with_none(tmp_path):
    path = tmp_path / "s.yaml"
    save_script(_script(), path)
    data = yaml.safe_load(path.read_text())
    del data["transcript"]
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
    assert load_script(path).transcript == []


def test_transcript_word_count_must_match_its_times(tmp_path):
    def edit(data):
        data["transcript"][1]["text"] = "Unemployment fell sharply. We did that."
    assert "transcript part 2 has 6 words but 5 word times" in _errors(tmp_path, edit=edit)


def test_transcript_bad_time_reported(tmp_path):
    def edit(data):
        data["transcript"][0]["words"][1] = "0:30"
    assert "transcript part 1: word 2 '0:30' is not a number of seconds" in _errors(tmp_path, edit=edit)
