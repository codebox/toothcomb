from videoexport.normalise import normalise_tokens


def test_normalises_percent_and_numbers():
    assert normalise_tokens("Unemployment rose 2%.") == ["unemployment", "rose", "two", "percent"]


def test_decimals():
    assert normalise_tokens("2.5") == ["two", "point", "five"]


def test_currency_after_number():
    assert normalise_tokens("$5 billion") == ["five", "billion", "dollars"]
    assert normalise_tokens("£3,000.") == ["three", "thousand", "pounds"]
    assert normalise_tokens("$5bn") == ["five", "billion", "dollars"]


def test_parakeet_glued_numbers_split():
    # Parakeet joins a number onto the word before it (real examples from its output)
    assert normalise_tokens("created2.4") == ["created", "two", "point", "four"]
    assert normalise_tokens("as$3,000.") == ["as", "three", "thousand", "dollars"]
    assert normalise_tokens("almost100%") == ["almost", "one", "hundred", "percent"]
    assert normalise_tokens("February1st") == ["february", "first"]


def test_years_read_as_years():
    assert normalise_tokens("in 2018") == ["in", "twenty", "eighteen"]


def test_punctuation_hyphens_and_apostrophes():
    assert normalise_tokens("It's a 10-year, well-known plan!") == [
        "its", "a", "ten", "year", "well", "known", "plan"]


def test_same_on_both_sides():
    assert normalise_tokens("two percent") == normalise_tokens("2%")
