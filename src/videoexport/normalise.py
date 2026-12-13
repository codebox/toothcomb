"""Reduces text to comparable word tokens, so the analysed (corrected) text can be matched against
what Parakeet heard. Both sides go through the same function, so it only has to be consistent,
not a perfect reading of every number."""
import re

from num2words import num2words

_CURRENCY = {"$": "dollars", "£": "pounds", "€": "euros"}
_SCALES = {"bn": "billion", "billion": "billion", "tn": "trillion", "trillion": "trillion",
           "million": "million", "thousand": "thousand"}
_NUMBER = r"\d+(?:,\d{3})*(?:\.\d+)?"

_ORDINAL_RE = re.compile(r"(\d+)(st|nd|rd|th)\b")
# Parakeet writes a number straight after the previous word ("created2.4", "as$3,000")
_GLUED_RE = re.compile(r"(?<=[a-z])(?=[\d$£€])")
_CURRENCY_RE = re.compile(rf"([$£€])\s*({_NUMBER})(?:\s*(bn|tn|billion|trillion|million|thousand)\b)?")
_PERCENT_RE = re.compile(rf"({_NUMBER})\s*%")
_SCALE_SUFFIX_RE = re.compile(rf"({_NUMBER})(bn|tn)\b")
_NUMBER_RE = re.compile(_NUMBER)


def normalise_tokens(text: str) -> list[str]:
    text = text.lower().replace("’", "'")
    text = _ORDINAL_RE.sub(lambda m: f" {num2words(int(m.group(1)), to='ordinal')} ", text)
    text = _GLUED_RE.sub(" ", text)
    text = _CURRENCY_RE.sub(_currency, text)
    text = _PERCENT_RE.sub(lambda m: f" {_number_words(m.group(1))} percent ", text)
    text = _SCALE_SUFFIX_RE.sub(lambda m: f" {_number_words(m.group(1))} {_SCALES[m.group(2)]} ", text)
    text = _NUMBER_RE.sub(lambda m: f" {_number_words(m.group(0))} ", text)
    text = text.replace("'", "")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return text.split()


def _currency(m: re.Match) -> str:
    symbol, number, scale = m.group(1), m.group(2), m.group(3)
    words = [_number_words(number)]
    if scale:
        words.append(_SCALES[scale])
    words.append(_CURRENCY[symbol])
    return " " + " ".join(words) + " "


def _number_words(number: str) -> str:
    plain = number.replace(",", "")
    if "." in plain:
        whole, fraction = plain.split(".", 1)
        return f"{num2words(int(whole))} point {' '.join(num2words(int(d)) for d in fraction)}"
    value = int(plain)
    if "," not in number and len(plain) == 4 and 1100 <= value <= 2099:
        return num2words(value, to="year")
    return num2words(value)
