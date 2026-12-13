"""What label a headline starts with, and the ranking of items it comes from. The video uses the same
ranking for the order of a passage's cards and the colour of its highlight, so all three agree."""
from typing import Optional

# Most serious first: when items share a headline, the label is the first of these among them.
# Claims that check out go last, so an established claim never hides a tactic or fallacy.
_SEVERITY = ["FALSE CLAIM", "MISLEADING CLAIM", "UNSUPPORTED CLAIM", "TACTIC", "FALLACY", "RHETORIC",
             "COMMITMENT", "PREDICTION", "ESTABLISHED CLAIM"]


def headline_label(type: str, verdict: Optional[str]) -> str:
    if type == "CLAIM":
        return f"{(verdict or 'unchecked').upper()} CLAIM"
    return type


def severity_rank(type: str, verdict: Optional[str]) -> int:
    """0 for the most serious kind of item; lower ranks come first."""
    label = headline_label(type, verdict)
    return _SEVERITY.index(label) if label in _SEVERITY else len(_SEVERITY)


def most_serious_label(items: list[tuple[str, Optional[str]]]) -> str:
    type, verdict = min(items, key=lambda item: severity_rank(*item))
    return headline_label(type, verdict)
