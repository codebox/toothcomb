from videoexport.grouping import headline_label, most_serious_label, severity_rank


def test_labels():
    assert headline_label("CLAIM", "false") == "FALSE CLAIM"
    assert headline_label("CLAIM", "established") == "ESTABLISHED CLAIM"
    assert headline_label("TACTIC", None) == "TACTIC"
    assert headline_label("COMMITMENT", None) == "COMMITMENT"


def test_merged_group_takes_most_serious_label():
    assert most_serious_label([("CLAIM", "established"), ("CLAIM", "false"), ("RHETORIC", None)]) == "FALSE CLAIM"
    assert most_serious_label([("CLAIM", "established"), ("FALLACY", None)]) == "FALLACY"
    assert most_serious_label([("PREDICTION", None), ("CLAIM", "unsupported")]) == "UNSUPPORTED CLAIM"


def test_severity_rank_orders_like_the_label():
    ranked = sorted([("CLAIM", "established"), ("RHETORIC", None), ("CLAIM", "false"), ("FALLACY", None)],
                    key=lambda item: severity_rank(*item))
    assert ranked == [("CLAIM", "false"), ("FALLACY", None), ("RHETORIC", None), ("CLAIM", "established")]
