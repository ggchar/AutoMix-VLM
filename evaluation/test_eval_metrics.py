"""Unit tests for src/evaluation/metrics.py (no GPU needed): python -m pytest tests/test_eval_metrics.py"""
from src.evaluation.metrics import (normalize_answer, parse_yes_no, pope_metrics,
                                    textvqa_official_accuracy, textvqa_soft_accuracy)


def test_normalize():
    assert normalize_answer("The STOP sign.") == "stop sign"
    assert normalize_answer("two") == "2"
    assert normalize_answer("3.5") == "3.5"
    assert normalize_answer("94043.") == "94043"
    assert normalize_answer("Saturday, July 4.") == "saturday july 4"


def test_textvqa_soft():
    gts = ["stop"] * 3 + ["go"] * 7
    assert textvqa_soft_accuracy("Stop.", gts) == 1.0
    assert textvqa_soft_accuracy("stop", ["stop"] * 2 + ["x"] * 8) == 2 / 3
    assert textvqa_soft_accuracy("nope", gts) == 0.0


def test_textvqa_official():
    assert textvqa_official_accuracy("stop", ["stop"] * 10) == 1.0
    # 3 matches: leaving out a matching annotator (3 of 10 subsets) gives 2/3, otherwise 1
    assert abs(textvqa_official_accuracy("stop", ["stop"] * 3 + ["x"] * 7) - (3 * (2 / 3) + 7) / 10) < 1e-9


def test_parse_yes_no():
    assert parse_yes_no("Yes, there is a dog.") == "yes"
    assert parse_yes_no("No.") == "no"
    assert parse_yes_no("There is not a cat") == "no"
    assert parse_yes_no("I can't tell") is None


def test_pope_metrics():
    m = pope_metrics(["yes", "yes", "no", None], ["yes", "no", "no", "yes"])
    assert m["accuracy"] == 0.5 and m["yes_ratio"] == 0.5 and m["unparsed"] == 1
    assert m["precision"] == 0.5 and m["recall"] == 0.5
