"""Scoring for TextVQA and POPE. Pure Python, no GPU needed (unit-tested in tests/test_eval_metrics.py)."""
import re
from itertools import combinations

_NUMBER_WORDS = {
    "none": "0", "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
}
_ARTICLES = {"a", "an", "the"}
_PUNCT = re.compile(r"[;/\[\]\"{}()=+\\_\-><@`,?!*#%^&$:']")


def normalize_answer(text: str) -> str:
    """Simplified VQA answer normalization: lowercase, strip punctuation and articles, number words to digits."""
    text = text.lower().strip().replace("\n", " ").replace("\t", " ")
    text = _PUNCT.sub(" ", text)
    text = re.sub(r"\.(?!\d)", " ", text)  # drop periods except decimal points ("94043." -> "94043", "3.5" kept)
    words = [_NUMBER_WORDS.get(w, w) for w in text.split() if w not in _ARTICLES]
    return " ".join(words)


def textvqa_soft_accuracy(pred: str, gt_answers: list[str]) -> float:
    """min(1, #matching annotators / 3): the formula on the team's Evaluation Metrics slide."""
    p = normalize_answer(pred)
    matches = sum(normalize_answer(a) == p for a in gt_answers)
    return min(1.0, matches / 3.0)


def textvqa_official_accuracy(pred: str, gt_answers: list[str]) -> float:
    """Official VQA metric: average of min(1, matches/3) over every leave-one-annotator-out subset."""
    p = normalize_answer(pred)
    gts = [normalize_answer(a) for a in gt_answers]
    if len(gts) < 2:
        return textvqa_soft_accuracy(pred, gt_answers)
    subsets = list(combinations(range(len(gts)), len(gts) - 1))
    return sum(min(1.0, sum(gts[i] == p for i in s) / 3.0) for s in subsets) / len(subsets)


def parse_yes_no(text: str) -> str | None:
    """Map a free-form reply to 'yes'/'no'. Returns None when neither word appears."""
    words = re.findall(r"[a-z]+", text.lower())
    if not words:
        return None
    if words[0] in ("yes", "no"):
        return words[0]
    has_yes, has_no = "yes" in words, ("no" in words or "not" in words)
    if has_yes and not has_no:
        return "yes"
    if has_no and not has_yes:
        return "no"
    return None


def pope_metrics(preds: list[str | None], labels: list[str]) -> dict:
    """POPE binary metrics with 'yes' as the positive class. Unparseable replies count as 'no' (standard practice)."""
    tp = fp = tn = fn = 0
    unparsed = 0
    for p, y in zip(preds, labels):
        if p is None:
            unparsed += 1
            p = "no"
        if p == "yes" and y == "yes":
            tp += 1
        elif p == "yes":
            fp += 1
        elif y == "no":
            tn += 1
        else:
            fn += 1
    n = tp + fp + tn + fn
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "accuracy": (tp + tn) / n if n else 0.0,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "yes_ratio": (tp + fp) / n if n else 0.0,
        "n": n,
        "unparsed": unparsed,
    }
