"""TextVQA and POPE evaluation loops. Each writes per-sample predictions so results can be audited."""
import json

from tqdm import tqdm

from src.evaluation.metrics import (parse_yes_no, pope_metrics, textvqa_official_accuracy,
                                    textvqa_soft_accuracy)
from src.evaluation.model_io import build_inputs, generate

TEXTVQA_PROMPT = "{q}\nAnswer the question using a single word or phrase."
POPE_PROMPT = "{q}\nAnswer with yes or no."


def _select(ds, n, seed, exclude_ids, id_field):
    if exclude_ids:
        ds = ds.filter(lambda ex: str(ex[id_field]) not in exclude_ids)
    if seed is not None:
        ds = ds.shuffle(seed=seed)
    return ds.select(range(min(n, len(ds))))


def load_textvqa(n, seed=0, exclude_ids=None, cache_dir=None):
    from datasets import load_dataset
    ds = load_dataset("lmms-lab/textvqa", split="validation", cache_dir=cache_dir)
    return _select(ds, n, seed, exclude_ids, "question_id")


def load_pope(n, split="adversarial", seed=0, exclude_ids=None, cache_dir=None):
    from datasets import load_dataset
    ds = load_dataset("lmms-lab/POPE", split="test", cache_dir=cache_dir)
    ds = ds.filter(lambda ex: ex["category"] == split)
    return _select(ds, n, seed, exclude_ids, "question_id")


def run_textvqa(model, processor, ds, pred_path):
    simple, official = [], []
    with open(pred_path, "w") as f:
        for ex in tqdm(ds, desc="TextVQA"):
            raw = generate(model, processor, build_inputs(processor, ex["image"], TEXTVQA_PROMPT.format(q=ex["question"])),
                           max_new_tokens=16)
            pred = raw.split("\n")[0].strip()  # score the answer line only; SmolVLM2 sometimes adds a "Rationale:" line
            s, o = textvqa_soft_accuracy(pred, ex["answers"]), textvqa_official_accuracy(pred, ex["answers"])
            simple.append(s)
            official.append(o)
            f.write(json.dumps({"question_id": ex["question_id"], "question": ex["question"], "raw": raw, "pred": pred,
                                "answers": ex["answers"], "soft_acc": s}) + "\n")
    n = len(simple)
    return {"accuracy": sum(simple) / n, "accuracy_official": sum(official) / n, "n": n}


def run_pope(model, processor, ds, pred_path):
    preds, labels = [], []
    with open(pred_path, "w") as f:
        for ex in tqdm(ds, desc="POPE"):
            raw = generate(model, processor, build_inputs(processor, ex["image"], POPE_PROMPT.format(q=ex["question"])),
                           max_new_tokens=8)
            p, y = parse_yes_no(raw), ex["answer"].strip().lower()
            preds.append(p)
            labels.append(y)
            f.write(json.dumps({"question_id": ex["question_id"], "question": ex["question"], "raw": raw,
                                "pred": p, "label": y}) + "\n")
    return pope_metrics(preds, labels)
