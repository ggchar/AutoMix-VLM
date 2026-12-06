"""Print a markdown table of every results/*.json, for slides and the report.

    python -m src.evaluation.summarize            # reads results/
"""
import glob
import json
import sys


def fmt(x, pct=False):
    if x is None:
        return "—"
    return f"{100 * x:.2f}%" if pct else f"{x}"


def main(out_dir="results"):
    rows = []
    for path in sorted(glob.glob(f"{out_dir}/*.json")):
        r = json.load(open(path))
        tv, pp, mem = r.get("textvqa", {}), r.get("pope", {}), r.get("memory", {})
        rows.append([r["tag"], fmt(r.get("static_vram_gib")), fmt(mem.get("peak_vram_gib")),
                     fmt(tv.get("accuracy"), True), fmt(pp.get("accuracy"), True), fmt(pp.get("f1"), True),
                     fmt(pp.get("yes_ratio"), True), fmt(mem.get("ttft_ms")), fmt(mem.get("decode_tok_s"))])
    head = ["Config", "Static GiB", "Peak GiB", "TextVQA", "POPE Acc", "POPE F1", "Yes-ratio", "TTFT ms", "tok/s"]
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for row in rows:
        print("| " + " | ".join(row) + " |")


if __name__ == "__main__":
    main(*sys.argv[1:])
