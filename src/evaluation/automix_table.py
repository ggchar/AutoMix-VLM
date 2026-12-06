"""Table 4 rows and the comparisons for Section 4.5, from results/*.json(l).

    python -m src.evaluation.automix_table
    python -m src.evaluation.automix_table --calib_ids calib_ids.json   # also check calibration overlap

Prints (1) LaTeX rows to paste into Table 4, (2) paired bootstrap 95% CIs for the
comparisons the analysis needs (AutoMix 1.30 vs. uniform INT4, AutoMix 2.19 vs. uniform INT8,
every budget vs. FP16), and (3) with --calib_ids, how many evaluation questions were also
calibration examples and the results with those questions removed.

--calib_ids accepts a JSON list of question_ids, or {"textvqa": [...], "pope": [...]}.
"""
import argparse
import json
import os
import random

BUDGETS = ["1.30", "1.50", "1.75", "2.19", "3.00"]
ORDER = [("uniform_int4", "Uniform INT4"), ("automix_1.30", "AutoMix 1.30"), ("automix_1.50", "AutoMix 1.50"),
         ("automix_1.75", "AutoMix 1.75"), ("uniform_int8", "Uniform INT8"), ("automix_2.19", "AutoMix 2.19"),
         ("automix_3.00", "AutoMix 3.00"), ("fp16", "FP16")]


def load(rdir, tag):
    p = os.path.join(rdir, f"{tag}.json")
    if not os.path.exists(p):
        return None
    tv = [json.loads(l) for l in open(os.path.join(rdir, f"{tag}_textvqa.jsonl"))]
    pp = [json.loads(l) for l in open(os.path.join(rdir, f"{tag}_pope.jsonl"))]
    return {"meta": json.load(open(p)), "tv": tv, "pope": pp}


def scores(r, drop_tv=frozenset(), drop_pope=frozenset()):
    tv = [x["soft_acc"] for x in r["tv"] if str(x["question_id"]) not in drop_tv]
    pp = [x for x in r["pope"] if str(x["question_id"]) not in drop_pope]
    acc = [float(x["pred"] == x["label"]) for x in pp]
    yes = sum(x["pred"] == "yes" for x in pp) / len(pp)
    return tv, acc, yes


def boot(a, b, n=10000, seed=0):
    rng = random.Random(seed)
    d = [y - x for x, y in zip(a, b)]
    k = len(d)
    m = sorted(sum(d[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return 100 * sum(d) / k, 100 * m[int(0.025 * n)], 100 * m[int(0.975 * n) - 1]


def fmt_ci(t):
    sig = "" if t[1] <= 0 <= t[2] else "  *"
    return f"{t[0]:+6.2f}  [{t[1]:+.2f}, {t[2]:+.2f}]{sig}"


def report(res, drop_tv=frozenset(), drop_pope=frozenset(), title=""):
    have = {t: r for t, r in res.items() if r}
    ids = None
    for t, r in have.items():  # every row must use the same questions to be compared
        q = ([x["question_id"] for x in r["tv"]], [x["question_id"] for x in r["pope"]])
        if ids is None:
            ids = (t, q)
        elif q != ids[1]:
            print(f"[warning] {t} used different questions than {ids[0]}; comparisons with it are not paired.")
    print(f"\n===== {title} =====")
    print("% Table 4 rows (Static GiB, Peak GiB, TextVQA, POPE Acc, Yes)")
    for t, name in ORDER:
        r = have.get(t)
        if r is None:
            print(f"    {name:<14} & TBD & TBD & TBD & TBD & TBD \\\\   % not run yet")
            continue
        tv, acc, yes = scores(r, drop_tv, drop_pope)
        m = r["meta"]
        peak = m.get("memory", {}).get("peak_vram_gib")
        peak = f"{peak:.2f}" if peak is not None else "--"
        print(f"    {name:<14} & {m['static_vram_gib']:.3f} & {peak} & {100*sum(tv)/len(tv):.2f} & "
              f"{100*sum(acc)/len(acc):.2f} & {yes:.3f} \\\\")

    print("\n% Paired bootstrap, AutoMix minus reference, in accuracy points: diff [95% CI]  (* = CI excludes 0)")
    pairs = [("automix_1.30", "uniform_int4"), ("automix_2.19", "uniform_int8")] + \
            [(f"automix_{b}", "fp16") for b in BUDGETS] + [(f"automix_{b}", "uniform_int4") for b in BUDGETS[1:3]]
    for a, ref in pairs:
        if a in have and ref in have:
            ta, aa, ya = scores(have[a], drop_tv, drop_pope)
            tr, ar, yr = scores(have[ref], drop_tv, drop_pope)
            print(f"  {a:<13} vs {ref:<13} TextVQA {fmt_ci(boot(tr, ta))}   POPE {fmt_ci(boot(ar, aa))}"
                  f"   yes-ratio {yr:.3f} -> {ya:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--calib_ids", help="calibration question_ids (JSON)")
    args = ap.parse_args()

    res = {t: load(args.results, t) for t, _ in ORDER}
    missing = [t for t, r in res.items() if r is None]
    if missing:
        print("[info] not found yet: " + ", ".join(missing))
    report(res, title="All evaluation questions")

    if args.calib_ids:
        c = json.load(open(args.calib_ids))
        if isinstance(c, dict):
            ctv, cpp = set(map(str, c.get("textvqa", []))), set(map(str, c.get("pope", [])))
        else:
            ctv = cpp = set(map(str, c))
        ref = res.get("fp16") or next(r for r in res.values() if r)
        otv = {str(x["question_id"]) for x in ref["tv"]} & ctv
        opp = {str(x["question_id"]) for x in ref["pope"]} & cpp
        print(f"\n[calibration overlap] TextVQA {len(otv)}/{len(ref['tv'])}, POPE {len(opp)}/{len(ref['pope'])}")
        if not isinstance(c, dict):
            print("  note: a flat ID list is matched against both benchmarks; POPE and TextVQA IDs can collide, "
                  "so prefer {\"textvqa\": [...], \"pope\": [...]}.")
        if otv or opp:
            report(res, otv, opp, title="Calibration examples removed")


if __name__ == "__main__":
    main()
