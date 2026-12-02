"""Collect every judge.py comparison into one table for docs/rag.md.

Reads outputs/eval/results*.json (written by scripts/judge.py) and prints one
row per comparison: key-point coverage and 1-5 accuracy for both sides, and the
candidate's win / tie / loss count. Then a per-domain key-point table, so you
can see where retrieval helps (threat intel should move most). No API key or
GPU needed.

Run: python scripts/rag_report.py                    # print markdown
     python scripts/rag_report.py --out docs/eval/rag/summary.md
"""
import argparse
import glob
import json
import os

OUT_DIR = "outputs/eval"
EVAL = "data/eval.jsonl"
FIRST_EVAL = "docs/eval/grades.json"   # the first fine-tune vs base grading
DOMAINS = ["education", "blue_team", "threat_intel", "offensive"]


def stats(results, name, domain=None):
    rows = [r for r in results if domain in (None, r["domain"])]
    hit = sum(sum(r[name]["key_points_covered"]) for r in rows)
    tot = sum(len(r[name]["key_points_covered"]) for r in rows)
    acc = sum(r[name]["accuracy"] for r in rows) / max(len(rows), 1)
    return 100 * hit / max(tot, 1), acc


def first_eval():
    """docs/eval/grades.json in judge.py's results format."""
    dom = {r["id"]: r["domain"] for r in (json.loads(l) for l in open(EVAL) if l.strip())}
    res = [{"id": g["id"], "domain": dom[g["id"]], "preferred": g["preferred"],
            **{m: {"key_points_covered": g[m]["kp"], "accuracy": g[m]["acc"]}
               for m in ("base", "finetuned")}}
           for g in json.load(open(FIRST_EVAL))]
    return {"ref": "base", "cand": "finetuned", "results": res, "skipped": []}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=OUT_DIR)
    ap.add_argument("--out", help="also write the markdown to this file")
    args = ap.parse_args()

    runs = []
    if os.path.exists(FIRST_EVAL) and not os.path.exists(os.path.join(args.dir, "results.json")):
        runs.append(first_eval())
    for path in sorted(glob.glob(os.path.join(args.dir, "results*.json"))):
        d = json.load(open(path))
        if "results" in d and d["results"]:
            runs.append(d)
    if not runs:
        raise SystemExit(f"no results*.json in {args.dir}; run scripts/judge.py first")

    lines = ["| Candidate vs reference | Questions | Key points: ref | Key points: cand "
             "| Accuracy: ref | Accuracy: cand | Cand W / T / L |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for d in runs:
        res, ref, cand = d["results"], d["ref"], d["cand"]
        kr, ar = stats(res, ref)
        kc, ac = stats(res, cand)
        w = sum(r["preferred"] == cand for r in res)
        t = sum(r["preferred"] == "tie" for r in res)
        lo = sum(r["preferred"] == ref for r in res)
        skipped = f" ({len(d['skipped'])} skipped)" if d.get("skipped") else ""
        lines.append(f"| {cand} vs {ref}{skipped} | {len(res)} | {kr:.0f}% | {kc:.0f}% "
                     f"| {ar:.2f} | {ac:.2f} | {w} / {t} / {lo} |")

    # per-domain key points for every answer file that was graded
    seen = {}
    for d in runs:
        for name in (d["ref"], d["cand"]):
            seen.setdefault(name, d["results"])
    lines += ["", "Key-point coverage by domain:", "",
              "| Answers | " + " | ".join(DOMAINS) + " | All |",
              "|---|" + "---:|" * (len(DOMAINS) + 1)]
    for name, res in seen.items():
        cells = [f"{stats(res, name, dom)[0]:.0f}%" for dom in DOMAINS]
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {stats(res, name)[0]:.0f}% |")

    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        open(args.out, "w").write(text)
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
