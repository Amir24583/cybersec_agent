"""Check the held-out eval set for overlap with the training data.

Compares every question in data/eval.jsonl against every user question in the
training file, using the same normalization and similarity measure as
curate.py. An eval question that is a near-duplicate of a training question
would inflate the fine-tuned model's score, so this exits non-zero if any pair
reaches curate.py's duplicate threshold.

With --corpus it also checks the RAG corpus (data/rag/corpus.jsonl, built by
scripts/build_corpus.py): a passage that contains most of an eval question's
wording would hand the model the question's source, so it fails the same way.

Run: python scripts/decontam.py
     python scripts/decontam.py --corpus
"""
import argparse
import json
import os
import sys
from difflib import SequenceMatcher

sys.path.insert(0, os.path.dirname(__file__))
from curate import DUP_RATIO, norm  # noqa: E402

EVAL = "data/eval.jsonl"
TRAIN = "data/seed_scaled.jsonl"
CORPUS = "data/rag/corpus.jsonl"
WARN_RATIO = 0.6                   # report, but don't fail, above this
SHINGLE = 5                        # words per shingle for the corpus check
CORPUS_FAIL = 0.6                  # share of a question's shingles found in one passage


def shingles(text):
    w = norm(text).split()
    return {" ".join(w[i:i + SHINGLE]) for i in range(max(len(w) - SHINGLE + 1, 1))}


def check_corpus(evals):
    """Fail if one passage contains most of an eval question's 5-word runs."""
    qs = {e["id"]: shingles(e["question"]) for e in evals}
    index = {}
    for qid, sh in qs.items():
        for s in sh:
            index.setdefault(s, set()).add(qid)
    best = {qid: (0.0, "") for qid in qs}
    n = 0
    for line in open(CORPUS):
        if not line.strip():
            continue
        p = json.loads(line)
        n += 1
        hits = {}
        for s in shingles(p["title"] + " " + p["text"]):
            for qid in index.get(s, ()):
                hits[qid] = hits.get(qid, 0) + 1
        for qid, h in hits.items():
            share = h / len(qs[qid])
            if share > best[qid][0]:
                best[qid] = (share, p["id"])
    print(f"\ncorpus passages: {n}")
    fails = 0
    for qid, (share, pid) in best.items():
        if share >= CORPUS_FAIL / 2:
            tag = "FAIL" if share >= CORPUS_FAIL else "warn"
            fails += share >= CORPUS_FAIL
            print(f"  [{tag}] {qid}: {share:.0%} of its 5-word runs in passage {pid}")
    if fails:
        print(f"{fails} eval question(s) appear in the RAG corpus. Drop those passages.")
    else:
        print("No eval question appears in the RAG corpus.")
    return fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", action="store_true", help="also check the RAG corpus")
    args = ap.parse_args()
    evals = [json.loads(l) for l in open(EVAL) if l.strip()]
    train = [norm(json.loads(l)["messages"][1]["content"]) for l in open(TRAIN) if l.strip()]
    print(f"eval questions: {len(evals)} | training questions: {len(train)}\n")

    fails = 0
    for e in evals:
        q = norm(e["question"])
        best, best_q = 0.0, ""
        for t in train:
            r = SequenceMatcher(None, q, t).ratio()
            if r > best:
                best, best_q = r, t
        if best >= WARN_RATIO:
            tag = "FAIL" if best >= DUP_RATIO else "warn"
            fails += best >= DUP_RATIO
            print(f"  [{tag}] {e['id']} ratio {best:.2f}\n    eval:  {q[:100]}\n    train: {best_q[:100]}")

    if fails:
        print(f"\n{fails} eval question(s) duplicate training data. Rewrite them before evaluating.")
    else:
        print("\nNo eval question duplicates a training question.")
    if args.corpus:
        fails += check_corpus(evals)
    if fails:
        sys.exit(1)


if __name__ == "__main__":
    main()
