# Retrieval (RAG) experiment

## Why

The first held-out eval (40 questions, graded blind) showed the 928-row QLoRA
fine-tune of Qwen2.5-3B learned the answer style but not the facts: key-point
coverage 30% vs 29% for the base model, accuracy 1.75 vs 2.00 out of 5, and
12 wins, 9 ties, 19 losses. Threat intel was the weakest domain for both
models (18% and 20% of key points), and it is mostly lookup facts: CVE details,
ATT&CK technique IDs, data sources and detections.

A 3B model can't hold that many facts reliably, and fine-tuning on a few hundred
examples doesn't add many. Retrieval sidesteps this: look the facts up at answer
time and put them in the prompt.

## How it works

| Piece | What it does |
|---|---|
| `scripts/build_corpus.py` | Downloads the sources and writes ~220-word passages to `data/rag/corpus.jsonl` (git-ignored, rebuilt in seconds). |
| `rag.py` | BM25 search over the passages, pure Python with no extra dependencies. Keyword search fits because questions name exact IDs (T1059.001, CVE-2023-4966). |
| `eval_generate.py --rag` | Retrieves the top 4 passages per question and adds them to the user turn. The passage ids are saved with each answer. |
| `scripts/retrieval_check.py` | A cheap check, before any GPU time, of whether the retrieved text even contains the reference key points. |
| `scripts/judge.py --ref A --cand B` | Compares any two answer files with the same blind rubric. |
| `scripts/decontam.py --corpus` | Fails if any corpus passage contains an eval question's wording. |
| `scripts/rag_report.py` | Collects every graded comparison, including the first eval, into one table. |

Sources are general public references, not chosen per question:

| Source | Passages | Notes |
|---|---:|---|
| MITRE ATT&CK Enterprise v17.1 | 2,062 | Techniques, groups, software, mitigations, with detection notes |
| CISA KEV catalog | 1,810 | One short entry per exploited CVE |
| OWASP Cheat Sheet Series | 3,003 | Web app security how-tos |
| Wikipedia, 12 security categories | ? | Fills networking, crypto and CTF basics; couldn't be fetched from the build sandbox, so its size is unknown until it runs on Colab |
| Pentest reference (HF `Vyber07/cyber-security`, `penetration-testing/pentest-phd.json`) | ? | One ~5 KB reference file (PTES, OWASP, NIST, OSSTMM, test types, certs). The dataset is gated: accept its terms on Hugging Face and log in (`huggingface-cli login` or `HF_TOKEN`) or the source is skipped. Add more files from the repo to `HF_FILES` in `build_corpus.py` |
| Training answers (`seed_scaled.jsonl`) | 2,133 | Claude-written, so they may carry the same errors as the fine-tune |

`data/eval.jsonl` is never read when building the corpus.

## Retrieval check (no GPU)

Share of the 198 reference key points whose content words mostly appear in the
retrieved passages. This is a lexical proxy, not a grade. For scale, the same
proxy finds 16% of key points in the base model's own answers (the judge gave
it 29%).

| Corpus (no Wikipedia yet) | Top 4 | Top 6 |
|---|---:|---:|
| ATT&CK + KEV + OWASP | 15% | |
| + training answers | 26% | 32% |

Rerun on 2026-12-02 with the KEV and OWASP sources as of that day (9,008
passages, still without Wikipedia and the HF file, which were blocked from that
sandbox too): the same 15% and 26% / 32%. `decontam.py --corpus` found no eval
question in the corpus.

Retrieval finds the right document for nearly every ATT&CK and CVE question
(T1036, T1059.001, T1070.001, T1190, T1562.001, AS-REP roasting, NotPetya,
Stuxnet, all three CVEs). It finds little for networking and CTF questions
(BGP, VLAN hopping, Spectre, nmap scan types, RSA e=3, hash length extension),
which is what the Wikipedia source is meant to cover.

## What to run

The eval needs a GPU and the model weights from Hugging Face, so it runs in
Colab: open `notebooks/train_colab.ipynb` on a T4 runtime and run sections 1,
2 and 7 in order (about an hour). No training is needed. Section 7:

1. builds the corpus (with Wikipedia this time), checks it against the eval
   questions and prints the retrieval check
2. uses the graded answers from the first eval (`docs/eval/`) as the `base`
   and `finetuned` references, so the new numbers sit next to the old ones
3. optionally takes the fine-tuned adapter as an upload (the `results.zip`
   from a training run); without it, fine-tune + RAG is skipped
4. writes `base_rag.jsonl`, `base7b_rag.jsonl` and `finetuned_rag.jsonl`
5. grades `base_rag` and `base7b_rag` against `base`, and `finetuned_rag`
   against `finetuned`, with `scripts/judge.py` (needs `ANTHROPIC_API_KEY`,
   about $2 per comparison), then `scripts/rag_report.py` puts them in one
   table
6. downloads `rag_eval.zip` with all answers and grades

## Results

Pending the Colab run.
