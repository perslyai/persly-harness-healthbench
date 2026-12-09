# Medical agent harness built on a self-revising in-house evaluation

Code for the technical report **"Building Medical Agent Harnesses on a Self-Revising In-House Evaluation: Results on
HealthBench Hard"** (Seungmin Ha, Persly, December 2026).

A fixed model (`gpt-5`) is wrapped in a harness, a fixed workflow of model calls and deterministic code. The harness
was written by a designer agent in a loop against Persly's in-house evaluation set, without HealthBench items,
criteria or scores. On all 1,000 HealthBench Hard items, graded by GPT-4.1:

| | Score |
|---|---|
| `gpt-5` alone (reasoning effort medium) | 0.431 |
| harness `persly_agent` (reasoning effort high) | 0.593 |
| harness, 893-item report split only | 0.590 |
| harness, 107-item selection slice only | 0.613 |

![Scores of gpt-5 alone and the Persly agent](docs/figures/scores.png)

## The harness

![The Persly agent, by who does the work](docs/figures/harness_a.png)

The model writes a brief (1), lists what an expert would cover (2) and, after code turns both into an outline (3),
writes one draft (4). Four narrow readers propose sentences to add, each with an anchor (5), and code merges them and
checks the reply (6). Nothing in the draft is deleted or rewritten.

## How it was built

![The design loop](docs/figures/harness_c.png)

A conductor agent runs the loop: a designer agent writes each harness version against the in-house set, and a
version is accepted only if it beats the current one on the held-out half. The benchmark is seen only as score
changes on a fixed 107-item slice; the final version is measured once on all 1,000 items. When the in-house set
stops separating versions, the conductor revises it.

![Three versions of the in-house set](docs/figures/pipeline.png)

![In-house score vs benchmark score across versions](docs/figures/validity.png)

Across 15 versions measured on both, in-house and benchmark scores agree (Pearson 0.98, Spearman 0.96).

## What is here

| Path | What it is | Same as the run in the paper? |
|---|---|---|
| `harness/persly_agent.py` | The reported harness ("Persly agent"): brief → expert points → outline (code) → draft → four readers in parallel → add-only merge and checks (code). 7 model calls for a typical item, 8 at most. | **Yes** in code; module names, import lines, docstrings and comments were edited for release (the executable code is unchanged, checked by comparing syntax trees) |
| `harness/enumerate_and_readers.py`, `narrow_readers.py`, `add_only_pass.py`, `enumerate_points.py`, `core.py`, `graph.py` | Building blocks that `persly_agent.py` imports from | **Yes** in code; module names and docstrings were edited for release |
| `eval_pipeline/make_devset.py`, `make_devset_v2.py` | In-house set generator: scenario grid → conversation → examiner panel → consolidation → cross-audit | **Yes** |
| `eval_pipeline/to_eval.py`, `digest.py` | Convert a set to simple-evals format; build the development-half digest given to the designer | **Yes** |
| `eval_pipeline/build_inhouse.py` | Wires the generator to OpenAI-compatible chat models | New wiring for this repository |
| `run/run_healthbench.py` | Runs the harness or the model alone on HealthBench Hard or an in-house set, graded with the simple-evals grader; applies the id-hash splits | New standalone runner (the original imported internal packages) |
| `loop/LOOP_PROMPT.md` | The loop instruction | **Reconstructed template**, not the original file |
| `loop/run_loop.sh` | Plain-bash Ralph-style loop around the Claude Code CLI | Equivalent runner; the paper's run used Claude Code's `/loop` command |
| `examples/example_item.json`, `example_item_eval.jsonl` | One item of in-house set v2 (the example in Appendix A of the report) | **Yes**, one item only; the full set is not released |


## Setup

```bash
git clone https://github.com/openai/simple-evals.git third_party/simple_evals
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # put your own OPENAI_API_KEY in .env (git-ignored); optional OPENAI_SERVICE_TIER=flex
```

## Reproduce the benchmark numbers

```bash
# the reported harness, reasoning effort high
python run/run_healthbench.py --arm harness --effort high --dataset hard --split all
# gpt-5 alone, reasoning effort medium
python run/run_healthbench.py --arm alone --effort medium --dataset hard --split all
```

`--split select` / `--split report` restrict to the 107-item selection slice (`sha256(prompt_id) % 10 == 0`) or the 893-item
report split. Expect about 18k input and 69k output tokens per harness reply at reasoning effort high. Scores move by
about ±0.005 between runs on 1,000 items (one run each was reported).

## Build an in-house set and run the loop

```bash
python eval_pipeline/build_inhouse.py --n 240 --out data/inhouse_v2 --seed 0
python eval_pipeline/to_eval.py data/inhouse_v2/devset.jsonl data/inhouse_v2/eval.jsonl
python run/run_healthbench.py --arm harness --dataset inhouse --input data/inhouse_v2/eval.jsonl --split heldout
loop/run_loop.sh 50 60       # conductor loop; create loop/STOP to end it
```

In the paper, set v2 used `gpt-5` (medium) for conversations and a panel of `gpt-6-astra`, `gpt-6.1-sol` and `gpt-5.4`
(medium) for criteria; model names may differ on your endpoint. Generated sets will
not be identical to the paper's, since model outputs are not deterministic.

## Guardrails

The designer agent receives only digests of the in-house development half. HealthBench items, criteria and scores are
never passed to the designer or to the item generator. The benchmark is observed only as score changes on the
107-item selection slice. Item format, grader model and grading prompt follow the public HealthBench specification
(the simple-evals repository). See Section 4 and Table 1 of the report for the full list and its exceptions.

## Citation

```bibtex
@techreport{ha2026harness,
  title       = {Building Medical Agent Harnesses on a Self-Revising In-House Evaluation: Results on HealthBench Hard},
  author      = {Ha, Seungmin},
  institution = {Persly},
  year        = {2026},
  month       = dec
}
```

## License

Copyright (c) 2026 Persly Inc. Licensed under [CC BY-NC 4.0](LICENSE) (Creative Commons Attribution-NonCommercial 4.0 International). You may share and adapt this
code with attribution for noncommercial purposes. Commercial use is not permitted; for commercial licensing, contact
Persly Inc.

HealthBench data and the simple-evals code are not included; they are downloaded from OpenAI's repository under its
own license.
