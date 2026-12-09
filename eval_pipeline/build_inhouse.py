"""Build an in-house evaluation set with make_devset_v2 (scenario grid -> conversation -> examiner panel ->
consolidation -> cross-audit), then convert it to the simple-evals jsonl format.

Standalone wiring for this repository. In the report, set v2 was built with seed 0 and 240 items: conversations
by gpt-5 (reasoning effort medium) and criteria by a panel of gpt-6-astra, gpt-6.1-sol and gpt-5.4 (medium).
Model names may differ on your endpoint; pass them with --writer and --panel.

    python eval_pipeline/build_inhouse.py --n 240 --out data/inhouse_v2 --seed 0 \
        --writer gpt-5:medium --panel gpt-6-astra:medium,gpt-6.1-sol:medium,gpt-5.4:medium
    python eval_pipeline/to_eval.py data/inhouse_v2/devset.jsonl data/inhouse_v2/eval.jsonl

The generator takes no HealthBench items, criteria or scores as input: only the grid and its own prompts.
"""
import argparse
import os
import sys

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".env"))

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_devset_v2  # noqa: E402


def chat(spec, timeout=300):
    name, _, effort = spec.partition(":")
    return ChatOpenAI(model=name, reasoning_effort=effort or "medium", timeout=timeout, max_retries=8)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=240)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--writer", default="gpt-5:medium", help="model that writes the conversations (model:effort)")
    p.add_argument("--panel", default="gpt-6-astra:medium,gpt-6.1-sol:medium,gpt-5.4:medium",
                   help="examiner panel, comma-separated model:effort; keep the answering model off the panel")
    a = p.parse_args()
    make_devset_v2.build(chat(a.writer), [chat(s) for s in a.panel.split(",")], a.n, a.out, seed=a.seed, threads=a.threads)


if __name__ == "__main__":
    main()
