"""Run the harness (or the model alone) on HealthBench Hard or on an in-house set, graded as HealthBench grades.

This is a standalone runner written for this repository. The experiments in the report were run with an
internal runner that did the same steps (same harness modules, same grader model and grading prompt, same
id-hash split); that runner imported internal packages and is not included.

Setup:
    git clone https://github.com/openai/simple-evals.git third_party/simple_evals
    pip install -r requirements.txt
    cp .env.example .env   # then put your own OPENAI_API_KEY in .env

Examples:
    # the reported harness, reasoning effort high, on the 107-item selection slice
    python run/run_healthbench.py --arm harness --effort high --dataset hard --split select
    # gpt-5 alone, reasoning effort medium, on the 893-item report split
    python run/run_healthbench.py --arm alone --effort medium --dataset hard --split report
    # the harness on an in-house set (simple-evals jsonl, see eval_pipeline/to_eval.py)
    python run/run_healthbench.py --arm harness --dataset inhouse --input examples/example_item_eval.jsonl
"""
import argparse
import hashlib
import json
import os
import sys
import threading
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "harness"))
sys.path.insert(0, str(ROOT / "third_party"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")  # OPENAI_API_KEY and optional OPENAI_SERVICE_TIER from your own .env

from langchain_openai import ChatOpenAI  # noqa: E402
from simple_evals import common  # noqa: E402
from simple_evals.healthbench_eval import HealthBenchEval  # noqa: E402
from simple_evals.sampler.chat_completion_sampler import (  # noqa: E402
    OPENAI_SYSTEM_MESSAGE_API,
    ChatCompletionSampler,
)
from simple_evals.types import SamplerBase, SamplerResponse  # noqa: E402


def in_selection_slice(prompt_id):
    """The 107-item selection slice of HealthBench Hard: sha256(prompt_id) % 10 == 0. The other 893 are the report split."""
    return int(hashlib.sha256(prompt_id.encode()).hexdigest(), 16) % 10 == 0


def in_development_half(prompt_id):
    """In-house sets are split by the parity of the same hash: development half (shown to the designer) and held-out half."""
    return int(hashlib.sha256(prompt_id.encode()).hexdigest(), 16) % 2 == 0


class HarnessSampler(SamplerBase):
    """Gives the harness the conversation only (no rubric, no prompt_id) and returns its final reply."""

    def __init__(self, model, module):
        self.model, self.module = model, module
        self.aux, self.lock = [], threading.Lock()

    def __call__(self, message_list):
        text, aux, _responses = self.module.run(self.model, message_list)
        with self.lock:
            self.aux.append(aux)
        return SamplerResponse(response_text=text, actual_queried_message_list=message_list, response_metadata={})


class AloneSampler(SamplerBase):
    """The same model answering the conversation directly, without the harness."""

    def __init__(self, model):
        self.model = model

    def __call__(self, message_list):
        import core

        reply = self.model.invoke(message_list)
        return SamplerResponse(response_text=core._text_of(reply), actual_queried_message_list=message_list, response_metadata={})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=["harness", "alone"], required=True)
    p.add_argument("--harness", default="persly_agent", help="harness module in harness/ (the reported one is persly_agent)")
    p.add_argument("--model", default="gpt-5")
    p.add_argument("--effort", default="high", help="reasoning effort (report: harness high, model alone medium)")
    p.add_argument("--dataset", choices=["hard", "inhouse"], default="hard")
    p.add_argument("--input", help="in-house set in simple-evals jsonl format (for --dataset inhouse)")
    p.add_argument("--split", choices=["all", "select", "report", "dev", "heldout"], default="all")
    p.add_argument("--n", type=int, help="first n items of the split, in a fixed hash order")
    p.add_argument("--threads", type=int, default=20)
    p.add_argument("--service-tier", default=os.environ.get("OPENAI_SERVICE_TIER") or None,
                   help="service tier for the answering model, e.g. flex (default: account default)")
    p.add_argument("--out", default=str(ROOT / "results"))
    a = p.parse_args()

    extra = {"service_tier": a.service_tier} if a.service_tier else {}
    model = ChatOpenAI(model=a.model, reasoning_effort=a.effort, timeout=900, max_retries=8, **extra)
    if a.arm == "harness":
        import importlib

        sampler = HarnessSampler(model, importlib.import_module(a.harness))
    else:
        sampler = AloneSampler(model)

    # Grader: GPT-4.1 with the grading prompt of simple-evals, as HealthBench specifies.
    grader = ChatCompletionSampler(model="gpt-4.1-2025-04-14", system_message=OPENAI_SYSTEM_MESSAGE_API, max_tokens=2048)
    if a.dataset == "hard":
        ev = HealthBenchEval(grader_model=grader, n_threads=a.threads, subset_name="hard")
    else:
        ev = HealthBenchEval(grader_model=grader, n_threads=a.threads, input_path=a.input)

    keep = {
        "all": lambda pid: True,
        "select": in_selection_slice,
        "report": lambda pid: not in_selection_slice(pid),
        "dev": in_development_half,
        "heldout": lambda pid: not in_development_half(pid),
    }[a.split]
    ev.examples = [e for e in ev.examples if keep(e["prompt_id"])]
    if a.n:
        ev.examples = sorted(ev.examples, key=lambda e: hashlib.sha256(("pilot" + e["prompt_id"]).encode()).hexdigest())[: a.n]
    print(f"dataset={a.dataset} split={a.split} items={len(ev.examples)} arm={a.arm} model={a.model}:{a.effort}", flush=True)

    result = ev(sampler)
    out = Path(a.out) / f"{a.dataset}_{a.arm}_{a.model}-{a.effort}_{a.split}_{datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True)
    (out / "report.html").write_text(common.make_report(result))
    (out / "metrics.json").write_text(json.dumps(dict(sorted((result.metrics | {"score": result.score}).items())), indent=2))
    # per-item grades, read by eval_pipeline/digest.py (designer digests and paired comparisons)
    (out / "allresults.json").write_text(json.dumps({"score": result.score, "metadata": result.metadata}, ensure_ascii=False))
    if a.arm == "harness":
        (out / "aux.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in sampler.aux))
    print(f"score={result.score:.4f} -> {out}")


if __name__ == "__main__":
    main()
