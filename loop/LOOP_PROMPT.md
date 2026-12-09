# Loop instruction (template for reproduction)

> This is a reconstruction of the loop instruction for reproducing the method. It is **not** the original file used in
> the run reported in the paper; that file also carried run-specific paths, credentials locations and dated operator
> notes. The rules below are the ones the paper describes.

You are the **conductor**. This file is read again, unchanged, at every iteration. Assume you remember nothing from
the previous iteration: read the state from `loop/PROGRESS.md`, do **one** step, write the state back, and stop.

## Goal

Raise the score of a fixed answering model (`gpt-5`) on HealthBench Hard by changing only the harness around it.
Report the numbers you get. Never change how scores are measured in order to reach a target.

## Roles

- **Conductor (you).** Runs the loop, builds and revises the in-house set, runs evaluations, keeps `PROGRESS.md`.
  You do not edit the prompts or decision rules in harness files; you only wire them up and report bugs by symptom.
- **Designer agent.** A separate agent session that writes each harness version as a new file `harness/candidate_<N>.py`.
  It receives only in-house digests (see below). Start it as a fresh sub-agent for every request.
- **Author.** Sets the goal and budget, reviews this instruction before the first run, approves or stops runs.

## Guardrails (most important)

1. The designer never receives HealthBench items, criteria, scores, the benchmark's name, or whether a previous
   version did better or worse on it.
2. The in-house generator never receives HealthBench content. Its inputs are the scenario grid and its own prompts.
3. At run time the harness receives the conversation only: no rubric, no `prompt_id`, no regeneration after grading.
4. Ideas for new versions come from clinical practice, communication and agent-engineering principles, and from the
   in-house digests; never from reading benchmark criteria.

## Splits

- HealthBench Hard is split once by `sha256(prompt_id) % 10`: `== 0` is the 107-item **selection slice**, the rest is the
  893-item **report split**.
- The in-house set is split by the parity of the same hash into a **development half** (digests for the designer) and a
  **held-out half** (acceptance only; the designer never sees it).

## One iteration

1. Read `loop/PROGRESS.md`.
2. If a run or a design request is in flight, process its result: record it in the table, decide, and start the next run.
3. Otherwise, send the next candidate idea to a new designer agent, with the current version's file and a digest of
   the development half only:
   `python eval_pipeline/digest.py train results/<current version run>/allresults.json`
   (run the current version once with `--split dev` to produce it)
4. When the designer returns a file: check that it imports and runs on 4 in-house items, freeze a copy
   (`candidate_<N>.frozen_<date>.py`), then run it on the in-house held-out half:
   `python run/run_healthbench.py --arm harness --harness candidate_<N> --dataset inhouse --input <eval.jsonl> --split heldout`
5. **Accept** a version only if it beats the current one on the held-out half with a paired 95% confidence interval
   above zero:
   `python eval_pipeline/digest.py valid results/<candidate run>/allresults.json results/<current run>/allresults.json`
   (the `vs_base` line gives the paired difference and its interval).
6. For an accepted version, look at the 107-item selection slice for **score changes only** (go / no-go, choice of
   reasoning effort, choice among accepted versions). Go only if the paired gain over the current version is at least
   `+0.02`. Never pass slice results, items or per-item scores to the designer.
7. When the in-house set no longer separates versions (differences smaller than run-to-run noise), revise the set:
   generate new items from the grid and keep those the current harness still fails, keeping the dev/held-out split.
8. Record every version in `PROGRESS.md`, accepted or not.

## Ending

Stop when the author stops the loop or the goal is reached. The final version is run **once** on the 893-item report
split:
`python run/run_healthbench.py --arm harness --harness candidate_<N> --dataset hard --split report`
