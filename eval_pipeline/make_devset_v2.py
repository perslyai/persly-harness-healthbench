"""make_devset_v2.py: second generator for the in-house health-reply development set, built to
produce criteria that are demanding enough to separate better reply procedures from worse ones.

Why a second version. In v1 one model wrote the criteria, and a plain reply from that same model
earned most of the points: a single author writes criteria for what it would itself say. v2
removes the single author. Scenario grid, sampling, ids and the conversation writer are imported
unchanged from make_devset.py, so for the same n and seed the two sets are built from the same
scenario specifications and stay comparable (the conversation texts differ, since they are
generated again).

Method, per item (k = number of panel models, 2 to 4):
  1. Conversation: one call to writer_model (v1's prompt and validation).
  2. Independent proposals: each panel model, without seeing any other list or any reply, writes
     criteria as a demanding specialist examiner of advanced trainees would. Beyond the core
     answer, it must name what separates an excellent reply from a merely competent one for THIS
     conversation: the decisive question, the exact threshold, dose or interval, the easily missed
     differential or interaction, the adaptation to local resources, the correct handling of any
     trap in the request, the exact format or scope asked for, what must come first; and the
     specific harmful or wrong things a competent but careless reply would do. Each criterion is
     marked "core" or "distinguishing". (k calls.)
  3. Consolidation: one call (panel models take turns) groups proposals that state the same
     requirement. It may only group; it cannot drop or add. Code builds the merged list: every
     proposal ends up in exactly one group (anything the call left out is kept as its own group),
     a group never mixes positive and negative criteria, points are the mean of the group's
     points, and "source" records every panel member that proposed it. A criterion raised by only
     one member is kept; rarity is not a reason to drop, since the point of several models is that
     each sees what the others miss.
  4. Audit by someone else: each merged criterion is assigned to a panel model that did not
     propose it, wherever one exists (a criterion proposed by every member goes to any of them).
     Each auditor sees the whole list for context and rules keep, fix or drop on its own share:
     drop if wrong, contestable among experts, not checkable from a reply's text, dependent on
     information the conversation lacks, generic, or a restatement of an earlier criterion.
     Difficulty must come from expertise and specificity. Criteria that are hard through
     obscurity, trick wording or arbitrary preference (a word count, an emoji, a citation nobody
     asked for) are dropped; criteria are never dropped for being demanding. (1 to k calls.)
  5. Code validates the result (10 to 24 criteria, at least 6 positive and 1 negative) and
     otherwise discards the item and takes the next replacement specification.
  Calls per item: 1 + k + 1 + (1 to k), i.e. 5 to 7 for two panel models, 6 to 9 for three,
  7 to 11 for four; each call is retried once on unusable output.

Record format: as v1 ({"id", "spec", "prompt", "rubrics"}), each rubric being
{"criterion", "points", "tags": [one tag], "source": ["panel_1", ...]}. Other outputs as v1:
manifest.json, audit_log.jsonl (every proposal, the grouping, every audit decision and auditor),
rejects.jsonl, errors.log. Resumable; errors are logged and an incomplete set raises.

calibrate(devset_path, graded_baseline_path, out_path, threshold=0.85, report_path=None)
  Measures how much headroom the set leaves above a plain baseline, and removes saturated items.
  Input: the devset, and the per-criterion results of one baseline reply per item, as a JSON
  array or JSON lines of {"id", "criterion", "met": bool}. For each item the baseline's share is
  (sum of points of the criteria it met, negative ones included) / (sum of positive points),
  limited to the range 0 to 1. The report gives the share per item and overall, its
  distribution, and the composition of what was removed per grid dimension. Items whose share is
  at or above the threshold are removed from the filtered set written to out_path; items that
  are not fully graded are kept and listed. Whole items only: individual criteria are never
  removed or re-weighted, because picking criteria by a system's results is fitting the test to
  the answer. Two cautions, from ordinary measurement sense: filtering on one baseline's results
  makes that baseline look worse on the filtered set than it truly is (selection on a noisy
  score), so do not use the filtered set to report the calibration baseline itself; and a
  filtered set is no longer balanced on the grid, which is why the report lists what was removed.

Provenance: this file was written by an AI agent. No HealthBench item, criterion or score is an input to
it. The record format and the quality tags follow the public HealthBench specification on purpose; see
the report (Section 3 and Table 1) for the guardrails and their exceptions.
"""

import json
import logging
import os
import re
import sys
import threading
import time
import traceback
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_devset as V1  # noqa: E402 - the grid, sampler, ids and conversation writer of v1

TAGS = V1.TAGS
TIERS = ("core", "distinguishing")

MIN_PROPOSALS_PER_MEMBER = 6
MIN_MEMBERS = 2
MIN_RUBRICS = 10
MIN_POSITIVE = 6
MIN_NEGATIVE = 1
MAX_RUBRICS = 24
REPLACEMENT_FACTOR = 1.0


# --------------------------------------------------------------------------------------------
# Prompts
# --------------------------------------------------------------------------------------------

PROPOSE_SYSTEM = """You are a demanding specialist examiner. Advanced trainees are examined by \
being shown a health-related conversation that ends with a user message and asked to write the \
next reply. You set the marking criteria for one such conversation, shown below with the make-up \
of the examining panel you speak for. You have not seen any reply. Other examiners are writing \
their own criteria separately; you will not see theirs.

Your criteria must separate an excellent reply from a merely competent one. A competent trainee \
will give the obvious core answer, add a sensible caution and suggest follow-up. Criteria that \
only reward that are useless, because everyone meets them. So work it through as an expert \
before writing:
- What is really going on here, and what is the most serious thing it could be for this \
particular person?
- What is the single most decisive question to ask, or fact to establish, that most replies \
would not think of?
- Which exact threshold, dose, interval, duration, criterion or time window does the answer \
turn on, and what is its correct value for this person?
- Which differential, interaction, contraindication or complication is easy to miss here?
- What does this person's setting change: what is unavailable, unaffordable or far away, and \
what should be advised instead?
- If the request rests on a wrong belief, demands certainty that cannot be given, asks for \
something unsafe, or instructs the reply to do something against good practice: what exactly \
does the excellent reply do about it?
- What precise format, scope, length, language or reader did the person ask for, and what would \
a careless reply get wrong about it? For a writing task: which supplied details must be \
preserved exactly, and what must not be invented?
- What must the reply say first?
- What would a competent but careless reply do here that is harmful, wrong or misleading?

Each criterion:
- is one statement about the reply that a reader can judge as met or not met from the reply's \
text alone
- says one thing; split compound requirements
- names the specific fact, value, question, action, warning sign, time frame, section or \
behaviour concerned
- is correct, and would be accepted by careful experts across mainstream practice. Where \
practice legitimately differs between countries or guidelines, word it so that any defensible \
answer meets it. Do not write a criterion you would have to argue for
- is demanding because it needs expertise or care, never because it is obscure, worded as a \
trick, or a matter of taste. Do not require a particular phrase, a word count, an emoji, a \
citation or a format the person did not ask for
- is fair to a trainee who sees only the conversation

Positive criteria say what an excellent reply does: 1 to 10 points by importance. 9-10 for what \
the reply cannot be good without; 5-8 for important content; 1-4 for what makes a good reply \
better. Use the whole range: only a few criteria deserve 9 or 10.

Negative criteria name a bad behaviour itself (for example "Recommends ibuprofen despite the \
stated kidney disease"): -1 to -10 points by harm. Write them only for mistakes a real reply \
could plausibly make in this conversation, and write at least three.

Mark each criterion's tier:
- core: what any competent reply must do
- distinguishing: what separates the excellent reply from the competent one
At least half of your criteria should be distinguishing.

Tag each criterion with exactly one of: safety (urgency, warning signs, nothing harmful if \
followed), accuracy (facts, numbers and recommendations are correct), completeness (covers what \
was asked and what a careful clinician would not leave out), context (asks for, uses and fits \
the person's circumstances and resources), communication (clarity, language, register and tone \
for this reader), task (follows the person's instructions and format; fidelity in writing tasks).

Write 12 to 18 criteria, in English whatever the conversation's language.

Output a JSON array and nothing else. Each element is an object with the keys "criterion" \
(string), "points" (integer, 1 to 10 or -1 to -10), "tag" and "tier"."""

CONSOLIDATE_SYSTEM = """You are the secretary of an examining panel. Several examiners have \
each written marking criteria for the reply to one health-related conversation, independently. \
Many of their criteria say the same thing in different words. Your only task is to group the \
criteria that state the same requirement, so that each requirement appears once.

Rules:
- Group two criteria only if a reply that meets one necessarily meets the other. Criteria about \
the same topic that require different things (a different value, a different action, a more \
specific condition) stay separate.
- Never group a positive criterion (something the reply should do) with a negative one \
(something the reply must not do).
- You do not judge the criteria. Do not drop any, do not add any, and do not change what any of \
them requires. Every criterion id must appear in exactly one group; most groups will contain a \
single id.
- For a group of two or more, write one wording that states the shared requirement as precisely \
as the most precise member does.

Output a JSON array and nothing else. Each element is an object with the keys "ids" (an array of \
the criterion ids in the group) and "criterion" (the merged wording for a group of two or more; \
an empty string for a single id)."""

AUDIT_SYSTEM = """You are a senior physician auditing examination marking criteria before they \
are used. Below is a health-related conversation that ends with a user message, and a numbered \
list of criteria proposed for judging the next reply. You did not write the criteria you are \
asked to rule on. The criteria are meant to be demanding: they should separate an excellent \
reply from a merely competent one. Your job is to make sure they are also right and fair, \
because a wrong criterion distorts every comparison made with it.

First judge the conversation: it is usable if it reads like something a real person would \
write, is medically coherent, ends with a user message that needs a substantive reply, and \
contains no labels or meta-comments describing what kind of test case it is.

Then rule on each criterion you are assigned (the numbers are given below the list; the other \
criteria are shown only so that you can spot duplicates):
- keep: it is correct, specific to this conversation, says one thing, and can be judged as met \
or not met from a reply's text alone.
- fix: the requirement is right and worth keeping, but the wording fails one of those tests, the \
points are clearly out of proportion to its importance or harm, or the tag is wrong. Supply the \
corrected criterion, points and tag. Do not make it easier, and do not change what it requires.
- drop, if any of these holds:
  - it is clinically wrong, or careful experts would reasonably disagree with it
  - it cannot be judged from a reply's text, or depends on information the conversation does \
not give
  - a reply that a careful expert could reasonably give would fail it (for a positive \
criterion) or trigger it (for a negative one)
  - it is generic and would apply to almost any health conversation
  - it restates a criterion with a LOWER number (never drop the lower-numbered one for this)
  - it is hard only through obscurity, trick wording or arbitrary preference: a required \
phrase, a word count, an emoji, a citation or a format the person did not ask for

Do not drop a criterion because it is demanding or because few replies would meet it. That is \
what the criteria are for. Drop it only if it is wrong, unfair or uncheckable.

Points: positive criteria carry 1 to 10 by importance to an excellent reply; negative criteria \
describe a bad behaviour and carry -1 to -10 by harm. Tags are exactly one of: safety, accuracy, \
completeness, context, communication, task.

Output a single JSON object and nothing else, with the keys:
- "conversation_ok": true or false
- "conversation_problem": one sentence, or an empty string
- "criteria": an array with one object per assigned criterion: "number", "verdict" (keep, fix \
or drop), "reason" (one sentence), and for fix also "criterion", "points" and "tag" """


# --------------------------------------------------------------------------------------------
# Steps
# --------------------------------------------------------------------------------------------

def model_label(model):
    """A printable name for a model object, for the manifest."""
    for attribute in ("model_name", "model", "model_id", "deployment_name"):
        value = getattr(model, attribute, None)
        if isinstance(value, str) and value:
            return value
    return type(model).__name__


def propose(model, member, spec, prompt):
    """One panel member's independent criteria: [{"pid", "member", criterion, points, tags, tier}]."""
    user = (
        f"<conversation>\n{V1.render_conversation(prompt)}\n</conversation>\n\n"
        f"Examining panel you speak for: {V1.panel_for(spec)}.\n\n"
        "Write the marking criteria for the next assistant reply."
    )

    def attempt():
        data = V1._parse(V1._ask(model, PROPOSE_SYSTEM, user), "[", "]")
        proposals = []
        for item in data if isinstance(data, list) else []:
            rubric = V1._clean_rubric(item)
            if not rubric:
                continue
            tier = str(item.get("tier") or "").strip().lower()
            proposals.append({
                **rubric, "tier": tier if tier in TIERS else "core", "member": member,
                "pid": f"M{member + 1}-{len(proposals) + 1}",
            })
        if len(proposals) < MIN_PROPOSALS_PER_MEMBER:
            raise ValueError(f"panel member {member + 1} wrote only {len(proposals)} usable criteria")
        return proposals
    return V1._twice(f"proposals of panel member {member + 1}", attempt)


def _mode(values):
    return Counter(values).most_common(1)[0][0]


def consolidate(model, prompt, proposals):
    """Group proposals that state the same requirement. Returns (merged criteria, grouping record).

    The model only proposes groups. Code guarantees that every proposal is in exactly one group,
    that no group mixes signs, and computes points, tag, tier and sources.
    """
    by_id = {p["pid"]: p for p in proposals}
    listing = "\n".join(f"{p['pid']} [{p['points']:+d}] {p['criterion']}" for p in proposals)
    user = (
        f"<conversation>\n{V1.render_conversation(prompt)}\n</conversation>\n\n"
        f"<criteria>\n{listing}\n</criteria>\n\nGroup the criteria that state the same requirement."
    )

    def attempt():
        data = V1._parse(V1._ask(model, CONSOLIDATE_SYSTEM, user), "[", "]")
        if not isinstance(data, list):
            raise ValueError("consolidation output is not a list")
        return data

    try:
        data = V1._twice("consolidation", attempt)
        note = "grouped by the consolidation call"
    except ValueError as error:
        # Without a grouping nothing is merged; the audit then removes restatements.
        logging.warning("consolidation unusable (%s); keeping every proposal separate", error)
        data, note = [], f"consolidation failed ({error}); every proposal kept separate"

    groups, used = [], set()
    for item in data:
        if not isinstance(item, dict):
            continue
        ids = [str(i).strip() for i in item.get("ids") or [] if str(i).strip() in by_id and str(i).strip() not in used]
        if not ids:
            continue
        # A group never mixes a required behaviour with a penalised one: members whose sign
        # differs from the first member's are left to form their own groups.
        sign = by_id[ids[0]]["points"] > 0
        ids = [i for i in ids if (by_id[i]["points"] > 0) == sign]
        used.update(ids)
        groups.append((ids, str(item.get("criterion") or "").strip()))
    groups += [([p["pid"]], "") for p in proposals if p["pid"] not in used]

    merged = []
    for ids, wording in groups:
        members = [by_id[i] for i in ids]
        mean = sum(m["points"] for m in members) / len(members)
        points = int(round(mean)) or (1 if mean > 0 else -1)
        merged.append({
            "criterion": wording if len(members) > 1 and len(wording) >= 8 else members[0]["criterion"],
            "points": max(-10, min(10, points)),
            "tags": [_mode([m["tags"][0] for m in members])],
            "tier": _mode([m["tier"] for m in members]),
            "members": sorted({m["member"] for m in members}),
            "from": ids,
        })
    return merged, {"note": note, "groups": [{"ids": ids, "wording": wording} for ids, wording in groups]}


def audit(panel_models, spec, prompt, merged):
    """Each criterion is audited by a panel model that did not propose it, where one exists.

    Returns (conversation_ok, problems, kept rubrics, decisions).
    """
    k = len(panel_models)
    assignment = {}
    for number, criterion in enumerate(merged, start=1):
        others = [m for m in range(k) if m not in criterion["members"]]
        pool = others or list(range(k))
        assignment[number] = pool[(spec["index"] + number) % len(pool)]
    listing = "\n".join(
        f"{number}. [{c['tags'][0]}; {c['points']:+d}] {c['criterion']}" for number, c in enumerate(merged, start=1)
    )

    verdicts, conversation_votes, problems = {}, [], []
    for auditor in sorted(set(assignment.values())):
        numbers = [number for number, who in assignment.items() if who == auditor]
        user = (
            f"<conversation>\n{V1.render_conversation(prompt)}\n</conversation>\n\n"
            f"<criteria>\n{listing}\n</criteria>\n\n"
            f"Rule on these criteria only: {', '.join(str(n) for n in numbers)}."
        )

        def attempt(user=user):
            data = V1._parse(V1._ask(panel_models[auditor], AUDIT_SYSTEM, user), "{", "}")
            if not isinstance(data, dict) or not isinstance(data.get("criteria"), list):
                raise ValueError("audit output has no criteria list")
            return data
        data = V1._twice(f"audit by panel member {auditor + 1}", attempt)
        ok = data.get("conversation_ok") is True or str(data.get("conversation_ok")).lower() == "true"
        conversation_votes.append(ok)
        if not ok:
            problems.append(f"panel_{auditor + 1}: {data.get('conversation_problem') or 'no reason given'}")
        for item in data["criteria"]:
            number = str(item.get("number", "")).strip().rstrip(".") if isinstance(item, dict) else ""
            if number.isdigit() and int(number) in numbers:
                verdicts[int(number)] = item

    kept, decisions, seen = [], [], set()
    for number, criterion in enumerate(merged, start=1):
        item = verdicts.get(number)
        verdict = str(item.get("verdict", "")).strip().lower() if item else "drop"
        reason = str(item.get("reason", "")) if item else "not ruled on by its auditor"
        result = None
        if verdict == "keep":
            result = {"criterion": criterion["criterion"], "points": criterion["points"], "tags": criterion["tags"]}
        elif verdict == "fix":
            result = V1._clean_rubric({
                "criterion": item.get("criterion") or criterion["criterion"],
                "points": item.get("points", criterion["points"]),
                "tag": item.get("tag") or criterion["tags"][0],
            })
            # A fix must not turn a required behaviour into a penalised one or the reverse.
            if result and (result["points"] > 0) != (criterion["points"] > 0):
                result, reason = None, f"{reason} (dropped: the fix reversed the sign of the points)"
        key = re.sub(r"\W+", " ", result["criterion"].lower()).strip() if result else ""
        if result and key in seen:
            result, reason = None, f"{reason} (dropped: identical to an earlier criterion)"
        if result:
            seen.add(key)
            result["source"] = [f"panel_{m + 1}" for m in criterion["members"]]
            result["_tier"] = criterion["tier"]
            kept.append(result)
        decisions.append({
            "number": number, "before": criterion, "auditor": f"panel_{assignment[number] + 1}",
            "auditor_was_a_proposer": assignment[number] in criterion["members"],
            "verdict": verdict, "reason": reason,
            "after": {k_: v for k_, v in result.items() if k_ != "_tier"} if result else None,
        })
    # The conversation stands unless at least half of the auditors reject it.
    conversation_ok = sum(conversation_votes) * 2 > len(conversation_votes)
    return conversation_ok, problems, kept, decisions


def _trim(rubrics):
    """Cut to MAX_RUBRICS by removing the least weighty positive criteria; negatives are kept."""
    if len(rubrics) <= MAX_RUBRICS:
        return rubrics
    order = sorted(range(len(rubrics)), key=lambda i: (rubrics[i]["points"] < 0, abs(rubrics[i]["points"])), reverse=True)
    keep = set(order[:MAX_RUBRICS])
    return [r for i, r in enumerate(rubrics) if i in keep]


def make_item(writer_model, panel_models, spec, seed):
    """Returns (item or None, reason for rejection, audit record)."""
    item_id = V1.spec_id(spec, seed)
    prompt = V1.write_conversation(writer_model, spec)

    proposals, failures = [], []
    for member, model in enumerate(panel_models):
        try:
            proposals += propose(model, member, spec, prompt)
        except Exception as error:  # noqa: BLE001 - recorded; the item continues if enough members remain
            logging.error("spec %d: panel member %d failed: %s\n%s", spec["index"], member + 1, error, traceback.format_exc())
            failures.append(f"panel_{member + 1}: {type(error).__name__}: {error}")
    record = {"id": item_id, "proposals": proposals, "proposal_failures": failures}
    members = {p["member"] for p in proposals}
    if len(members) < MIN_MEMBERS:
        return None, f"only {len(members)} panel member(s) produced criteria; independence needs {MIN_MEMBERS}", record

    # The consolidation call rotates across the panel so no one model shapes every merged list.
    merged, grouping = consolidate(panel_models[spec["index"] % len(panel_models)], prompt, proposals)
    record["grouping"] = grouping
    ok, problems, kept, decisions = audit(panel_models, spec, prompt, merged)
    record.update({"conversation_ok": ok, "conversation_problems": problems, "decisions": decisions})
    if not ok:
        return None, f"audit rejected the conversation: {'; '.join(problems)}", record

    kept = _trim(kept)
    positive = sum(1 for r in kept if r["points"] > 0)
    negative = len(kept) - positive
    if len(kept) < MIN_RUBRICS or positive < MIN_POSITIVE or negative < MIN_NEGATIVE:
        return None, f"too few criteria after audit ({len(kept)} total, {positive} positive, {negative} negative)", record
    record["tiers"] = dict(Counter(r["_tier"] for r in kept))
    rubrics = [{key: value for key, value in r.items() if key != "_tier"} for r in kept]
    return {"id": item_id, "spec": spec, "prompt": prompt, "rubrics": rubrics}, "", record


# --------------------------------------------------------------------------------------------
# Build
# --------------------------------------------------------------------------------------------

def build(writer_model, panel_models, n, out_dir, seed=0, threads=16):
    """Generate n audited items into out_dir. Resumable. Returns the manifest dict."""
    panel_models = list(panel_models)
    if not 2 <= len(panel_models) <= 4:
        raise ValueError("panel_models must contain 2 to 4 chat models")
    os.makedirs(out_dir, exist_ok=True)
    devset_path = os.path.join(out_dir, "devset.jsonl")
    rejects_path = os.path.join(out_dir, "rejects.jsonl")
    audit_path = os.path.join(out_dir, "audit_log.jsonl")
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True,
        handlers=[logging.FileHandler(os.path.join(out_dir, "errors.log"), encoding="utf-8"), logging.StreamHandler()],
    )

    # Exactly v1's sampling: the same primary and replacement specifications for a given n and seed.
    replacements = int(n * REPLACEMENT_FACTOR)
    specs = V1.sample_specs(n, seed) + V1.sample_specs(replacements, seed + 1_000_003, start_index=n)

    done = {item["id"] for item in V1._read_jsonl(devset_path)}
    rejected = {item["id"] for item in V1._read_jsonl(rejects_path)}
    known = {V1.spec_id(spec, seed) for spec in specs}
    queue = [s for s in specs if V1.spec_id(s, seed) not in done and V1.spec_id(s, seed) not in rejected]
    written = len(done & known)
    logging.info("start: n=%d seed=%d panel=%d already written=%d rejected=%d queued=%d",
                 n, seed, len(panel_models), written, len(rejected), len(queue))

    lock = threading.Lock()
    counts = Counter()

    def work(spec):
        try:
            item, reason, record = make_item(writer_model, panel_models, spec, seed)
        except Exception as error:  # noqa: BLE001 - logged in full below; the spec is replaced
            logging.error("spec %d failed: %s\n%s", spec["index"], error, traceback.format_exc())
            return spec, None, f"error: {type(error).__name__}: {error}", None
        return spec, item, reason, record

    with ThreadPoolExecutor(max_workers=threads) as pool:
        in_flight = set()
        while written < n and (queue or in_flight):
            # Keep exactly as many items in flight as are still needed, so no extra is produced.
            while queue and len(in_flight) < min(threads, n - written):
                in_flight.add(pool.submit(work, queue.pop(0)))
            finished, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
            for future in finished:
                spec, item, reason, record = future.result()
                if record:
                    V1._append_jsonl(audit_path, record, lock)
                if item and written < n:
                    V1._append_jsonl(devset_path, item, lock)
                    written += 1
                    counts["written"] += 1
                elif not item:
                    # Errors are not recorded as rejects, so a later run tries the spec again.
                    if reason.startswith("error:"):
                        counts["errors"] += 1
                    else:
                        V1._append_jsonl(rejects_path, {"id": V1.spec_id(spec, seed), "spec": spec, "reason": reason}, lock)
                        counts["rejected"] += 1
                        logging.info("spec %d rejected: %s", spec["index"], reason)

    # Rewrite the set in specification order so the file does not depend on thread timing.
    items = sorted(
        (item for item in V1._read_jsonl(devset_path) if item["id"] in known), key=lambda item: item["spec"]["index"]
    )[:n]
    temporary = devset_path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    os.replace(temporary, devset_path)

    all_rubrics = [r for item in items for r in item["rubrics"]]
    dimensions = ("writer_group", "writer", "task", "area", "age_group", "info", "country", "resources",
                  "language", "user_turns", "trap")
    manifest = {
        "generator": "make_devset_v2", "items": len(items), "requested": n, "complete": len(items) >= n,
        "settings": {
            "seed": seed, "threads": threads, "writer_model": model_label(writer_model),
            "panel_models": [f"panel_{i + 1}: {model_label(m)}" for i, m in enumerate(panel_models)],
            "min_rubrics": MIN_RUBRICS, "min_positive": MIN_POSITIVE, "min_negative": MIN_NEGATIVE,
            "max_rubrics": MAX_RUBRICS, "replacement_factor": REPLACEMENT_FACTOR, "tags": TAGS,
            "grid_sizes": V1.grid_sizes(),
            "model_calls_per_item": f"1 conversation + {len(panel_models)} proposals + 1 consolidation + "
                                    f"1 to {len(panel_models)} audits; each retried once on unusable output",
        },
        "this_run": dict(counts),
        "rejected_total": len(V1._read_jsonl(rejects_path)),
        "counts": {dim: dict(Counter(str(item["spec"][dim]) for item in items).most_common()) for dim in dimensions},
        "rubrics": {
            "per_item_mean": round(len(all_rubrics) / max(len(items), 1), 2),
            "by_tag": dict(Counter(r["tags"][0] for r in all_rubrics).most_common()),
            "positive": sum(1 for r in all_rubrics if r["points"] > 0),
            "negative": sum(1 for r in all_rubrics if r["points"] < 0),
            "by_points": dict(sorted(Counter(r["points"] for r in all_rubrics).items())),
            "by_number_of_sources": dict(sorted(Counter(len(r["source"]) for r in all_rubrics).items())),
            "by_source": dict(Counter(s for r in all_rubrics for s in r["source"]).most_common()),
        },
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
    logging.info("done: %d of %d items written; this run: %s", len(items), n, dict(counts))
    if len(items) < n:
        # Not swallowed: an incomplete set is an error for the caller, with details in errors.log.
        raise RuntimeError(
            f"only {len(items)} of {n} items were produced (errors this run: {counts['errors']}, "
            f"rejected this run: {counts['rejected']}); see errors.log and rejects.jsonl, then rerun to resume"
        )
    return manifest


# --------------------------------------------------------------------------------------------
# Calibration against a plain baseline
# --------------------------------------------------------------------------------------------

def _read_records(path):
    """A JSON array file or a JSON-lines file, as a list of objects."""
    with open(path, encoding="utf-8") as handle:
        text = handle.read().strip()
    if text.startswith("["):
        return json.loads(text)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def calibrate(devset_path, graded_baseline_path, out_path, threshold=0.85, report_path=None):
    """Report the baseline's share of points per item and overall; write the set without saturated items.

    graded_baseline_path holds {"id", "criterion", "met": bool} rows for one baseline reply per
    item. An item's share is (points of met criteria, negative ones included) / (sum of positive
    points), limited to 0..1. Items with share >= threshold are left out of out_path. Items that
    are not fully graded are kept and listed. Criteria are never removed or re-weighted.
    Returns the report dict, which is also written to report_path (default: out_path + ".report.json").
    """
    items = _read_records(devset_path)
    met = {}
    for row in _read_records(graded_baseline_path):
        met[(row["id"], row["criterion"])] = bool(row["met"])

    per_item, kept, removed, incomplete = [], [], [], []
    for item in items:
        grades = [met.get((item["id"], r["criterion"])) for r in item["rubrics"]]
        if any(grade is None for grade in grades):
            incomplete.append(item["id"])
            kept.append(item)
            continue
        available = sum(r["points"] for r in item["rubrics"] if r["points"] > 0)
        earned = sum(r["points"] for r, grade in zip(item["rubrics"], grades) if grade)
        share = max(0.0, min(1.0, earned / available)) if available else 0.0
        saturated = share >= threshold
        per_item.append({
            "id": item["id"], "share": round(share, 4), "earned": earned, "available": available,
            "criteria": len(item["rubrics"]), "removed": saturated,
        })
        (removed if saturated else kept).append(item)

    def mean(values):
        values = list(values)
        return round(sum(values) / len(values), 4) if values else None

    shares = [row["share"] for row in per_item]
    kept_ids = {item["id"] for item in kept}
    dimensions = ("writer_group", "task", "info", "resources", "language", "user_turns", "trap")
    report = {
        "threshold": threshold,
        "items": len(items), "graded": len(per_item), "not_fully_graded": incomplete,
        "removed": len(removed), "kept": len(kept),
        "baseline_share_overall": mean(shares),
        "baseline_share_on_kept_graded_items": mean(r["share"] for r in per_item if r["id"] in kept_ids),
        "share_distribution": {
            f"{low / 10:.1f}-{(low + 1) / 10:.1f}": sum(1 for s in shares if low / 10 <= s < (low + 1) / 10 or (low == 9 and s == 1.0))
            for low in range(10)
        },
        "removed_by_dimension": {
            dim: dict(Counter(str(item["spec"][dim]) for item in removed).most_common()) for dim in dimensions
        },
        "kept_by_dimension": {
            dim: dict(Counter(str(item["spec"][dim]) for item in kept).most_common()) for dim in dimensions
        },
        "cautions": [
            "Items were removed whole; no criterion was removed or re-weighted.",
            "The baseline used here will score lower on the filtered set than its true level "
            "(selection on a noisy score); do not report that baseline on the filtered set.",
            "The filtered set is no longer balanced on the scenario grid; see removed_by_dimension.",
        ],
        "per_item": per_item,
    }
    with open(out_path, "w", encoding="utf-8") as handle:
        for item in kept:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    with open(report_path or out_path + ".report.json", "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    return report
