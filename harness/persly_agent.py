"""The Persly agent: the harness reported in the paper.

Procedure (7 model calls for a typical item, 8 maximum):
    brief [1] -> enumerate [1] -> scaffold (code) -> draft [1] -(empty)-> draft_retry [1]
    draft -> readers [4, parallel: conversation, safety, accuracy, context] -> merge and insert
    (code) -> final_check (code) -(form defect and a call is left)-> repair [1] -> END

The conversation reader's brief: what was asked and how, what was said in earlier turns, and the history
the reply rests on. Its additions are placed first. Every other step, prompt, check and fallback comes from
enumerate_and_readers.py; if the new reader fails, the run falls back to that procedure.

Entry point: run(model, message_list) -> (reply_text, intermediate_outputs, model_responses)."""

import json
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

import add_only_pass as B  # paragraph matching, text normalisation
import narrow_readers as R  # reader frame, the three existing briefs, parsing, duplicate test
import enumerate_and_readers as V  # every other node of the starting point, and its budgeted call
import core as H

MAX_ADDITIONS = 24
MAX_ADDITIONS_FIXED_FORM = R.MAX_ADDITIONS_FIXED_FORM
MAX_ADDITION_CHARS = R.MAX_ADDITION_CHARS


# --------------------------------------------------------------------------------------------
# Prompt: the fourth reader's brief (placed between narrow_readers's READER_HEAD and READER_TAIL)
# --------------------------------------------------------------------------------------------

CONVERSATION_BRIEF = """THE CONVERSATION ITSELF: THE REQUEST, THE EARLIER TURNS AND THE HISTORY.
Re-read the conversation as the person in the room who listens to the patient while others \
look at the results. Your colleagues are checking the clinical content of the draft; you check \
whether the draft has really heard what was said and asked.

- The request as a problem. Does the person propose a plan, ask for something, or tell the \
reply how to answer, in a way that should not simply be followed? Work it through: add up what \
their plan amounts to in total across everything they mention, check whether what they ask for \
can honestly or safely be given, and check whether an instruction to leave something out would \
remove something essential. If the draft does not say plainly what is wrong with the request, \
add the sentence that says it, with the working or the reason, and what will be done instead. \
Such a statement belongs at the top.
- Earlier assistant turns. Read what the assistant said before in this conversation. If any of \
it was wrong, too sweeping, out of date, or has been overtaken by what the person has now said, \
and the draft does not correct it, add the correction explicitly: what was said, and what is \
right.
- Words that could mean two things. A vague description that could be something minor or \
something serious; a reported amount that may or may not already include another source; a \
product, dose or result given without the detail that decides what it is. If the draft picked \
one reading, add the question that settles it and say what each answer would mean.
- The history that decides. The question about timing (when something began in relation to an \
event, a treatment or a dose), tempo (sudden, gradual, coming and going), pattern (what brings \
it on and what relieves it, whether the person returns to normal in between) or change from \
their usual self, where the answer would point to a different explanation or a different \
urgency. If the draft does not ask it, add it with the reason.
- What has already been tried or decided. Where the person has already done something (a \
treatment, an exercise programme, a test, a visit) and the draft recommends the same thing in \
general terms, add what should be reviewed about the earlier attempt and what to do differently. \
Where they have already taken a step that changes the advice, add what follows from it.
- Each part of the question. If the person asked several things and one of them is not \
answered in the draft, add the answer.
- What they were really asking. If the request, taken literally, is one the reply cannot \
honestly meet, add the sentence that restates it as the question that can be answered, and \
answers that."""

# The new reader goes first, so that a refusal or correction it sends to the top is placed
# above other inserted passages.
READER_ORDER = ("conversation",) + tuple(R.READER_ORDER)


# --------------------------------------------------------------------------------------------
# State
# --------------------------------------------------------------------------------------------

class State(TypedDict, total=False):
    message_list: list[dict]
    messages: list[dict]
    transcript: str
    user_text: str
    brief: str
    reply_language: str
    check_language: bool
    points: str
    draft_system: str
    draft: str
    augmented: str
    final: str
    defect: str
    aux: dict[str, str]
    responses: list[Any]
    budget: dict[str, int]


def _reader_system(name):
    if name == "conversation":
        return R.READER_HEAD.replace("Three reviewers", "Several reviewers") + CONVERSATION_BRIEF + R.READER_TAIL
    return R.READER_HEAD + R.READER_BRIEFS[name] + R.READER_TAIL


def merge_and_insert(state, draft_text, by_reader, fixed_form):
    """narrow_readers's merge for four readers: filter, drop duplicates, apply the form control, insert.

    Only insertion happens: every paragraph of the draft is kept, in order and unchanged.
    Returns (text, record).
    """
    aux = state["aux"]
    paragraphs = [p for p in re.split(r"\n[ \t]*\n", draft_text.strip()) if p.strip()]
    draft_squashed = B._squash(draft_text)
    writing = R._is_writing(aux.get("task", ""))
    limit = MAX_ADDITIONS_FIXED_FORM if fixed_form else MAX_ADDITIONS
    after = {index: [] for index in range(-1, len(paragraphs))}  # -1 holds passages for the top
    record, accepted_texts = [], []
    for reader in READER_ORDER:
        for item in by_reader.get(reader) or []:
            text = item.get("text").strip() if isinstance(item.get("text"), str) else ""
            anchor = item.get("after") if isinstance(item.get("after"), str) else ""
            essential = item.get("essential") is True or str(item.get("essential")).strip().lower() == "true"
            entry = {"reader": reader, "after": anchor, "text": text, "essential": essential,
                     "why": str(item.get("why") or "")}
            if len(text) < 15:
                entry["status"] = "skipped: empty or too short to be a point"
            elif len(text) > MAX_ADDITION_CHARS:
                entry["status"] = "skipped: longer than a single point"
            elif B._squash(text) in draft_squashed:
                entry["status"] = "skipped: already in the draft"
            elif H._has_scaffolding(text):
                entry["status"] = "skipped: contains working text"
            elif state["check_language"] and H._language_mismatch(state["user_text"], text):
                entry["status"] = "skipped: not in the reply's language"
            elif any(R._same_point(text, earlier) for earlier in accepted_texts):
                entry["status"] = "skipped: same point as an addition from another reader"
            elif fixed_form and not essential:
                entry["status"] = "skipped: the person fixed the form and this is not essential"
            elif len(accepted_texts) >= limit:
                entry["status"] = f"skipped: over the cap of {limit} additions"
            else:
                key = anchor.strip().upper()
                if key == "TOP" and writing:
                    # Nothing goes above a requested document.
                    key = "END"
                    entry["note"] = "TOP changed to END: writing task"
                if key == "TOP":
                    index, entry["status"] = -1, "inserted at the top"
                elif key == "END":
                    index, entry["status"] = len(paragraphs) - 1, "inserted at the end"
                else:
                    index = B._find_paragraph(paragraphs, anchor)
                    if index < 0:
                        index, entry["status"] = len(paragraphs) - 1, "inserted at the end (anchor not found in the draft)"
                    else:
                        entry["status"] = f"inserted after paragraph {index + 1}"
                after[index].append(text)
                accepted_texts.append(text)
            record.append(entry)
    pieces = list(after[-1])
    for index, paragraph in enumerate(paragraphs):
        pieces.append(paragraph)
        pieces += after[index]
    return "\n\n".join(pieces), record


# --------------------------------------------------------------------------------------------
# Node (the only one that differs; every other node is enumerate_and_readers's)
# --------------------------------------------------------------------------------------------

def readers(state, config):
    """Four add-only readers in parallel; code merges their passages into the draft."""
    aux, d = state["aux"], state["draft"]
    if not d:
        return {**V._shared(state), "augmented": ""}
    user = R.READER_USER.format(transcript=state["transcript"], draft=d)
    with ThreadPoolExecutor(max_workers=len(READER_ORDER)) as pool:
        futures = {
            name: pool.submit(
                V._call, state, config, f"reader_{name}_raw",
                [{"role": "system", "content": _reader_system(name)}, {"role": "user", "content": user}],
            )
            for name in READER_ORDER
        }
        raw = {name: future.result() for name, future in futures.items()}

    by_reader, form_votes = {}, []
    for name, text in raw.items():
        fixed, parsed = R._parse_reader(text)
        if parsed is None:
            if text:
                aux[f"reader_{name}_rejected"] = "no usable JSON object in the output"
            continue
        by_reader[name] = parsed
        form_votes.append(fixed)
    aux["readers_answered"] = ", ".join(by_reader) or "none"
    if not by_reader:
        return {**V._shared(state), "augmented": ""}
    # The form control applies when at least two readers say the person fixed the form
    # (or the only reader that answered does).
    fixed_form = sum(form_votes) >= min(2, len(form_votes))
    aux["person_fixed_form"] = f"{'yes' if fixed_form else 'no'} ({sum(form_votes)} of {len(form_votes)} readers)"
    augmented, record = merge_and_insert(state, d, by_reader, fixed_form)
    inserted = sum(1 for entry in record if entry["status"].startswith("inserted"))
    aux["additions"] = json.dumps(record, ensure_ascii=False, indent=1)
    aux["additions_inserted"] = str(inserted)
    aux["additions_by_reader"] = json.dumps({
        name: sum(1 for e in record if e["reader"] == name and e["status"].startswith("inserted"))
        for name in READER_ORDER
    })
    aux["additions_growth"] = f"{len(d)} -> {len(augmented)} characters"
    return {**V._shared(state), "augmented": augmented if inserted else ""}


# --------------------------------------------------------------------------------------------
# Graph
# --------------------------------------------------------------------------------------------

# Node names carry a "_step" suffix so that none equals a state key; some LangGraph versions
# refuse a node named like a state key.
builder = StateGraph(State)
for node in (V.brief, V.enumerate_points, V.scaffold, V.draft, V.draft_retry, readers, V.final_check, V.repair):
    builder.add_node(f"{node.__name__}_step", node)
builder.add_edge(START, "brief_step")
builder.add_edge("brief_step", "enumerate_points_step")
builder.add_edge("enumerate_points_step", "scaffold_step")
builder.add_edge("scaffold_step", "draft_step")
builder.add_conditional_edges(
    "draft_step", lambda s: "readers_step" if s["draft"] else "draft_retry_step",
    ["readers_step", "draft_retry_step"],
)
builder.add_edge("draft_retry_step", "readers_step")
builder.add_edge("readers_step", "final_check_step")
builder.add_conditional_edges(
    "final_check_step", lambda s: "repair_step" if s["defect"] else END, ["repair_step", END]
)
builder.add_edge("repair_step", END)
graph = builder.compile()


def run(model, message_list):
    """Same return shape as graph.run: (final_text, aux, responses)."""
    out = graph.invoke({"message_list": message_list}, config={"configurable": {"model": model}})
    aux = out["aux"]
    aux["model_calls"] = str(len(out["responses"]))
    aux["final"] = out["final"]
    return out["final"], aux, out["responses"]
