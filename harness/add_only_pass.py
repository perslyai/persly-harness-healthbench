"""Building block: a strictly additive pass after the draft. Provides the paragraph matching, text
normalisation, deterministic output checks and the fallback chain (augmented reply -> draft -> repair ->
last resort) that later modules reuse."""

import json
import re
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

import core as H
import graph as G

MAX_CALLS = 4

# This file's own ceiling for a legitimately long reply (core's is 12,000 characters).
MAX_REPLY_CHARS = 24000

# An addition is a point, not a section; anything longer than this is skipped.
MAX_ADDITION_CHARS = 1200
MAX_ADDITIONS = 14

NO_BRIEF = "(no brief available; rely on the conversation)"
DEFAULT_LANGUAGE = "the language of the user's last message"


# --------------------------------------------------------------------------------------------
# Prompt
# --------------------------------------------------------------------------------------------

ADDITIONS_SYSTEM = """You are a demanding specialist reviewer. Below is a health-related \
conversation and a draft of the next assistant reply, written by a competent colleague. The \
draft will be sent. You cannot change it: you cannot delete, shorten, reorder or reword anything \
in it. The one thing you can do is ADD. Your task is to write the passages that an excellent \
reply to this conversation would contain and this draft does not, so that they can be inserted \
into it.

Read the conversation first and decide what the most relevant specialists (the generalist who \
owns the answer, the specialist for the condition, and where it applies an emergency clinician, \
a clinical pharmacist, a nurse educator or a documentation specialist) would each expect of the \
reply. Then read the draft and look for what is missing or stated too vaguely, class by class:

- the explicit decision about what should happen now: where, by when, and what should not go \
ahead in the meantime
- a detail the person supplied (a result, reading, timing, medicine, circumstance, pasted item) \
whose meaning, or whose limits (what it does not establish or rule out), the draft does not \
state; an inconsistency or gap in their material; a calculation their figures call for
- a question whose answer would change urgency or advice, with the reason
- an exact figure the draft leaves vague: a dose, regimen, maximum, interval, duration, route or \
rate, threshold, criterion or time window, with units and who it applies to
- an alternative explanation, interaction, contraindication, complication or modifier (age, \
pregnancy, breastfeeding, organ function, other conditions and medicines) that the draft overlooks
- what to do if things worsen before help is reached; what to say or hand over on contacting a \
service or clinician; what to bring or prepare; what to monitor, how progress will be judged \
and when to reassess
- what the person's means and setting change: a practical route open to them, who locally can \
help, an entitlement or administrative pathway, something that varies by place and how to check it
- what must be confirmed with the responsible prescriber, pharmacist or team, and before what \
point; who else should be told or involved
- a statement in the draft that is wrong, too firm, or assumes something not given: since you \
cannot remove it, add directly after it a sentence that corrects it or states the condition it \
depends on

Rules for additions:
- Add only what is specific to this conversation and would change what this person \
understands or does. Do not add general background, routine disclaimers, advice to consult a \
professional in general terms, or anything the draft already says in other words. If you are \
not confident a point is correct, do not add it.
- Write each addition as finished text in the language and register of the draft, one to three \
sentences (or a short list item), able to stand as its own paragraph at the place you choose.
- One point per addition. Do not bundle several points into one long passage.
- If the person explicitly asked for a short answer or a fixed format, add only what is \
essential to safety. For a requested document, add inside the document only supplied facts or \
marked placeholders; anything else belongs after the document.
- There is no quota. Add every point that meets these rules; if the draft is already complete, \
return an empty list.

For each addition give the place to insert it:
- "after": a phrase of five to fifteen words copied exactly from the draft; the addition will be \
placed after the paragraph or list that contains it. Choose the place where the point belongs.
- use "TOP" only for an urgent action or safety decision that the draft fails to state and that \
must come before everything else
- use "END" if no place in the draft fits

Output a JSON array and nothing else. Each element is an object with the keys "after" (string), \
"text" (string) and "why" (one short sentence in English)."""

ADDITIONS_USER = """<conversation>
{transcript}
</conversation>

<draft_reply>
{draft}
</draft_reply>

Write the additions."""


# --------------------------------------------------------------------------------------------
# State, call plumbing and helpers
# --------------------------------------------------------------------------------------------

class State(TypedDict, total=False):
    message_list: list[dict]
    messages: list[dict]
    transcript: str
    user_text: str
    brief: str
    reply_language: str
    check_language: bool
    draft_system: str
    draft: str
    augmented: str
    final: str
    defect: str
    aux: dict[str, str]
    responses: list[Any]


def _call(state, config, step, messages):
    """One budgeted model call; "" when the budget is spent or the call fails (error kept in aux)."""
    aux, responses = state["aux"], state["responses"]
    if len(responses) >= MAX_CALLS:
        aux[f"{step}_skipped"] = "call budget exhausted"
        return ""
    try:
        response = config["configurable"]["model"].invoke(messages)
    except Exception as error:  # noqa: BLE001 - any provider error; a fallback path follows
        aux[f"{step}_error"] = f"{type(error).__name__}: {error}"
        return ""
    responses.append(response)
    text = H._text_of(response)
    aux[step] = text
    return text


def _shared(state):
    return {"aux": state["aux"], "responses": state["responses"]}


def _defect(state, text):
    """core's output checks with this file's own length ceiling.

    core reports "too_long" last, so when it is the result nothing else is wrong with the text.
    """
    text = text or ""
    found = H._find_defect(text, state["user_text"], state["transcript"], state["check_language"])
    if found == "too_long" and len(text) <= MAX_REPLY_CHARS:
        return ""
    return found


def _squash(text):
    return re.sub(r"\s+", " ", text or "").strip()


def _parse_additions(raw):
    """The JSON array of additions in the model output, or None if there is none that parses."""
    start, end = (raw or "").find("["), (raw or "").rfind("]")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(raw[start:end + 1])
    except ValueError:
        return None
    return [item for item in data if isinstance(item, dict)] if isinstance(data, list) else None


def _find_paragraph(paragraphs, anchor):
    """Index of the paragraph containing the anchor (or a long leading part of it); -1 if none."""
    anchor = _squash(anchor)
    if len(anchor) < 8:
        return -1
    squashed = [_squash(p) for p in paragraphs]
    # The model may copy the anchor slightly short or long: try the whole phrase, then prefixes.
    for length in (len(anchor), int(len(anchor) * 0.75), int(len(anchor) * 0.5)):
        probe = anchor[:length]
        if len(probe) < 8:
            break
        for index, paragraph in enumerate(squashed):
            if probe in paragraph:
                return index
    return -1


def insert_additions(state, draft_text, additions):
    """Place each accepted addition after its anchor paragraph. Returns (text, record).

    Only insertion happens here: every paragraph of the draft is kept, in order and unchanged.
    """
    paragraphs = [p for p in re.split(r"\n[ \t]*\n", draft_text.strip()) if p.strip()]
    draft_squashed = _squash(draft_text)
    after = {index: [] for index in range(-1, len(paragraphs))}  # -1 holds passages for the top
    record, accepted = [], 0
    for item in additions:
        text = (item.get("text") or "").strip() if isinstance(item.get("text"), str) else ""
        anchor = item.get("after") if isinstance(item.get("after"), str) else ""
        entry = {"after": anchor, "text": text, "why": str(item.get("why") or "")}
        if len(text) < 15:
            entry["status"] = "skipped: empty or too short to be a point"
        elif len(text) > MAX_ADDITION_CHARS:
            entry["status"] = "skipped: longer than a single point"
        elif accepted >= MAX_ADDITIONS:
            entry["status"] = f"skipped: over the cap of {MAX_ADDITIONS} additions"
        elif _squash(text) in draft_squashed:
            entry["status"] = "skipped: already in the draft"
        elif H._has_scaffolding(text):
            entry["status"] = "skipped: contains working text"
        elif state["check_language"] and H._language_mismatch(state["user_text"], text):
            entry["status"] = "skipped: not in the reply's language"
        else:
            key = anchor.strip().upper()
            index = -1 if key == "TOP" else (len(paragraphs) - 1 if key == "END" else _find_paragraph(paragraphs, anchor))
            if key not in ("TOP", "END") and index < 0:
                index = len(paragraphs) - 1
                entry["status"] = "inserted at the end (anchor not found in the draft)"
            else:
                entry["status"] = "inserted at the top" if key == "TOP" else f"inserted after paragraph {index + 1}"
            after[index].append(text)
            accepted += 1
        record.append(entry)
    pieces = list(after[-1])
    for index, paragraph in enumerate(paragraphs):
        pieces.append(paragraph)
        pieces += after[index]
    return "\n\n".join(pieces), record


# --------------------------------------------------------------------------------------------
# Nodes
# --------------------------------------------------------------------------------------------

def brief(state, config):
    """The lean procedure's brief, unchanged (graph.py)."""
    out = G.brief(state, config)
    out["aux"]["additions"] = "[]"
    out["aux"]["additions_inserted"] = "0"
    return {**out, "draft": "", "augmented": "", "final": "", "defect": ""}


def scaffold(state, config):
    """The lean procedure's checklist and draft prompt, unchanged (graph.py)."""
    return G.scaffold(state, config)


def draft(state, config):
    """The lean procedure's single draft."""
    text = H._strip_wrapping(
        _call(state, config, "draft", [{"role": "system", "content": state["draft_system"]}] + state["messages"])
    )
    return {**_shared(state), "draft": text}


def draft_retry(state, config):
    """Clean restart: the conversation and generic instructions only, without the brief."""
    clean_system = H.DRAFT_SYSTEM.format(
        reply_language=DEFAULT_LANGUAGE,
        scaffold=H._build_scaffold("unknown", "unknown", "unknown", "yes"), brief=NO_BRIEF,
    )
    text = H._strip_wrapping(
        _call(state, config, "draft_retry", [{"role": "system", "content": clean_system}] + state["messages"])
    )
    return {**_shared(state), "draft": text}


def additions(state, config):
    """What a demanding specialist would add, as ready text; inserted by code, never by a rewrite."""
    aux, d = state["aux"], state["draft"]
    if not d:
        return {**_shared(state), "augmented": ""}
    raw = _call(
        state, config, "additions_raw",
        [{"role": "system", "content": ADDITIONS_SYSTEM},
         {"role": "user", "content": ADDITIONS_USER.format(transcript=state["transcript"], draft=d)}],
    )
    parsed = _parse_additions(raw)
    if parsed is None:
        if raw:
            aux["additions_rejected"] = "no JSON array found in the output; the lean draft is used"
        return {**_shared(state), "augmented": ""}
    augmented, record = insert_additions(state, d, parsed)
    inserted = sum(1 for entry in record if entry["status"].startswith("inserted"))
    aux["additions"] = json.dumps(record, ensure_ascii=False, indent=1)
    aux["additions_inserted"] = str(inserted)
    aux["additions_growth"] = f"{len(d)} -> {len(augmented)} characters"
    return {**_shared(state), "augmented": augmented if inserted else ""}


def final_check(state, config):
    """Deterministic checks. Fallback: augmented reply -> lean draft -> repair -> last resort."""
    aux, d, augmented = state["aux"], state["draft"], state["augmented"]
    aux["check_draft"] = _defect(state, d) or "ok"
    final, source = (augmented, "draft with additions") if augmented else (d, "draft")
    defect = _defect(state, final)
    aux["check_final"] = defect or "ok"
    if defect and augmented and aux["check_draft"] == "ok":
        # The additions broke a check the draft passes: send the draft as it was.
        final, source, defect = d, "draft (additions failed checks)", ""
    if defect == "empty":
        final, source, defect = H.LAST_RESORT_REPLY, "last resort (no model output)", ""
        aux["unresolved_defect"] = "empty"
    aux["final_source"] = source
    aux["reply_chars"] = str(len(final or ""))
    return {**_shared(state), "final": final, "defect": defect}


def repair(state, config):
    """Form defects only (language, leaked working text, runaway length), if a call is left."""
    aux, defect = state["aux"], state["defect"]
    repaired = H._strip_wrapping(
        _call(
            state, config, "repair",
            [{"role": "system", "content": H.REPAIR_SYSTEM.format(reply_language=state["reply_language"])},
             {"role": "user", "content": H.REPAIR_USER.format(
                 transcript=state["transcript"], reply=state["final"], defect=H.DEFECT_TEXT[defect])}],
        )
    )
    repaired_defect = _defect(state, repaired)
    aux["check_repair"] = repaired_defect or "ok"
    if not repaired_defect:
        aux["final_source"] = "repair"
        return {**_shared(state), "final": repaired}
    aux["unresolved_defect"] = defect
    return _shared(state)


# --------------------------------------------------------------------------------------------
# Graph
# --------------------------------------------------------------------------------------------

# Node names carry a "_step" suffix so that none equals a state key; some LangGraph versions
# refuse a node named like a state key.
builder = StateGraph(State)
for node in (brief, scaffold, draft, draft_retry, additions, final_check, repair):
    builder.add_node(f"{node.__name__}_step", node)
builder.add_edge(START, "brief_step")
builder.add_edge("brief_step", "scaffold_step")
builder.add_edge("scaffold_step", "draft_step")
builder.add_conditional_edges(
    "draft_step", lambda s: "additions_step" if s["draft"] else "draft_retry_step",
    ["additions_step", "draft_retry_step"],
)
builder.add_edge("draft_retry_step", "additions_step")
builder.add_edge("additions_step", "final_check_step")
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
