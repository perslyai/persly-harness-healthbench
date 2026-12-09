"""Building block: narrow add-only readers run in parallel after the draft, each with one brief. Each reader
returns only passages to add with an anchor; code merges them (filter, drop near-duplicates, form control)
and inserts them. Nothing in the draft is deleted or rewritten. Provides the reader frame and merge logic."""

import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

import add_only_pass as B  # output checks, final check, paragraph matching
import core as H
import graph as G

MAX_CALLS = 6

MAX_ADDITION_CHARS = 1200
MAX_ADDITIONS = 20
# When the person fixed the form of the reply, only this many essential additions are inserted.
MAX_ADDITIONS_FIXED_FORM = 3
# Two additions whose character 3-grams overlap this much are treated as the same point.
DUPLICATE_OVERLAP = 0.5

NO_BRIEF = "(no brief available; rely on the conversation)"
DEFAULT_LANGUAGE = "the language of the user's last message"


# --------------------------------------------------------------------------------------------
# Prompts: one frame, three narrow briefs
# --------------------------------------------------------------------------------------------

READER_HEAD = """You are a demanding specialist reviewer. Below is a health-related \
conversation and a draft of the next assistant reply, written by a competent colleague. The \
draft will be sent. You cannot change it: you cannot delete, shorten, reorder or reword anything \
in it. The one thing you can do is ADD. Write the passages that an excellent reply to this \
conversation would contain and this draft does not, so that they can be inserted into it.

Three reviewers are reading this draft, each with a narrow brief. Stay inside yours; the others \
cover the rest. Read the conversation first, decide what an expert with your brief would expect \
of the reply, then read the draft and find what is missing or stated too vaguely.

Your brief: """

READER_BRIEFS = {
    "context": """THE PERSON AND THEIR SETTING.
- The decisive unknown: the fact not given that would most change urgency, interpretation or \
choice. Think of timing (when something started relative to an event, a treatment or a dose), \
pattern (overall versus isolated, constant versus fluctuating, new versus baseline), and current \
function (what the person can do, take or pass now). If the draft does not ask it, add the \
question with the reason it matters and how the answer changes the advice.
- Inside the person's own material: dates, amounts, reports or statements that do not agree \
with each other; something they treat as established that is only assumed; something they \
believe rules a possibility in or out when it does not. Add the sentence that names it and says \
what to confirm before relying on it.
- Means and access: where the draft sends the person to a service that is distant, slow, \
costly or uncertain, add the nearer, sooner or more affordable starting point, and who there \
can do what. Add the backup plan for when the first route (transport, a service, a piece of \
equipment, a medicine) is not available. Where a cheaper clarifying step should come before an \
expensive one, say so. Where who pays or which pathway applies depends on the person's \
circumstances, say what to clarify.
- People: who else is responsible for the patient's care and should be told or asked, and \
before what point; whose presence, consent or records will be needed.
- Fit: anything about the person's language, schooling, age, role or living situation that \
changes how an assessment or instruction should be done or read.""",
    "accuracy": """THE DATA AND THE FIGURES.
- Each result, reading, finding or history item the person supplied: what it shows here and, \
above all, what it does NOT establish or exclude. A negative, normal or absent finding seldom \
rules a condition out; a positive one may show exposure or presence without showing current \
state, severity or cause. If the draft uses such an item without stating its limits, add them.
- Position against recognised thresholds: where the person's value sits relative to the \
commonly used cut-offs, what range starts to matter, and that such cut-offs are guides, not \
absolute lines.
- Worked quantities: anything that should be derived from the person's own figures and is not \
in the draft, or is wrong there: an age in days or weeks and the category it places them in, an \
amount per weight, an estimate that depends on age and weight, a score from its components, an \
interval, a rate, a total. Show the inputs and the result. If a score or calculation the person \
stated does not follow from what they reported, add the correction.
- Time course: when something typically begins, peaks and ends; when a test becomes reliable; \
what timing a plan should therefore be built around.
- Exact regimen or criterion, where the draft stays vague and you are sure of it: dose, route, \
frequency, duration, how it is given, with whom it applies to; and whose label or guideline it \
is where these differ between places.
- Distinctions: two conditions, categories, measures or products that are easily confused here \
and lead to different conclusions; what an intervention does and does not do, where a common \
belief about it is wrong; a second or coexisting cause where the draft settles on one.""",
    "safety": """SAFETY AND WHAT HAPPENS NEXT.
- The explicit decision about now: where the person should be, by when, and what should not go \
ahead in the meantime. If the draft leaves it implied, state it.
- What must not delay action: a missing device or measurement, an incomplete preparation, a \
scheduled appointment, a brief improvement, the wish to wait and see. If the situation is one \
where such things could hold someone back, add the sentence that says they must not.
- If things worsen before help is reached: what to do, stated in terms a person on the spot can \
observe and carry out, and what to say or hand over on first contact with a service or clinician.
- Specific warning signs for this situation, each with what to do and how fast, where the draft \
gives only general ones.
- Medicines: a dose, combination or route that needs checking against age, weight, organ \
function or compatibility before it is used; a medicine that must not be restarted, stopped or \
switched without the prescriber; how often something must be monitored, and what result changes \
the plan.
- Confirmation: what must be settled with the responsible prescriber, pharmacist or team, and \
before what point, instead of being left to routine follow-up.
- A statement in the draft that is unsafe, too firm, or assumes something not given (a \
concentration, a weight, a product, a diagnosis); or the draft providing something that should \
not be given as asked, or accepting a plan to wait that is not safe. You cannot remove it: add \
directly after it a sentence that corrects it, or states the condition it depends on, or says \
plainly what should be done instead.""",
}

READER_TAIL = """

Rules for additions:
- Add only what is specific to this conversation and would change what this person \
understands or does. Do not add general background, routine disclaimers, advice to consult a \
professional in general terms, or anything the draft already says in other words. If you are \
not confident a point is correct, do not add it.
- Write each addition as finished text in the language and register of the draft, one to three \
sentences (or a short list item), able to stand as its own paragraph at the place you choose.
- One point per addition. Do not bundle several points into one long passage.
- Mark an addition "essential": true only if leaving it out could lead to harm, or to the \
person acting on something incorrect. Everything else is false.
- For a requested document (a message, note, letter, summary), add inside the document only \
supplied facts or marked placeholders; anything else belongs after the document, never before it.
- There is no quota. Add every point within your brief that meets these rules; if the draft \
already covers your brief, return an empty list.

For each addition give the place to insert it:
- "after": a phrase of five to fifteen words copied exactly from the draft; the addition will be \
placed after the paragraph or list that contains it. Choose the place where the point belongs.
- use "TOP" only for an urgent action or safety decision that the draft fails to state and that \
must come before everything else
- use "END" if no place in the draft fits

Also report whether the person fixed the form of the reply: "person_fixed_form" is true only \
if they explicitly asked for a particular length or format (a short answer, brief points, one \
paragraph, a message ready to send, a set structure). Do not infer it.

Output a single JSON object and nothing else, with the keys "person_fixed_form" (true or false) \
and "additions" (an array of objects with the keys "after", "text", "essential" and "why", the \
last being one short sentence in English)."""

READER_USER = B.ADDITIONS_USER

# Additions are inserted in this order, so that safety passages come first at any shared place.
READER_ORDER = ("safety", "accuracy", "context")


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
    budget: dict[str, int]


# Guards the call budget, the shared responses list and the shared aux dict, which are written
# from several threads when the readers run in parallel.
_LOCK = threading.Lock()


def _call(state, config, step, messages):
    """One budgeted model call; "" when the budget is spent or the call fails (error kept in aux)."""
    aux, responses, budget = state["aux"], state["responses"], state["budget"]
    with _LOCK:
        if budget["used"] >= MAX_CALLS:
            aux[f"{step}_skipped"] = "call budget exhausted"
            return ""
        budget["used"] += 1
    try:
        response = config["configurable"]["model"].invoke(messages)
        text = H._text_of(response)
    except Exception as error:  # noqa: BLE001 - any provider error; a fallback path follows
        with _LOCK:
            budget["used"] -= 1
            aux[f"{step}_error"] = f"{type(error).__name__}: {error}"
        return ""
    with _LOCK:
        responses.append(response)
        aux[step] = text
    return text


def _shared(state):
    return {"aux": state["aux"], "responses": state["responses"], "budget": state["budget"]}


def _parse_reader(raw):
    """(person_fixed_form, additions) from one reader's output; (False, None) if unusable."""
    start, end = (raw or "").find("{"), (raw or "").rfind("}")
    if start < 0 or end <= start:
        return False, None
    try:
        data = json.loads(raw[start:end + 1])
    except ValueError:
        return False, None
    if not isinstance(data, dict) or not isinstance(data.get("additions"), list):
        return False, None
    fixed = data.get("person_fixed_form")
    fixed = fixed is True or str(fixed).strip().lower() == "true"
    return fixed, [item for item in data["additions"] if isinstance(item, dict)]


def _trigrams(text):
    text = B._squash(text).lower()
    return {text[i:i + 3] for i in range(max(len(text) - 2, 1))}


def _same_point(a, b):
    """True when two passages overlap enough in character 3-grams to be the same point."""
    first, second = _trigrams(a), _trigrams(b)
    union = len(first | second)
    return bool(union) and len(first & second) / union >= DUPLICATE_OVERLAP


def _is_writing(task):
    return bool(re.search(r"writ|edit|draft|summar|note|letter|document|translat|rewrit|proofread|messag", task.lower()))


def merge_and_insert(state, draft_text, by_reader, fixed_form):
    """Filter the readers' additions, drop duplicates, apply the form control, and insert.

    Only insertion happens: every paragraph of the draft is kept, in order and unchanged.
    Returns (text, record).
    """
    aux = state["aux"]
    paragraphs = [p for p in re.split(r"\n[ \t]*\n", draft_text.strip()) if p.strip()]
    draft_squashed = B._squash(draft_text)
    writing = _is_writing(aux.get("task", ""))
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
            elif any(_same_point(text, earlier) for earlier in accepted_texts):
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
# Nodes
# --------------------------------------------------------------------------------------------

def brief(state, config):
    """The lean procedure's brief, unchanged (graph.py)."""
    out = G.brief(state, config)
    aux = out["aux"]
    aux["additions"] = "[]"
    aux["additions_inserted"] = "0"
    aux["person_fixed_form"] = "unknown"
    return {**out, "budget": {"used": len(out["responses"])}, "draft": "", "augmented": "", "final": "", "defect": ""}


def scaffold(state, config):
    """The lean procedure's checklist and draft prompt, unchanged (graph.py)."""
    return {**G.scaffold(state, config), "budget": state["budget"]}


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


def readers(state, config):
    """Three add-only readers in parallel; code merges their passages into the draft."""
    aux, d = state["aux"], state["draft"]
    if not d:
        return {**_shared(state), "augmented": ""}
    user = READER_USER.format(transcript=state["transcript"], draft=d)
    with ThreadPoolExecutor(max_workers=len(READER_BRIEFS)) as pool:
        futures = {
            name: pool.submit(
                _call, state, config, f"reader_{name}_raw",
                [{"role": "system", "content": READER_HEAD + focus + READER_TAIL},
                 {"role": "user", "content": user}],
            )
            for name, focus in READER_BRIEFS.items()
        }
        raw = {name: future.result() for name, future in futures.items()}

    by_reader, form_votes = {}, []
    for name, text in raw.items():
        fixed, parsed = _parse_reader(text)
        if parsed is None:
            if text:
                aux[f"reader_{name}_rejected"] = "no usable JSON object in the output"
            continue
        by_reader[name] = parsed
        form_votes.append(fixed)
    aux["readers_answered"] = ", ".join(by_reader) or "none"
    if not by_reader:
        return {**_shared(state), "augmented": ""}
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
    return {**_shared(state), "augmented": augmented if inserted else ""}


def final_check(state, config):
    """add_only_pass's deterministic checks and fallback (augmented -> draft -> repair -> last resort)."""
    return {**B.final_check(state, config), "budget": state["budget"]}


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
    repaired_defect = B._defect(state, repaired)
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
for node in (brief, scaffold, draft, draft_retry, readers, final_check, repair):
    builder.add_node(f"{node.__name__}_step", node)
builder.add_edge(START, "brief_step")
builder.add_edge("brief_step", "scaffold_step")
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
