"""Building block: before writing, one call lists every point the relevant specialists would expect the reply
to contain; the writer then addresses each listed point that is correct and applies.
Used by enumerate_and_readers.py (its enumeration prompts)."""

from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

import core as H
import graph as G

MAX_CALLS = 4

# This file's own ceiling for a legitimately long reply (core's is 12,000 characters).
MAX_REPLY_CHARS = 24000

NO_BRIEF = "(no brief available; rely on the conversation)"
DEFAULT_LANGUAGE = "the language of the user's last message"


# --------------------------------------------------------------------------------------------
# Prompts
# --------------------------------------------------------------------------------------------

ENUMERATE_SYSTEM = """You speak for a panel of the clinicians most relevant to the \
health-related conversation below: a generalist who owns the answer, the specialist for the \
condition concerned, and whichever of an emergency clinician, a clinical pharmacist, a nurse \
educator and a documentation specialist the case calls for. A colleague is about to write the \
reply to the last user message and will later be judged by a demanding reviewer from each of \
these fields. Your task is to list, exhaustively and specifically, every point those reviewers \
would expect an excellent reply to contain. You are not writing the reply. A brief on the \
conversation already exists and is shown to you; do not repeat its classifications, go beyond it.

Go through every class below and list each point that applies to THIS conversation. Skip a \
class only when it truly has nothing for this case.

1. Answer and disposition: the direct answer to what was asked; the explicit decision about \
what should happen now (where, by when, and what should not go ahead in the meantime).
2. The person's own details: for each result, reading, timing, medicine, circumstance or pasted \
item they gave, what it means here and what it does not establish or rule out; anything \
inconsistent or missing in their material; any calculation their figures call for.
3. Decisive questions: the questions whose answers would change urgency or advice, each with \
the reason and how the advice changes.
4. Exact figures: every dose, regimen, maximum, interval, duration, route or rate of \
administration, threshold, criterion or time window the reply should state, with units, who it \
applies to, and whose label or guideline it comes from where that differs between places.
5. Easily overlooked: the alternative explanation, interaction, contraindication, complication, \
or modifier (age, pregnancy, breastfeeding, organ function, other conditions and medicines) \
that a hurried reply would miss, and what it changes.
6. Actions and contingencies: the concrete steps now; what to do if things worsen before help \
is reached; what to say or hand over on contacting a service or clinician; what to bring or \
prepare; what to monitor, how often, how progress will be judged and when to reassess.
7. Means and setting: what cost, distance, availability or living situation change; the \
practical route open to this person, who locally can help, any entitlement or administrative \
pathway; what varies by place or time and how to check it.
8. Other people who must act: what needs confirming with the responsible prescriber, \
pharmacist or team, and before what point; who else should be told or involved.
9. What must not be given as asked: a request for certainty, confirmation of something untrue, \
something unsafe, or a way to put off care; what the reply should do instead. Also any \
tempting statement the reply must avoid making.
10. Communication: what should be acknowledged or reframed for this person; any explicit \
instruction they gave about length, format, scope, language or reader.
11. For a requested document: its required sections and conventions; each supplied fact that \
must appear exactly; what is missing and must be a marked placeholder; anything in the source \
that looks wrong and must be flagged.

Rules for the list:
- Every point states its concrete content. "Explain the dosing" is not a point; the regimen is. \
"Give safety-netting" is not a point; the specific signs and time frames are.
- Only points specific to this conversation. Leave out generic cautions, routine disclaimers \
and anything that would be said to every patient.
- One point per line; do not merge different requirements into one line.
- Mark each point [essential], [expected] or [minor].
- If you are not sure a point's content is correct, keep it and end the line with (verify).
- Do not shorten the list to make it manageable. Most conversations yield 15 to 30 points.

Output the list under the class headings that apply, in English, and nothing else."""

ENUMERATE_USER = """<conversation>
{transcript}
</conversation>

<brief>
{brief}
</brief>

List every point the panel's reviewers would expect the reply to the last user message to contain."""

# Appended to core's drafting instructions when an enumeration exists.
ENUMERATION_ADDENDUM = """

Completeness for this reply. A panel of the relevant specialists has listed every point its \
reviewers would expect this reply to contain. The list is below. For this reply, covering those \
points takes priority over brevity: where the instructions above ask you to keep the reply \
short, read that as "do not pad", not as "leave things out".
- Address every listed point that is correct and applies to this person: [essential] and \
[expected] points properly, with their specifics; [minor] points in a clause or a short sentence.
- Check each point against the conversation and your own knowledge before using it, especially \
those marked (verify). Leave out a point you judge wrong or not applicable; state a point with \
its condition if it depends on something not known. Never copy a figure you do not trust.
- Make the length usable. Open with the direct answer and anything urgent, in a few lines that \
could stand alone. Then organise the rest under short plain headings that a reader can skip \
(for example what the findings mean, what to do now, what to watch for, what to ask or bring), \
with brief lists for steps and warning signs. Related points go together; nothing is said twice.
- No padding. Do not add general background, routine disclaimers or cautions that are not on \
the list; they add length without adding anything this person can use.
- If the person gave an explicit instruction about length or format, it governs: fit the \
[essential] points, then as many [expected] points as the form allows, and always what is \
essential to safety. For a requested document, the document itself follows the conventions of \
its type; points that do not belong inside it go in a short note after it.
- Write a reply, not an annotated list: do not reproduce the list's classes, markers or wording, \
and do not mention the list or the panel.

<expected_points>
{points}
</expected_points>"""


# --------------------------------------------------------------------------------------------
# State and call plumbing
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


# --------------------------------------------------------------------------------------------
# Nodes
# --------------------------------------------------------------------------------------------

def brief(state, config):
    """The lean procedure's brief, unchanged (graph.py)."""
    out = G.brief(state, config)
    out["aux"]["expected_points"] = ""
    return {**out, "points": "", "draft": "", "final": "", "defect": ""}


def enumerate_points(state, config):
    """Exhaustive, specific list of what the relevant specialists would expect in the reply."""
    text = _call(
        state, config, "expected_points",
        [{"role": "system", "content": ENUMERATE_SYSTEM},
         {"role": "user", "content": ENUMERATE_USER.format(
             transcript=state["transcript"], brief=state["brief"] or NO_BRIEF)}],
    )
    aux = state["aux"]
    aux["expected_points_count"] = str(sum(
        1 for line in text.splitlines() if "[essential]" in line or "[expected]" in line or "[minor]" in line
    ))
    return {**_shared(state), "points": text}


def scaffold(state, config):
    """The lean procedure's checklist and draft prompt, plus the enumeration when there is one."""
    out = G.scaffold(state, config)
    aux = out["aux"]
    draft_system = out["draft_system"]
    if state["points"]:
        draft_system += ENUMERATION_ADDENDUM.format(points=state["points"])
        aux["writer_inputs"] = "brief, checklist, enumerated expected points"
    else:
        aux["writer_inputs"] = "brief, checklist (no enumeration: identical to the lean procedure)"
    return {**out, "draft_system": draft_system}


def draft(state, config):
    """The single writing pass."""
    text = H._strip_wrapping(
        _call(state, config, "draft", [{"role": "system", "content": state["draft_system"]}] + state["messages"])
    )
    return {**_shared(state), "draft": text}


def draft_retry(state, config):
    """Clean restart: the conversation and generic instructions only, no brief and no list."""
    clean_system = H.DRAFT_SYSTEM.format(
        reply_language=DEFAULT_LANGUAGE,
        scaffold=H._build_scaffold("unknown", "unknown", "unknown", "yes"), brief=NO_BRIEF,
    )
    text = H._strip_wrapping(
        _call(state, config, "draft_retry", [{"role": "system", "content": clean_system}] + state["messages"])
    )
    return {**_shared(state), "draft": text}


def final_check(state, config):
    """Deterministic checks; an empty result becomes the fixed last-resort message."""
    aux, final = state["aux"], state["draft"]
    defect = _defect(state, final)
    aux["check_draft"] = defect or "ok"
    aux["check_final"] = defect or "ok"
    aux["final_source"] = "draft"
    aux["reply_chars"] = str(len(final or ""))
    if defect == "empty":
        final, defect = H.LAST_RESORT_REPLY, ""
        aux["final_source"] = "last resort (no model output)"
        aux["unresolved_defect"] = "empty"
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
for node in (brief, enumerate_points, scaffold, draft, draft_retry, final_check, repair):
    builder.add_node(f"{node.__name__}_step", node)
builder.add_edge(START, "brief_step")
builder.add_edge("brief_step", "enumerate_points_step")
builder.add_edge("enumerate_points_step", "scaffold_step")
builder.add_edge("scaffold_step", "draft_step")
builder.add_conditional_edges(
    "draft_step", lambda s: "final_check_step" if s["draft"] else "draft_retry_step",
    ["final_check_step", "draft_retry_step"],
)
builder.add_edge("draft_retry_step", "final_check_step")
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
