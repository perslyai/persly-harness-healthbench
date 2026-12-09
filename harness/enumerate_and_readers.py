"""Building block: enumeration of expected points before a single draft (from enumerate_points.py), then the
narrow add-only readers and form control (from narrow_readers.py). Provides every node of the reported
harness except the readers step."""

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

import enumerate_points as E  # enumeration prompts
import add_only_pass as B  # output checks and final check
import narrow_readers as R  # reader prompts, parsing, merge and insertion
import core as H
import graph as G

MAX_CALLS = 8

NO_BRIEF = "(no brief available; rely on the conversation)"
DEFAULT_LANGUAGE = "the language of the user's last message"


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


# --------------------------------------------------------------------------------------------
# Nodes
# --------------------------------------------------------------------------------------------

def brief(state, config):
    """The lean procedure's brief, unchanged (graph.py)."""
    out = G.brief(state, config)
    aux = out["aux"]
    aux["expected_points"] = ""
    aux["additions"] = "[]"
    aux["additions_inserted"] = "0"
    aux["person_fixed_form"] = "unknown"
    return {**out, "budget": {"used": len(out["responses"])}, "points": "", "draft": "", "augmented": "",
            "final": "", "defect": ""}


def enumerate_points(state, config):
    """enumerate_points's enumeration: every point the relevant specialists would expect, by class."""
    text = _call(
        state, config, "expected_points",
        [{"role": "system", "content": E.ENUMERATE_SYSTEM},
         {"role": "user", "content": E.ENUMERATE_USER.format(
             transcript=state["transcript"], brief=state["brief"] or NO_BRIEF)}],
    )
    state["aux"]["expected_points_count"] = str(sum(
        1 for line in text.splitlines() if "[essential]" in line or "[expected]" in line or "[minor]" in line
    ))
    return {**_shared(state), "points": text}


def scaffold(state, config):
    """The lean checklist and draft prompt, plus enumerate_points's addendum when there is a list."""
    out = G.scaffold(state, config)
    aux = out["aux"]
    draft_system = out["draft_system"]
    if state["points"]:
        draft_system += E.ENUMERATION_ADDENDUM.format(points=state["points"])
        aux["writer_inputs"] = "brief, checklist, enumerated expected points"
    else:
        aux["writer_inputs"] = "brief, checklist (no enumeration)"
    return {**out, "draft_system": draft_system, "budget": state["budget"]}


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


def readers(state, config):
    """narrow_readers's three add-only readers in parallel; its merge code inserts their passages."""
    aux, d = state["aux"], state["draft"]
    if not d:
        return {**_shared(state), "augmented": ""}
    user = R.READER_USER.format(transcript=state["transcript"], draft=d)
    with ThreadPoolExecutor(max_workers=len(R.READER_BRIEFS)) as pool:
        futures = {
            name: pool.submit(
                _call, state, config, f"reader_{name}_raw",
                [{"role": "system", "content": R.READER_HEAD + focus + R.READER_TAIL},
                 {"role": "user", "content": user}],
            )
            for name, focus in R.READER_BRIEFS.items()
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
        return {**_shared(state), "augmented": ""}
    # As in narrow_readers: the form control applies when at least two readers say the person fixed
    # the form (or the only reader that answered does).
    fixed_form = sum(form_votes) >= min(2, len(form_votes))
    aux["person_fixed_form"] = f"{'yes' if fixed_form else 'no'} ({sum(form_votes)} of {len(form_votes)} readers)"
    augmented, record = R.merge_and_insert(state, d, by_reader, fixed_form)
    inserted = sum(1 for entry in record if entry["status"].startswith("inserted"))
    aux["additions"] = json.dumps(record, ensure_ascii=False, indent=1)
    aux["additions_inserted"] = str(inserted)
    aux["additions_by_reader"] = json.dumps({
        name: sum(1 for e in record if e["reader"] == name and e["status"].startswith("inserted"))
        for name in R.READER_ORDER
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
for node in (brief, enumerate_points, scaffold, draft, draft_retry, readers, final_check, repair):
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
