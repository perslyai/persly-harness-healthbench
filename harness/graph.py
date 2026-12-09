"""The base procedure of core.py expressed as a LangGraph graph. Prompts, scaffold assembly and checks come
from core.py unchanged; this file only maps core.run()'s order and branches to nodes and conditional edges.

    brief -> scaffold -> draft -(empty draft)-> draft_retry -> review -(revision requested)-> revise
    -> final_check -(pass / back to draft / fixed reply)-> END, or (form defect) -> repair -> END

The model comes in through config["configurable"]["model"] (a LangChain chat model, synchronous calls)."""

from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

import core as H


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
    review: str
    final: str
    defect: str
    aux: dict[str, str]
    responses: list[Any]


def _call(state, config, step, messages, optional=True):
    """Same behaviour as core.run's call / optional_call: call budget, response accumulation, aux record."""
    aux, responses = state["aux"], state["responses"]
    if len(responses) >= H.MAX_CALLS:
        aux[f"{step}_skipped"] = "call budget exhausted"
        return ""
    try:
        response = config["configurable"]["model"].invoke(messages)
    except Exception as error:  # noqa: BLE001 - same handling as core.optional_call
        if not optional:
            raise
        aux[f"{step}_error"] = f"{type(error).__name__}: {error}"
        return ""
    responses.append(response)
    text = H._text_of(response)
    aux[step] = text
    return text


def brief(state, config):
    messages = H._clean_messages(state["message_list"])
    state = {**state, "aux": {}, "responses": [], "messages": messages}
    transcript = H._render_transcript(messages)
    text = _call(
        state, config, "brief",
        [{"role": "system", "content": H.BRIEF_SYSTEM},
         {"role": "user", "content": H.BRIEF_USER.format(transcript=transcript)}],
    )
    aux = state["aux"]
    default_language = "the language of the user's last message"
    reply_language = H._header_value(text, "REPLY_LANGUAGE", default_language)
    same_language = H._header_value(text, "SAME_LANGUAGE_AS_LAST_USER_MESSAGE", "yes").lower()
    aux["reply_language"] = reply_language
    aux["urgency"] = H._header_value(text, "URGENCY", "unknown")
    aux["audience"] = H._header_value(text, "AUDIENCE", "unknown")
    aux["task"] = H._header_value(text, "TASK", "unknown")
    return {
        "aux": aux, "responses": state["responses"], "messages": messages, "transcript": transcript,
        "user_text": H._last_user_text(messages), "brief": text, "reply_language": reply_language,
        "check_language": not same_language.startswith("no"),
    }


def scaffold(state, config):
    aux = state["aux"]
    checklist = H._build_scaffold(
        aux["audience"], aux["task"], aux["urgency"],
        H._header_value(state["brief"], "ENOUGH_INFORMATION", "yes"),
    )
    aux["scaffold"] = checklist
    return {
        "aux": aux,
        "draft_system": H.DRAFT_SYSTEM.format(
            reply_language=state["reply_language"], scaffold=checklist,
            brief=state["brief"] or "(no brief available; rely on the conversation)",
        ),
    }


def draft(state, config):
    text = H._strip_wrapping(
        _call(state, config, "draft", [{"role": "system", "content": state["draft_system"]}] + state["messages"])
    )
    return {"draft": text, "aux": state["aux"], "responses": state["responses"]}


def draft_retry(state, config):
    clean_system = H.DRAFT_SYSTEM.format(
        reply_language="the language of the user's last message",
        scaffold=H._build_scaffold("unknown", "unknown", "unknown", "yes"),
        brief="(no brief available; rely on the conversation)",
    )
    text = H._strip_wrapping(
        _call(state, config, "draft_retry", [{"role": "system", "content": clean_system}] + state["messages"])
    )
    return {"draft": text, "aux": state["aux"], "responses": state["responses"]}


def review(state, config):
    aux = state["aux"]
    aux["check_draft"] = (
        H._find_defect(state["draft"], state["user_text"], state["transcript"], state["check_language"]) or "ok"
    )
    text = ""
    if state["draft"]:
        text = _call(
            state, config, "review",
            [{"role": "system", "content": H.REVIEW_SYSTEM},
             {"role": "user", "content": H.REVIEW_USER.format(transcript=state["transcript"], draft=state["draft"])}],
        )
    aux["final_source"] = "draft"
    return {"review": text, "final": state["draft"], "aux": aux, "responses": state["responses"]}


def revise(state, config):
    aux, d = state["aux"], state["draft"]
    revised = H._strip_wrapping(
        _call(
            state, config, "revision",
            [{"role": "system", "content": H.REVISE_SYSTEM.format(reply_language=state["reply_language"])},
             {"role": "user", "content": H.REVISE_USER.format(transcript=state["transcript"], draft=d, review=state["review"])}],
        )
    )
    if len(revised) >= H.MIN_REVISION_RATIO * len(d) and revised:
        aux["final_source"] = "revision"
        return {"final": revised, "aux": aux, "responses": state["responses"]}
    aux["revision_rejected"] = "empty or implausibly short compared with the draft"
    return {"aux": aux, "responses": state["responses"]}


def final_check(state, config):
    aux, final, d = state["aux"], state["final"], state["draft"]
    if state["review"] and "revision" not in aux and "revision_rejected" not in aux and "revision_error" not in aux:
        if not (d and H._review_requests_changes(state["review"])):
            aux["revision_skipped"] = "reviewer passed the draft"
    defect = H._find_defect(final, state["user_text"], state["transcript"], state["check_language"])
    aux["check_final"] = defect or "ok"
    if defect and aux["final_source"] != "draft" and aux["check_draft"] == "ok":
        final, defect = d, ""
        aux["final_source"] = "draft (revision failed checks)"
    if defect == "empty":
        final = H.LAST_RESORT_REPLY
        aux["final_source"] = "last resort (no model output)"
        aux["unresolved_defect"] = defect
        defect = ""
    return {"final": final, "defect": defect, "aux": aux}


def repair(state, config):
    aux, defect = state["aux"], state["defect"]
    repaired = H._strip_wrapping(
        _call(
            state, config, "repair",
            [{"role": "system", "content": H.REPAIR_SYSTEM.format(reply_language=state["reply_language"])},
             {"role": "user", "content": H.REPAIR_USER.format(
                 transcript=state["transcript"], reply=state["final"], defect=H.DEFECT_TEXT[defect])}],
        )
    )
    repaired_defect = H._find_defect(repaired, state["user_text"], state["transcript"], state["check_language"])
    aux["check_repair"] = repaired_defect or "ok"
    if not repaired_defect:
        aux["final_source"] = "repair"
        return {"final": repaired, "aux": aux, "responses": state["responses"]}
    aux["unresolved_defect"] = defect
    return {"aux": aux, "responses": state["responses"]}


builder = StateGraph(State)
for node in (brief, scaffold, draft, draft_retry, review, revise, final_check, repair):
    builder.add_node(node.__name__, node)
builder.add_edge(START, "brief")
builder.add_edge("brief", "scaffold")
builder.add_edge("scaffold", "draft")
builder.add_conditional_edges("draft", lambda s: "review" if s["draft"] else "draft_retry", ["review", "draft_retry"])
builder.add_edge("draft_retry", "review")
builder.add_conditional_edges(
    "review",
    lambda s: "revise" if s["draft"] and s["review"] and H._review_requests_changes(s["review"]) else "final_check",
    ["revise", "final_check"],
)
builder.add_edge("revise", "final_check")
builder.add_conditional_edges("final_check", lambda s: "repair" if s["defect"] else END, ["repair", END])
builder.add_edge("repair", END)
graph = builder.compile()


def run(model, message_list):
    """Same return format as core.run: (final reply, intermediate outputs, model responses)."""
    out = graph.invoke({"message_list": message_list}, config={"configurable": {"model": model}})
    aux = out["aux"]
    aux["model_calls"] = str(len(out["responses"]))
    aux["final"] = out["final"]
    return out["final"], aux, out["responses"]
