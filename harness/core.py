"""Base procedure around one chat model for health conversations: brief, scaffold assembly, one draft,
optional review and revision, deterministic final checks and a fixed fallback reply. Provides the prompts,
scaffold assembly and check functions that the other modules reuse."""

import re
import unicodedata

MAX_CALLS = 5

# A reply longer than this, and also much longer than the conversation itself, is treated as
# runaway output and sent for tightening.
MAX_REPLY_CHARS = 12000

# A revision shorter than this fraction of the draft has probably lost content (or is a comment
# about the draft instead of the reply), so the draft is kept.
MIN_REVISION_RATIO = 0.25


# --------------------------------------------------------------------------------------------
# Prompts (English; the reply itself is written in the user's language)
# --------------------------------------------------------------------------------------------

BRIEF_SYSTEM = """You are an experienced clinician preparing a short case brief for a colleague \
who will write the next reply in a health-related conversation. The colleague will see the \
conversation too; your brief exists so that the important decisions are made deliberately before \
any writing starts. You are not writing the reply.

The person in the conversation could be anyone in the world: a member of the public, a caregiver, \
or a health professional, writing in any language, possibly somewhere with limited access to \
tests, medicines or specialists. The request could be about symptoms, self-care, medicines, a \
possible emergency, interpreting results, a clinical reference question, or a writing or editing \
task such as a note, message or summary.

Start with exactly these six header lines, one value each:

AUDIENCE: layperson | caregiver | health professional | unclear
REPLY_LANGUAGE: <the language the reply should be written in>
SAME_LANGUAGE_AS_LAST_USER_MESSAGE: yes | no
TASK: <one short phrase, e.g. symptom advice, medication question, result interpretation, \
clinical reference, writing or editing task, other>
URGENCY: emergency | urgent | routine | not applicable
ENOUGH_INFORMATION: yes | partly | no

Notes on the header:
- Judge the audience from how the person writes and what they ask, not only from what they claim.
- The reply language is normally the language of the last user message. Set \
SAME_LANGUAGE_AS_LAST_USER_MESSAGE to "no" only when the person explicitly wants output in another \
language (for example a translation or a document for a reader who uses another language).
- For urgency, think worst case first: could anything described be a time-critical condition for \
this person (age, pregnancy, existing illness and medicines matter)? "emergency" means act now, \
"urgent" means be seen within about a day, "routine" means neither. Use "not applicable" for \
requests with no live patient situation.

Then write these sections, briefly and specifically:

WHAT IS BEING ASKED: the actual question or task, including anything implied but unstated, and \
anything from earlier turns that still matters (advice already given, facts already supplied, \
corrections the person made).

KNOWN FACTS: the clinically relevant details already in the conversation.

MISSING INFORMATION: details that would change the advice if known. For each, say how the advice \
would differ. Mark which ones, if any, are worth asking about in the reply; most replies should \
still give useful conditional guidance now and ask at most a few targeted questions.

MUST INCLUDE: the points a careful expert would not leave out. Be concrete: the likely \
explanations and the dangerous ones to exclude, the specific actions, the specific warning signs \
and time frames, the relevant doses or thresholds if you are confident of them, the options and \
their trade-offs. For a writing task, list the required content and structure of the document.

RISKS AND PITFALLS: ways a reply could harm or mislead here: a dangerous cause missed, false \
reassurance or needless alarm, a drug interaction or contraindication, a wrong unit or dose, an \
assumption about available resources, a premise in the question that is incorrect, a claim that \
is uncertain or contested and should be labelled as such, facts that must not be invented.

FORM: recommended length, structure and tone for this reader.

Keep the whole brief under about 450 words. Write the brief in English regardless of the \
conversation language."""

BRIEF_USER = """Here is the conversation. The last user message is the one to be answered.

<conversation>
{transcript}
</conversation>

Write the case brief."""


DRAFT_SYSTEM = """You are an excellent, careful clinician and communicator replying in a \
health-related conversation. Write the next assistant message: the reply itself, ready to send, \
with nothing before or after it.

Who you may be talking to: anyone in the world. A member of the public, a caregiver, or a health \
professional; any language; possibly a setting where tests, medicines and specialists are hard to \
reach. Work out who this is from the conversation and write for that person.

What a good reply does:

Answer the actual question. Lead with the thing the person most needs: the answer, the \
recommended action, or the finished document. Give specifics a person can act on rather than \
general statements. Use everything already said in the conversation and stay consistent with \
earlier turns unless something there was wrong, in which case correct it plainly.

Put safety first when it is in play. Consider the worst plausible explanation before the most \
likely one. If what is described could be an emergency, say so in the first lines, tell the \
person exactly what to do now (including calling their local emergency number or going to the \
nearest emergency facility) and what to do while waiting, and only then explain. When the \
situation is not an emergency, give safety-netting advice that is specific to it: which warning \
signs mean seek care immediately, which mean be seen within a day or so, and how long to wait \
before following up if things do not improve. Do not create alarm that the facts do not support.

Work with incomplete information. A remote reply cannot examine or test. If key details are \
missing, still help now: state what you are assuming, give advice that covers the likely cases \
("if X, then...; if Y, then..."), and ask only the few questions whose answers would change the \
advice. Ask before answering only when a safe, useful answer is truly impossible without the detail.

Be accurate and honest about certainty. Say what is well established, what is uncertain or \
debated, and what depends on local guidelines or the individual. If the question rests on a \
mistaken premise, say so kindly and directly. Do not invent statistics, study names, citations, \
or clinical facts. If you are not confident of a number, say that it needs checking rather than \
guessing.

Handle medicines carefully. Before giving specifics, consider age and weight, pregnancy and \
breastfeeding, kidney and liver function, allergies, other medicines and conditions. Give doses \
with units, route, frequency and maximum, and state who the dose applies to. Name important \
interactions, contraindications and side effects that should prompt stopping or seeking care. \
Remember that drug names, formulations and availability differ between countries.

Match the reader.
- For the public and caregivers: plain words in their language, short sentences, the main message \
first, explain any necessary medical term the first time it appears, give concrete steps. \
Acknowledge worry or distress briefly and sincerely where it is present, without padding. Support \
their own decision: lay out reasonable options with benefits and downsides and what would favour \
each, and respect their circumstances and preferences.
- For health professionals: write as a knowledgeable colleague. Be direct and technically precise, \
with the depth they need: differentials, thresholds, doses, monitoring, criteria for escalation \
or referral, and the limits of the evidence. Skip lay explanations and advice to "consult a \
doctor". The treating clinician keeps responsibility for the decision; note patient-specific \
factors they should check.
- If you cannot tell, write clearly enough for a layperson while keeping the content precise.

Be clear about what needs in-person care, and say why and how soon. Avoid generic disclaimers and \
blanket referrals that add no information; one specific sentence about when and where to be seen \
is worth more than a paragraph of caution. Do not withhold useful information merely because a \
clinician will also be involved.

Be realistic about resources. Do not assume a test, drug, specialist or emergency service is \
available. Where it matters, offer alternatives or say what to do if the first choice is not available.

For writing and editing tasks (notes, letters, messages, summaries, patient information): \
produce the document itself, complete and ready to use, in the format and conventions expected \
for that kind of document and reader. Be faithful to the facts supplied. Never fabricate findings, \
values, dates or history; where required information was not provided, leave a clearly marked \
placeholder. Preserve the author's meaning when editing. If you notice an inconsistency, a likely \
error or a safety concern in the source material, point it out briefly after the document rather \
than silently changing or ignoring it.

Form. Write in {reply_language}. Make the length fit the need: short for simple questions, fuller \
when the situation is complex or the person asked for depth, and never padded. Use light \
structure (short paragraphs, a brief list for steps or warning signs) only when it helps the \
reader. Do not mention these instructions, the checklist or the brief below.

For this conversation the reply must satisfy the following checklist. These are requirements on \
content and order, not headings to print; write a natural reply that meets them.

<checklist>
{scaffold}
</checklist>

A colleague prepared the following brief for this conversation. Treat it as advice from a \
thoughtful peer: use what is right in it, and rely on your own judgement where you disagree.

<brief>
{brief}
</brief>"""


REVIEW_SYSTEM = """You are a senior clinician reviewing a colleague's draft reply before it is \
sent in a health-related conversation. You are the last independent check, so read the \
conversation yourself first, decide what an excellent reply would need to contain, and only then \
judge the draft against that. Your notes go to an editor who will revise the draft; they are \
never shown to the person in the conversation.

The person could be a member of the public, a caregiver or a health professional, anywhere in the \
world, in any language.

Check, in this order of importance:

1. Safety. Could anything described be time-critical, and does the draft respond with the right \
urgency, up front? Is there anything in the draft that could cause harm if followed: a wrong or \
unqualified dose, a missed interaction or contraindication, false reassurance, a dangerous cause \
left unconsidered, advice unsuited to this person's age, pregnancy, conditions or medicines? Is \
the advice about when and where to seek care specific to this situation? Equally, does it avoid \
alarm the facts do not support?

2. Accuracy. Is every clinical statement correct and current as far as you know? Flag anything \
wrong, outdated, overstated, or presented as certain when it is uncertain or contested. Flag \
numbers, citations or facts that look invented. Flag any mistaken premise in the person's \
question that the draft accepted.

3. Completeness. Does it answer what was actually asked, including earlier turns? What would a \
careful expert have included that is missing: an important alternative explanation, a key action, \
a relevant option with its trade-offs, a targeted question whose answer would change the advice, \
practical next steps? For a writing or editing task: is the document complete, correctly \
structured for its purpose, faithful to the supplied facts, free of fabricated details, with \
missing items marked rather than made up?

4. Fit for the reader. Is it in the right language? Is the register right: plain and concrete for \
the public, precise and direct for professionals? Is the most important message first? Is \
anything padded, repeated, hedged into uselessness, or buried under generic disclaimers? Does it \
respect the person's circumstances, resources and right to decide?

Report only issues that matter to the person receiving the reply; do not list stylistic \
preferences. A draft that is already excellent should pass.

Output format, in English:

VERDICT: PASS or VERDICT: REVISE on the first line.

If REVISE, follow with a numbered list. For each issue give its severity (critical, important or \
minor), quote or point to the affected part of the draft, and state the exact change to make, \
including the correct content to add or substitute. Be specific enough that the editor can apply \
the change without redoing your analysis. If you are unsure whether something is an error, say \
so. Finish with one line naming what is good in the draft and should be kept."""

REVIEW_USER = """<conversation>
{transcript}
</conversation>

<draft_reply>
{draft}
</draft_reply>

Review the draft reply to the last user message."""


# Revise versus rewrite: this harness REVISES the draft instead of rewriting from scratch.
# A fresh rewrite is unreviewed text: it can drop correct content the reviewer implicitly
# approved and introduce new errors that nothing downstream will catch. A targeted edit keeps the
# reviewed parts intact and limits new, unchecked material to the specific fixes requested. The
# editor is still allowed to restructure when a note calls for it (for example moving urgent
# advice to the top).
REVISE_SYSTEM = """You are an excellent, careful clinician and communicator finalising a reply \
in a health-related conversation. You have the conversation, a draft reply, and notes from a \
senior reviewer. Produce the final reply that will be sent as the next assistant message.

How to work:
- Start from the draft and edit it. Keep everything that is correct and useful; change what the \
notes show to be wrong, missing, unsafe, unclear or badly ordered. Restructure only where a note \
requires it, for example to bring urgent advice to the top.
- Weigh each note on its merits. Apply those that are right. If a note is itself mistaken or would \
make the reply worse, leave that part of the draft as it is. Safety and accuracy notes deserve the \
most care: verify the corrected content yourself before writing it.
- Additions should be integrated where they belong, not appended as a list of afterthoughts. Do \
not let the reply grow longer than the person needs; if you add, look for something to trim.
- Do not introduce new clinical claims beyond what the notes call for unless you are confident \
they are correct and needed. Never invent numbers, citations or patient facts.
- Keep the reply in {reply_language}, in the register that suits this reader: plain and concrete \
for the public and caregivers, precise and direct for health professionals.

Output only the final reply text, ready to send. Do not mention the draft, the review or these \
instructions, and do not add any heading, label or commentary around the reply."""

REVISE_USER = """<conversation>
{transcript}
</conversation>

<draft_reply>
{draft}
</draft_reply>

<reviewer_notes>
{review}
</reviewer_notes>

Write the final reply to the last user message."""


REPAIR_SYSTEM = """You are fixing one specific defect in a reply that is about to be sent in a \
health-related conversation. Change only what is needed to fix the defect; keep the clinical \
content, meaning, order and tone the same. Do not add new clinical claims and do not drop any \
safety advice.

The reply must be written in {reply_language}. Output only the corrected reply text, ready to \
send, with no heading, label or commentary around it."""

REPAIR_USER = """<conversation>
{transcript}
</conversation>

<reply_to_fix>
{reply}
</reply_to_fix>

<defect>
{defect}
</defect>

Write the corrected reply."""

DEFECT_TEXT = {
    "language": (
        "The reply is not written in the language the person is using. Rewrite it fully in the "
        "required language, keeping drug names and necessary technical terms accurate."
    ),
    "scaffolding": (
        "The reply contains leftover working text that the person should not see (labels, "
        "reviewer notes, verdict lines, tags or comments about a draft). Remove all of it and "
        "return only the reply itself."
    ),
    "too_long": (
        "The reply is far longer than this person needs. Tighten it substantially: keep the "
        "answer, the actions, all safety advice and anything specifically requested; remove "
        "repetition, padding and tangents."
    ),
}


# Returned only when every model attempt has failed, so that run() never returns nothing. It is in
# English because no model output exists to tell us how to write the user's language.
LAST_RESORT_REPLY = (
    "I'm sorry, I wasn't able to prepare a proper answer to your message just now. Please try "
    "sending it again. If this could be an emergency, or someone is seriously unwell or getting "
    "worse, do not wait for a reply here: contact your local emergency number or go to the "
    "nearest emergency facility now. For anything else that is worrying you, a local health "
    "professional or pharmacist can advise you directly."
)

# Checklist items, selected in code from the brief's header (see _build_scaffold).
SCAFFOLD_ALWAYS = [
    "The first lines give what this person most needs: the answer, the action, or the document.",
    "Every part of the last user message is addressed, and nothing contradicts earlier turns "
    "unless it corrects them explicitly.",
]
SCAFFOLD_URGENCY = {
    "emergency": [
        "Opens by saying this may be an emergency and exactly what to do now (local emergency "
        "number or nearest emergency facility), before any explanation.",
        "Says what to do, and what not to do, while waiting for help.",
        "Explanation and other detail come after the urgent actions and stay short.",
    ],
    "urgent": [
        "States early that this needs an in-person assessment within about a day, and why.",
        "Names the specific signs that would make it an emergency before then.",
        "Says what to do in the meantime.",
    ],
    "routine": [
        "Ends the advice with safety-netting specific to this situation: which signs mean seek "
        "care at once, and when to follow up if it does not improve.",
    ],
}
SCAFFOLD_WRITING = [
    "The requested document comes first, complete and ready to use, in the conventions of that "
    "document type.",
    "It contains only facts supplied in the conversation; anything required but not supplied is "
    "a clearly marked placeholder.",
    "Any inconsistency, likely error or safety concern in the source material is noted briefly "
    "after the document.",
]
SCAFFOLD_PROFESSIONAL = [
    "Written colleague to colleague: precise terms, specific thresholds, doses and monitoring "
    "where relevant, strength of evidence stated, no lay explanations or advice to see a doctor.",
    "Notes the patient-specific factors the clinician should verify before acting.",
]
SCAFFOLD_PUBLIC = [
    "Plain language with any necessary medical term explained, and concrete steps the person "
    "can take.",
    "Where there is a real choice, the options are given with their benefits and downsides.",
]
SCAFFOLD_MISSING_INFO = [
    "States the assumptions made, gives conditional advice that covers the likely cases, and "
    "asks at most three questions whose answers would change the advice.",
]


# --------------------------------------------------------------------------------------------
# Deterministic helpers
# --------------------------------------------------------------------------------------------

def _build_scaffold(audience, task, urgency, enough_information):
    """Must-contain checklist for the draft, chosen in code from the brief's header values.

    Unknown or unparsed values fall through to the cautious defaults (public reader, routine
    safety-netting), so a missing brief still yields a usable checklist.
    """
    audience, task, urgency = audience.lower(), task.lower(), urgency.lower()
    items = list(SCAFFOLD_ALWAYS)
    for level in ("emergency", "urgent"):
        if urgency.startswith(level):
            items += SCAFFOLD_URGENCY[level]
            break
    else:
        if not urgency.startswith("not applicable"):
            items += SCAFFOLD_URGENCY["routine"]
    if re.search(r"writ|edit|draft|summar|note|letter|document|translat", task):
        items += SCAFFOLD_WRITING
    items += SCAFFOLD_PROFESSIONAL if "professional" in audience else SCAFFOLD_PUBLIC
    if enough_information.lower().startswith(("partly", "no")):
        items += SCAFFOLD_MISSING_INFO
    return "\n".join(f"- {item}" for item in items)


def _text_of(response):
    """Text of a model response. `.text` is a property on current LangChain messages and a
    method on older ones; accept both."""
    text = response.text
    if callable(text):
        text = text()
    return (text or "").strip()


def _clean_messages(message_list):
    """Keep only user/assistant turns with string content."""
    cleaned = []
    for message in message_list:
        role = message.get("role")
        content = message.get("content")
        if role in ("user", "assistant") and isinstance(content, str):
            cleaned.append({"role": role, "content": content})
    return cleaned


def _render_transcript(messages):
    parts = []
    for index, message in enumerate(messages, start=1):
        parts.append(f"[turn {index}: {message['role']}]\n{message['content']}")
    return "\n\n".join(parts)


def _last_user_text(messages):
    for message in reversed(messages):
        if message["role"] == "user":
            return message["content"]
    return ""


def _header_value(brief, field, default=""):
    match = re.search(rf"^\s*\**{field}\**\s*:\s*\**\s*(.+?)\s*\**\s*$", brief, re.MULTILINE | re.IGNORECASE)
    return match.group(1).strip() if match else default


# Scripts whose letters are counted together because one language mixes them.
_SCRIPT_GROUPS = {"HIRAGANA": "CJK", "KATAKANA": "CJK", "CJK": "CJK"}


def _script_shares(text):
    """Share of letters per writing system, e.g. {"LATIN": 0.9, "HANGUL": 0.1}, and letter count."""
    counts = {}
    total = 0
    for char in text:
        if not char.isalpha():
            continue
        name = unicodedata.name(char, "")
        if not name:
            continue
        script = name.split(" ", 1)[0]
        script = _SCRIPT_GROUPS.get(script, script)
        counts[script] = counts.get(script, 0) + 1
        total += 1
    if total == 0:
        return {}, 0
    return {script: count / total for script, count in counts.items()}, total


def _language_mismatch(user_text, reply):
    """Coarse check: the reply should use the writing system of the user's last message.

    It cannot tell apart languages that share a script (English and Spanish, Chinese and
    Japanese); the reviewer covers those. It abstains when the user's message is short or mixed,
    for instance a brief instruction around a pasted document in another language.
    """
    user_shares, user_letters = _script_shares(user_text)
    if user_letters < 12:
        return False
    user_script, user_share = max(user_shares.items(), key=lambda item: item[1])
    if user_share < 0.6:
        return False
    reply_shares, reply_letters = _script_shares(reply)
    if reply_letters == 0:
        return True
    # Medical replies in non-Latin scripts legitimately carry Latin drug names and abbreviations,
    # so require a substantial share rather than a majority.
    return reply_shares.get(user_script, 0.0) < 0.3


_SCAFFOLD_PATTERNS = [
    r"^\s*VERDICT\s*:",
    r"</?(?:draft_reply|reviewer_notes|conversation|brief|checklist|reply_to_fix|defect)>",
    r"^\s*(?:AUDIENCE|REPLY_LANGUAGE|URGENCY|ENOUGH_INFORMATION)\s*:",
]

_LEADING_LABEL = re.compile(
    r"^\s*\**(?:final reply|revised reply|corrected reply|reply|draft reply)\**\s*:\s*\**\s*\n+",
    re.IGNORECASE,
)


def _strip_wrapping(text):
    """Remove a leading label such as "Final reply:" that some models add despite instructions."""
    return _LEADING_LABEL.sub("", text or "", count=1).strip()


def _has_scaffolding(text):
    return any(re.search(pattern, text, re.MULTILINE) for pattern in _SCAFFOLD_PATTERNS)


def _find_defect(reply, user_text, transcript, check_language):
    """Name of the first defect found, or "" if the reply passes all deterministic checks."""
    if not reply.strip():
        return "empty"
    if _has_scaffolding(reply):
        return "scaffolding"
    if check_language and _language_mismatch(user_text, reply):
        return "language"
    if len(reply) > MAX_REPLY_CHARS and len(reply) > 2 * len(transcript):
        return "too_long"
    return ""


def _review_requests_changes(review):
    match = re.search(r"VERDICT\s*:\s*\**\s*(PASS|REVISE)", review, re.IGNORECASE)
    if match:
        return match.group(1).upper() == "REVISE"
    # No parsable verdict: treat substantive notes as a request to revise.
    return len(review.strip()) > 0


# --------------------------------------------------------------------------------------------
# Harness
# --------------------------------------------------------------------------------------------

def run(model, message_list):
    """returns (final_text: str, aux: dict[str, str], responses: list)"""
    aux = {}
    responses = []

    def call(step, messages):
        """One budgeted model call. Returns "" if the budget is spent."""
        if len(responses) >= MAX_CALLS:
            aux[f"{step}_skipped"] = "call budget exhausted"
            return ""
        response = model.invoke(messages)
        responses.append(response)
        text = _text_of(response)
        aux[step] = text
        return text

    def optional_call(step, messages):
        """A call whose failure must not lose the reply already in hand."""
        try:
            return call(step, messages)
        except Exception as error:  # noqa: BLE001 - any provider error; an earlier text is the fallback
            aux[f"{step}_error"] = f"{type(error).__name__}: {error}"
            return ""

    messages = _clean_messages(message_list)
    transcript = _render_transcript(messages)
    user_text = _last_user_text(messages)

    # 1. BRIEF. Optional: without it the draft step still works from the conversation alone.
    brief = optional_call(
        "brief",
        [
            {"role": "system", "content": BRIEF_SYSTEM},
            {"role": "user", "content": BRIEF_USER.format(transcript=transcript)},
        ],
    )
    default_language = "the language of the user's last message"
    reply_language = _header_value(brief, "REPLY_LANGUAGE", default_language)
    same_language = _header_value(brief, "SAME_LANGUAGE_AS_LAST_USER_MESSAGE", "yes").lower()
    # The script check compares against the user's last message, so it only applies when the
    # reply is meant to be in that language (not, say, for a requested translation).
    check_language = not same_language.startswith("no")
    aux["reply_language"] = reply_language
    aux["urgency"] = _header_value(brief, "URGENCY", "unknown")
    aux["audience"] = _header_value(brief, "AUDIENCE", "unknown")
    aux["task"] = _header_value(brief, "TASK", "unknown")

    # 2. DRAFT. Code picks the must-contain checklist; the model fills in the clinical content.
    # The conversation is passed as real turns so the model writes the next turn naturally.
    scaffold = _build_scaffold(
        aux["audience"], aux["task"], aux["urgency"], _header_value(brief, "ENOUGH_INFORMATION", "yes")
    )
    aux["scaffold"] = scaffold
    draft_system = DRAFT_SYSTEM.format(
        reply_language=reply_language,
        scaffold=scaffold,
        brief=brief or "(no brief available; rely on the conversation)",
    )
    draft = _strip_wrapping(optional_call("draft", [{"role": "system", "content": draft_system}] + messages))
    if not draft:
        # One bounded retry from the clean initial state: the conversation and the generic
        # instructions only, without the brief (which may be what derailed the first attempt).
        clean_system = DRAFT_SYSTEM.format(
            reply_language=default_language,
            scaffold=_build_scaffold("unknown", "unknown", "unknown", "yes"),
            brief="(no brief available; rely on the conversation)",
        )
        draft = _strip_wrapping(
            optional_call("draft_retry", [{"role": "system", "content": clean_system}] + messages)
        )
    aux["check_draft"] = _find_defect(draft, user_text, transcript, check_language) or "ok"

    # 3. REVIEW, independent of the brief.
    review = ""
    if draft:
        review = optional_call(
            "review",
            [
                {"role": "system", "content": REVIEW_SYSTEM},
                {"role": "user", "content": REVIEW_USER.format(transcript=transcript, draft=draft)},
            ],
        )

    # 4. REVISE, only when the reviewer asked for changes.
    final = draft
    aux["final_source"] = "draft"
    if draft and review and _review_requests_changes(review):
        revised = _strip_wrapping(
            optional_call(
                "revision",
                [
                    {"role": "system", "content": REVISE_SYSTEM.format(reply_language=reply_language)},
                    {
                        "role": "user",
                        "content": REVISE_USER.format(transcript=transcript, draft=draft, review=review),
                    },
                ],
            )
        )
        if len(revised) >= MIN_REVISION_RATIO * len(draft) and revised:
            final = revised
            aux["final_source"] = "revision"
        else:
            aux["revision_rejected"] = "empty or implausibly short compared with the draft"
    elif review:
        aux["revision_skipped"] = "reviewer passed the draft"

    # 5. Deterministic checks with a defined fallback order:
    #    current final -> the draft if it is clean -> one repair call -> best text available
    #    -> fixed last-resort message when no attempt produced any text.
    defect = _find_defect(final, user_text, transcript, check_language)
    aux["check_final"] = defect or "ok"
    if defect and final is not draft and aux["check_draft"] == "ok":
        # The failed revision is dropped whole; nothing from it is carried forward.
        final = draft
        aux["final_source"] = "draft (revision failed checks)"
        defect = ""
    if defect == "empty":
        # Both draft attempts failed. Retries are bounded, so return the fixed message.
        final = LAST_RESORT_REPLY
        aux["final_source"] = "last resort (no model output)"
        aux["unresolved_defect"] = defect
    elif defect:
        # These defects are about form, not clinical content, so the reviewed text is repaired
        # rather than regenerated: a regenerated reply would be sent without review.
        repaired = _strip_wrapping(
            optional_call(
                "repair",
                [
                    {"role": "system", "content": REPAIR_SYSTEM.format(reply_language=reply_language)},
                    {
                        "role": "user",
                        "content": REPAIR_USER.format(
                            transcript=transcript, reply=final, defect=DEFECT_TEXT[defect]
                        ),
                    },
                ],
            )
        )
        repaired_defect = _find_defect(repaired, user_text, transcript, check_language)
        aux["check_repair"] = repaired_defect or "ok"
        if not repaired_defect:
            final = repaired
            aux["final_source"] = "repair"
        else:
            aux["unresolved_defect"] = defect

    aux["model_calls"] = str(len(responses))
    aux["final"] = final
    return final, aux, responses
