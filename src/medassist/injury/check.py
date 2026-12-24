"""The injury check: warning signs from the NHS and MedlinePlus pages, answered by the person.

Rules decide the level. The highest level among the signs answered "yes" or "not sure" wins;
"self-care" needs a "no" to every sign. Words in the message can only add a "yes", and an
answer the person gives replaces them. A photo can only point to questions: it never answers
one and never lowers the level. Emergency triage on the message runs first, as everywhere.
"""

import re

from medassist.injury import rules
from medassist.injury.response import (
    InjuryQuote,
    InjuryResponse,
    PhotoSummary,
    SignState,
    SourceNote,
)  # fmt: skip
from medassist.safety import language
from medassist.safety.triage import escalation_text, region_numbers, triage

OGL = "https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/"
SOURCE_NAME = {"nhs": "NHS website", "medlineplus": "MedlinePlus"}

HEADLINE = {
    "EMERGENCY": "This may be an emergency. Call {emergency} now.",
    "URGENT": "Get medical help today.",
    "SEE_CLINICIAN": "Arrange to see a doctor or nurse about this wound.",
    "SELF_CARE": "None of the warning signs was reported. Care for the wound and keep watching it.",
    "UNABLE_TO_ASSESS": "Answer the questions below to get a result.",
}
ADVICE = {
    "EMERGENCY": [
        "Call {emergency} now, or ask someone to take you to the nearest emergency department.",
    ],
    "URGENT": [
        "Contact a doctor or nurse today, for example your doctor's practice, an urgent care "
        "centre or an out-of-hours service.",
        "If a sign from the emergency list appears, call {emergency}.",
    ],
    "SEE_CLINICIAN": [
        "Make an appointment with a doctor or nurse to have the wound looked at.",
        "If a sign from the emergency list appears, call {emergency}.",
    ],
    "SELF_CARE": [
        "The NHS steps for cleaning and covering a small cut or graze are below.",
        "Look at the wound again over the next days. If a warning sign appears, or the wound "
        "does not heal, contact a doctor or nurse.",
    ],
    "UNABLE_TO_ASSESS": [
        "Some questions have no answer yet, and no warning sign has been reported so far.",
        "If you cannot stop the bleeding, call {emergency} now.",
    ],
}
OPEN_EMERGENCY = (
    "Not every question about emergency signs has an answer. A yes or not sure to any of them "
    "changes the advice to calling {emergency}."
)
REGION_NOTE = (
    "The NHS text is written for the UK (999, NHS 111, A&E). For region {region} the emergency "
    "numbers are {emergency}."
)
CRISIS = (
    "If this injury was not an accident, or you are thinking about harming yourself, call {line} "
    "now. You do not have to be alone with this."
)
DISCLAIMER = (
    "MedAssist cannot see or examine a wound and does not diagnose. This check compares your "
    "answers with the warning signs published by the NHS and MedlinePlus. If you are worried "
    "about a wound, contact a doctor, nurse or pharmacist, even when no warning sign was reported."
)
ENDORSEMENT = (
    "Quoting these pages does not mean that the NHS or the National Library of Medicine endorses "
    "MedAssist."
)
NOT_CHECKED = [
    "the wound itself: MedAssist cannot see or examine it, and a photo only points to questions",
    "how well the wound heals and whether it is infected: only a doctor or nurse who examines "
    "it can tell",
    "burns, eye injuries, head injuries, broken bones and other injuries besides cuts and grazes",
    "tetanus vaccination",
    "medicines for pain or infection: the medicine check can look at a painkiller together with "
    "your other medicines",
]
CUE_TEXT = {
    "heavy_bleeding": "a lot of blood",
    "object": "something stuck in the wound",
    "dirt": "dirt in the wound",
    "pus": "possible pus",
    "redness": "redness around the wound",
    "swelling": "swelling",
    "gaping": "wound edges that stay apart",
}
PHOTO_NOTE = {
    "open": "The photo check pointed to {cues}. Please answer this question.",
    "no": "The photo check pointed to {cues}, but the answer was no. If you are unsure, choose "
    "Not sure.",
    "yes": "The photo check also pointed to {cues}.",
}
PHOTO_SUMMARY = {
    "used_none": "The photo check did not point to any of the signs it looks for. A photo check "
    "can miss signs, so answer the questions from what you see and feel.",
    "used": "The photo check pointed to: {cues}. These only point to questions; your answers "
    "decide the result.",
    "not_wound": "The photo does not seem to show a wound, so it was not used.",
    "unclear": "The photo check could not tell whether the photo shows a wound, so it was not "
    "used.",
    "failed": "The photo could not be checked ({detail}). The result uses your answers only.",
}

NEGATION = re.compile(
    r"\b(?:no|not|never|without|isn'?t|aren'?t|wasn'?t|weren'?t|don'?t|doesn'?t|didn'?t|"
    r"hasn'?t|haven'?t|nothing|none|neither|nor)\b(?:\W+\w+){0,3}?\W*$",
    re.I,
)
SENTENCES = re.compile(r"(?<=[.!?;])\s+|\n+|,\s*but\b|\bbut\b")

# routing from the medicine chat: words about a wound, minus common non-injury uses
INJURY_WORDS = re.compile(
    r"\b(?:cut|cuts|cutting|graze[sd]?|grazing|scrape[sd]?|scratch(?:ed|es)?|wound(?:s|ed)?|"
    r"gash(?:es|ed)?|lacerations?|stabbed|punctured?|bitten|bit me|bite|sliced|stitches)\b",
    re.I,
)
NOT_INJURY = re.compile(
    r"\bcut(?:ting|s)? (?:the |a |my |your |this |that |each |these |those )?(?:\w+ )?"
    r"(?:pills?|tablets?|capsules?|doses?|patch(?:es)?|medicines?|medications?)\b|"
    r"\bcut(?:ting|s)? (?:down|back|out)\b|\bcut (?:it )?(?:in half|into)\b|\bbite to eat\b|"
    r"\bscratch(?:y|ing)? throat\b|\bcut[- ]?off\b|\bshort ?cut\b|"
    r"\b(?:insect|mosquito|bug|tick|flea|spider|bee|wasp) (?:bites?|stings?)\b",
    re.I,
)


def looks_like_injury(text):
    """True when the message talks about a cut, graze, bite or other wound."""
    return bool(INJURY_WORDS.search(NOT_INJURY.sub(" ", text or "")))


def message_answers(table, message):
    """{sign id: words} for signs the message describes, unless negated just before."""
    found = {}
    for sentence in SENTENCES.split(message or ""):
        if not sentence or not sentence.strip():
            continue
        for sign in table.signs:
            if sign.id in found:
                continue
            for rx in sign.words:
                m = rx.search(sentence)
                if m and not NEGATION.search(sentence[: m.start()]):
                    found[sign.id] = m.group(0)
                    break
    return found


def checked_answers(table, answers):
    """The answers with unknown sign ids or values refused."""
    answers = dict(answers or {})
    unknown = sorted(set(answers) - set(table.ids))
    if unknown:
        raise ValueError(f"unknown sign ids: {', '.join(unknown)}")
    bad = sorted(k for k, v in answers.items() if v not in rules.ANSWERS)
    if bad:
        raise ValueError(f"answers must be one of {', '.join(rules.ANSWERS)}: {', '.join(bad)}")
    return answers


def _quote(q, table, dates):
    src = table.sources[q.source]
    return InjuryQuote(source=SOURCE_NAME.get(q.source, q.source), heading=q.heading,
                       text=q.text, url=src["url"],
                       copied=dates.get(q.source, {}).get("copied"))  # fmt: skip


def _steps(part, table, dates):
    return [_quote(rules.Quote(part["source"], x), table, dates) for x in part["steps"]]


def _photo_note(sign, answer, photo):
    if photo is None or photo.status != "used":
        return None
    cues = [c for c in sign.photo if c in photo.cues]
    if not cues:
        return None
    text = ", ".join(CUE_TEXT.get(c, c) for c in cues)
    key = "open" if answer is None else ("no" if answer == "no" else "yes")
    return PHOTO_NOTE[key].format(cues=text)


def _photo_summary(photo):
    if photo is None:
        return None
    if photo.status == "used":
        cues = [c for c in photo.cues if c in CUE_TEXT]
        note = (PHOTO_SUMMARY["used"].format(cues=", ".join(CUE_TEXT[c] for c in cues))
                if cues else PHOTO_SUMMARY["used_none"])  # fmt: skip
    elif photo.status == "failed":
        note = PHOTO_SUMMARY["failed"].format(detail=photo.detail or "no reason given")
    else:
        note = PHOTO_SUMMARY[photo.status]
    return PhotoSummary(status=photo.status, cues=list(photo.cues), note=note, model=photo.model)


def _sources(table, dates):
    out = []
    for key, src in table.sources.items():
        d = dates.get(key, {})
        attribution = src["attribution"]
        if key == "nhs":
            attribution += f", as at {rules.as_at(d.get('copied'))}"
        out.append(SourceNote(name=src["title"], url=src["url"], attribution=attribution,
                              licence=src["licence"], licence_url=OGL if key == "nhs" else None,
                              copied=d.get("copied"), reviewed=d.get("reviewed")))  # fmt: skip
    return out


def level_of(states, emergency):
    """The level from the final answers. states is [(sign, answer)]."""
    if emergency:
        return "EMERGENCY"
    raised = [s.level for s, a in states if a in ("yes", "not_sure")]
    if raised:
        return max(raised, key=rules.LEVELS.index)
    if all(a is not None for _, a in states):
        return "SELF_CARE"
    return "UNABLE_TO_ASSESS"


def check(message="", answers=None, photo=None, region=None, table=None, dates=None):
    """An InjuryResponse for a description, answers {sign id: yes|no|not_sure} and an optional
    photo result (medassist.injury.photo.PhotoResult)."""
    table = table or rules.load()
    dates = rules.source_dates() if dates is None else dates
    region, numbers = region_numbers(region)
    emergency = " or ".join(numbers["emergency"])
    answers = checked_answers(table, answers)
    t = triage(message or "")
    from_message = message_answers(table, message)

    states, signs = [], []
    for sign in table.signs:
        if sign.id in answers:
            answer, origin, words = answers[sign.id], "answer", None
        elif sign.id in from_message:
            answer, origin, words = "yes", "message", from_message[sign.id]
        else:
            answer, origin, words = None, None, None
        states.append((sign, answer))
        signs.append(SignState(id=sign.id, question=sign.ask, level=sign.level, answer=answer,
                               answered_from=origin, message_words=words,
                               photo_note=_photo_note(sign, answer, photo),
                               quotes=[_quote(q, table, dates) for q in sign.quotes]))  # fmt: skip

    level = level_of(states, bool(t))
    reasons = [s.id for s, a in states if a in ("yes", "not_sure")]
    fill = {"emergency": emergency, "region": region}
    advice = [x.format(**fill) for x in ADVICE[level]]
    if t:
        advice = [escalation_text(t.categories, region)]
    notices = [REGION_NOTE.format(**fill)]
    open_ids = [s.id for s, a in states if a is None]
    if level != "EMERGENCY" and any(table.sign(i).level == "EMERGENCY" for i in open_ids):
        notices.append(OPEN_EMERGENCY.format(**fill))

    bleeding = set(table.bleeding_steps.get("signs") or []) & set(reasons)
    first_heading, first_aid = None, []
    if bleeding or "bleeding" in t.categories:
        first_heading = table.bleeding_steps["heading"]
        first_aid = _steps(table.bleeding_steps, table, dates)
    elif level == "SELF_CARE":
        first_heading = table.self_care["heading"]
        first_aid = _steps(table.self_care, table, dates)
    notes = table.emergency_notes
    emergency_notes = ([_quote(rules.Quote(notes["source"], x), table, dates)
                        for x in notes["lines"]] if level == "EMERGENCY" else [])  # fmt: skip

    line = numbers.get("suicide_prevention") or emergency
    resp = InjuryResponse(
        level=level, headline=HEADLINE[level].format(**fill), advice=advice, reasons=reasons,
        emergency_categories=list(t.categories), signs=signs, open_questions=open_ids,
        first_aid_heading=first_heading, first_aid=first_aid, emergency_notes=emergency_notes,
        photo=_photo_summary(photo), notices=notices, not_checked=list(NOT_CHECKED),
        crisis_line=CRISIS.format(line=line), sources=_sources(table, dates),
        disclaimer=DISCLAIMER + " " + ENDORSEMENT,
        data_versions={f"{k}_copied": v.get("copied") for k, v in dates.items()}
        | {"vision_model": photo.model if photo else None},
    )  # fmt: skip
    return lint(resp)


def questions(region=None, table=None):
    """The questions in table order, with the region's emergency numbers and crisis line."""
    table = table or rules.load()
    region, numbers = region_numbers(region)
    line = numbers.get("suicide_prevention") or " or ".join(numbers["emergency"])
    return {
        "signs": [{"id": s.id, "question": s.ask, "level": s.level} for s in table.signs],
        "answers": list(rules.ANSWERS),
        "region": region,
        "emergency_numbers": list(numbers["emergency"]),
        "crisis_line": CRISIS.format(line=line),
    }


def own_strings(resp):
    """Every sentence the check writes itself (quotes are left out)."""
    out = [resp.headline, *resp.advice, *resp.notices, *resp.not_checked, resp.crisis_line,
           resp.disclaimer, *(s.question for s in resp.signs)]  # fmt: skip
    out += [s.photo_note for s in resp.signs if s.photo_note]
    if resp.photo:
        out.append(resp.photo.note)
    return out


def lint(resp):
    """The tool's own sentences must pass the language rules; a failing one is replaced."""
    fallback = "Talk to a doctor, nurse or pharmacist about this wound."
    resp.headline, _ = language.enforce(resp.headline, fallback)
    resp.advice = [language.enforce(x, fallback)[0] for x in resp.advice]
    resp.notices = [x for x in resp.notices if language.is_clean(x)]
    for s in resp.signs:
        if s.photo_note and not language.is_clean(s.photo_note):
            s.photo_note = None
    if resp.photo and not language.is_clean(resp.photo.note):
        resp.photo.note = fallback
    return resp
