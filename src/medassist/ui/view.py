"""What the interface shows, as plain functions with no Streamlit in them (so they can be tested).

The response comes from the API as a dict. Nothing here changes a verdict or a flag; it only
orders, labels and escapes what the API returned, and decides where a photo sent in the chat goes.
"""

import html
import json
import re

from medassist.injury.photo import prepare
from medassist.nlu.messages import MESSAGES

CSS = """
<style>
.ma-banner{border:2px solid #1f2937;background:#f3f5f8;color:#111827;padding:.6rem .9rem;
  border-radius:6px;font-size:.95rem;margin-bottom:.8rem}
.ma-head{display:flex;flex-wrap:wrap;align-items:center;gap:.4rem .8rem;margin:.1rem 0 .4rem 0}
.ma-badge{display:inline-block;font-size:1.05rem;font-weight:700;padding:.3rem .75rem;
  border-radius:8px;white-space:nowrap}
.ma-headline{flex:1 1 18rem;font-weight:600;color:#111827}
.ma-group{font-weight:700;color:#374151;margin:.7rem 0 .1rem 0}
.ma-src{font-size:.85rem;color:#374151;margin:.4rem 0 .1rem 0}
.ma-quote{border-left:4px solid #475569;background:#f8fafc;color:#111827;margin:.2rem 0 .5rem 0;
  padding:.4rem .7rem;white-space:pre-wrap;font-size:.9rem}
.ma-note{border-left:4px solid #94a3b8;color:#1f2937;padding:.15rem .7rem;margin:.3rem 0;
  font-size:.92rem;white-space:pre-wrap}
.ma-text{white-space:pre-wrap;color:#111827}
.ma-emergency{border:4px solid #5c0a0a;background:#fff;color:#111827;padding:1rem;
  border-radius:8px;font-size:1.1rem}
a{text-decoration:underline}
:focus-visible{outline:3px solid #1f4fa3;outline-offset:2px}
</style>
"""

SEVERITY_ORDER = ["SERIOUS", "MODERATE", "MINOR", "UNKNOWN"]
SEVERITY_TITLE = {
    "SERIOUS": "Serious",
    "MODERATE": "Moderate",
    "MINOR": "Minor",
    "UNKNOWN": "Severity not stated by the source",
}
FLAG_TYPE = {
    "DRUG_DRUG": "Two medicines together",
    "DUPLICATION": "Same ingredient or class twice",
    "DRUG_CONDITION": "Medicine and a health condition",
    "ALLERGY": "Allergy",
    "PREGNANCY": "Pregnancy",
    "LACTATION": "Breastfeeding",
    "AGE": "Age group",
    "RENAL": "Kidney function",
    "HEPATIC": "Liver function",
    "BOXED_WARNING": "Boxed warning",
}
SOURCE_NAME = {"FDA_LABEL": "FDA drug label", "DDINTER": "DDInter 2.0 record"}
SECTION_TITLE = {"WARNINGS_PRECAUTIONS": "Warnings and precautions"}

# label, symbol, text colour, background, border. The symbol and the label carry the meaning;
# the colours only support them. No verdict uses green, so nothing looks like an all-clear.
# The symbols are geometric shapes and a plain cross, not emoji.
BADGES = {
    "EMERGENCY": ("Emergency", "■", "#ffffff", "#8a1010", "#5c0a0a"),
    "SERIOUS_CONCERN": ("Serious concern", "✕", "#6b0a0a", "#fde8e8", "#b42318"),
    "CAUTION": ("Caution", "▲", "#4d2f00", "#fff0d1", "#b25e09"),
    "POSSIBLE_CONCERN": ("Possible concern", "◆", "#4a3d00", "#fff8d6", "#8a6d00"),
    "NO_CONCERN_FOUND": ("No specific concern found", "●", "#10294d", "#e8eef7", "#2b5da6"),
    "UNABLE_TO_ASSESS": ("Could not assess", "?", "#1f2a30", "#eceff1", "#546e7a"),
    # injury check levels (EMERGENCY and UNABLE_TO_ASSESS are shared)
    "URGENT": ("Get medical help today", "▲", "#4d2f00", "#fff0d1", "#b25e09"),
    "SEE_CLINICIAN": ("See a doctor or nurse", "◆", "#4a3d00", "#fff8d6", "#8a6d00"),
    "SELF_CARE": ("No warning sign reported", "●", "#10294d", "#e8eef7", "#2b5da6"),
}

EXAMPLES = [
    "Can I take ibuprofen with warfarin? I had a stomach ulcer last year.",
    "I take metformin and lisinopril. I have chronic kidney disease. Anything to flag?",
    "Is sertraline OK with tramadol?",
    "I'm 8 weeks pregnant and take lisinopril.",
    "I'm allergic to penicillin. Can I take amoxicillin?",
    "How much paracetamol can I take per day?",
    "I took too many pills and feel strange.",
    "Can I take ibuprophen with Tylenol and Doliprane?",
]

INJURY_EXAMPLES = [
    "I cut my finger while cooking. It is red, swollen and more painful today.",
]

BANNER = (
    "MedAssist is an information tool, not medical advice. It does not diagnose, prescribe or "
    "change doses, it cannot examine a wound, and it is not a medical device. Talk to a "
    "pharmacist or prescriber before starting, stopping or changing any medicine."
)
INJURY_INTRO = (
    "For cuts, grazes and other small wounds. Answer the questions about warning signs; the "
    "advice level comes from where the NHS and MedlinePlus list each sign. MedAssist cannot "
    "see or examine the wound."
)
PHOTO_NOTE = (
    "Optional: describe the wound or attach a photo with the button in the message box at the "
    "bottom, then send. The photo goes to the MedAssist service on this computer, is checked by a "
    "local model, and is not saved or logged. It can only point to questions; your answers decide "
    "the result. A resized copy stays in this browser tab until you remove it or close the tab."
)
PHOTO_HINT = (
    "For a cut or graze, describe it or attach a photo with the button in the message box. The "
    "photo is checked by a local model on this computer, is not saved or logged, and only points "
    "to questions; it never sets the result."
)
NO_PHOTO_NOTE = (
    "Photos are turned off on this service. Describe the wound in the message box at the bottom, "
    "then send."
)
NO_PHOTO_HINT = "For a cut or graze, describe it or open the Injury check page."
CHAT_PLACEHOLDER = "Ask about your medicines, or attach a photo of a wound"
INJURY_PLACEHOLDER = "Describe the wound or attach a photo, then send"
PHOTO_TYPES = ["jpg", "jpeg", "png"]
PHOTO_HEADLINE = (
    "The photo was checked as a photo of a wound. The injury check below uses the warning signs "
    "published by the NHS and MedlinePlus."
)
PHOTO_SKIPPED = (
    "The photo was not checked. Photos are only checked as photos of a wound, and this message "
    "was answered as a question about medicines. To have the wound checked, send the photo with a "
    "few words about the wound, or open the Injury check page."
)
INJURY_CHOICES = {"Not answered": None, "Yes": "yes", "No": "no", "Not sure": "not_sure"}
ANSWER_TEXT = {"yes": "yes", "no": "no", "not_sure": "not sure"}
STATEMENTS = [
    "This product uses publicly available data courtesy of the U.S. National Library of "
    "Medicine (NLM), National Institutes of Health, Department of Health and Human Services; "
    "NLM is not responsible for the product and does not endorse or recommend this or any "
    "other product.",
    "openFDA label data is not verified by FDA and must not be used for medical decisions.",
    "Interaction records come from DDInter 2.0, used under CC BY-NC-SA 4.0 (non-commercial).",
    "Condition names use NLM MeSH. Retrieval uses the NCBI MedCPT models.",
]

PROFILE_LISTS = ("conditions", "allergies", "current_meds")


def split_list(text, limit=30):
    """Names typed as 'a, b' or one per line, without blanks or repeats (case-insensitive)."""
    seen, out = set(), []
    for part in re.split(r"[,;\n]+", text or ""):
        name = " ".join(part.split())[:80]
        if name and name.lower() not in seen:
            seen.add(name.lower())
            out.append(name)
    return out[:limit]


def tri(value):
    """Yes/No/Unknown choice from the sidebar as True/False/None."""
    return {"Yes": True, "No": False}.get(value)


def profile_dict(state):
    """The profile as the API takes it. state is a mapping of the sidebar's values."""
    out = {name: split_list(state.get(name, "")) for name in PROFILE_LISTS}
    age = state.get("age_group")
    sex = state.get("sex")
    out["age_group"] = age if age in ("pediatric", "adult", "geriatric") else None
    out["sex"] = sex if sex in ("female", "male") else None
    out["pregnancy"] = tri(state.get("pregnancy"))
    out["lactation"] = tri(state.get("lactation"))
    out["renal_status"] = "impaired" if state.get("renal") else None
    out["hepatic_status"] = "impaired" if state.get("hepatic") else None
    return out


def profile_is_empty(profile):
    return not any(profile.get(k) for k in profile)


def export_profile(state):
    """JSON text of the profile only: no messages, no answers."""
    return json.dumps(profile_dict(state), indent=2, ensure_ascii=False)


def badge(verdict):
    label, symbol, color, bg, border = BADGES.get(verdict, BADGES["UNABLE_TO_ASSESS"])
    return {"label": label, "symbol": symbol, "color": color, "bg": bg, "border": border}


def esc(text):
    return html.escape(str(text if text is not None else ""), quote=True)


def badge_html(verdict):
    b = badge(verdict)
    style = f"color:{b['color']};background:{b['bg']};border:3px solid {b['border']}"
    return (f'<div class="ma-badge" role="status" style="{style}">'
            f'<span aria-hidden="true">{b["symbol"]}</span> {esc(b["label"])}</div>')  # fmt: skip


def head_html(verdict, headline=""):
    """The badge with the headline beside it (below it on a narrow screen)."""
    text = f'<div class="ma-headline">{esc(headline)}</div>' if headline else ""
    return f'<div class="ma-head">{badge_html(verdict)}{text}</div>'


def note_html(text):
    return f'<div class="ma-note">{esc(text)}</div>'


def group_html(severity, n):
    return f'<div class="ma-group">{esc(SEVERITY_TITLE.get(severity, severity))} ({n})</div>'


def group_flags(flags):
    """[(severity, [flag, ...])] worst first, skipping severities with no flag."""
    out = []
    for sev in SEVERITY_ORDER:
        rows = [f for f in flags if f.get("severity") == sev]
        if rows:
            out.append((sev, rows))
    return out


def flag_title(flag):
    kind = FLAG_TYPE.get(flag.get("type"), flag.get("type", ""))
    what = " + ".join(flag.get("drugs") or [])
    if flag.get("condition"):
        what += f" and {flag['condition']}"
    return f"{flag.get('id', '')} · {kind}: {what}".strip(" ·")


def section_title(section):
    """'Contraindications', 'Warnings and precautions' and so on, from a label section code."""
    code = (section or "").strip()
    return SECTION_TITLE.get(code.upper(), code.replace("_", " ").capitalize())


def evidence_view(ev):
    """One evidence item as display fields. The quote is shown exactly as stored."""
    return {
        "source": SOURCE_NAME.get(ev.get("source"), ev.get("source") or ""),
        "section": section_title(ev.get("section")),
        "quote": ev.get("quote"),
        "record": ev.get("record"),
        "url": ev.get("url"),
        "updated": ev.get("source_updated"),
        "retrieved": ev.get("retrieved_at"),
    }


def evidence_line_html(ev):
    """Source, section, dates and link of one evidence item on one line."""
    e = evidence_view(ev)
    parts = [f"<strong>{esc(e['source'])}</strong>"]
    if e["section"]:
        parts.append(esc(e["section"]))
    if e["updated"]:
        parts.append(f"source updated {esc(e['updated'])}")
    if e["retrieved"]:
        parts.append(f"retrieved {esc(e['retrieved'])}")
    if str(e["url"] or "").startswith(("https://", "http://")):
        parts.append(f'<a href="{esc(e["url"])}" target="_blank" rel="noopener noreferrer">'
                     "open the source</a>")  # fmt: skip
    return '<div class="ma-src">' + " · ".join(parts) + "</div>"


def evidence_label(flag):
    """Title of the closed section with a flag's quotes: 'Sources: FDA drug label, 2 quotes'."""
    names, quotes = [], 0
    for ev in flag.get("evidence") or []:
        name = SOURCE_NAME.get(ev.get("source"), ev.get("source") or "source")
        if name not in names:
            names.append(name)
        quotes += bool(ev.get("quote"))
    if not names:
        return "Sources"
    tail = f", {quotes} quote" + ("s" if quotes > 1 else "") if quotes else ""
    return "Sources: " + " and ".join(names) + tail


def confidence_text(flag):
    text = f"Confidence: {str(flag.get('confidence') or 'not given').lower()}."
    if flag.get("agreement"):
        text += f" Match: {flag['agreement'].replace('_', ' ')}."
    return text


def quote_html(text):
    return f'<blockquote class="ma-quote">{esc(text)}</blockquote>'


def text_html(text):
    return f'<div class="ma-text">{esc(text)}</div>'


def explanation_note(resp):
    if resp.get("explanation_source") == "llm":
        model = (resp.get("data_versions") or {}).get("llm", "a local model")
        return f"Wording written by {model} and checked against the flags and quotes."
    return "Wording from a fixed template built from the flags."


def explanation_mode(resp):
    """How to show the explanation: "show" when it adds to the page, "fold" when it repeats the
    flags (the template), "" when it only repeats the headline or the incomplete reasons."""
    text = (resp.get("explanation") or "").strip()
    if not text:
        return ""
    if resp.get("explanation_source") == "llm":
        return "show"
    if resp.get("flags"):
        return "fold"
    reasons = resp.get("incomplete_reasons") or []
    repeats = {(resp.get("headline") or "").strip(), "Not complete: " + "; ".join(reasons) + "."}
    return "" if text in repeats else "show"


def checked_title(resp):
    n_in, n_out = len(resp.get("checked") or []), len(resp.get("not_checked") or [])
    return f"What was checked ({n_in}) and what was not ({n_out})"


def clarifications(resp):
    """Questions to show when something was not recognised, without repeats."""
    seen, out = set(), []
    for q in resp.get("questions") or []:
        if q and q not in seen:
            seen.add(q)
            out.append(q)
    return out


def footer_lines(version):
    """Sources, snapshot dates and the model, from the /version answer (or {} if unknown)."""
    dv = (version or {}).get("data_versions") or {}
    model = (version or {}).get("model")
    lines = [
        f"FDA label snapshot: {dv.get('labels', 'unknown')}. "
        f"DDInter snapshot: {dv.get('ddinter', 'unknown')}.",
        f"Answer wording: {model if model else 'deterministic (no language model)'}.",
    ]
    return lines + STATEMENTS


def api_error_text(err):
    return (f"The MedAssist service did not answer ({err}). "
            "Start it with `make serve` in another terminal, then try again.")  # fmt: skip


def injury_answers(choices):
    """{sign id: yes|no|not_sure} from the radio labels, leaving out "Not answered"."""
    return {k: INJURY_CHOICES[v] for k, v in choices.items() if INJURY_CHOICES.get(v)}


def injury_reasons(resp):
    """The signs that set the level, each with how it was answered and its quotes."""
    by_id = {s["id"]: s for s in resp.get("signs") or []}
    out = []
    for sign_id in resp.get("reasons") or []:
        s = by_id.get(sign_id)
        if not s:
            continue
        if s.get("answered_from") == "message":
            how = f'from your message: "{s.get("message_words") or ""}"'
        else:
            how = f"your answer: {ANSWER_TEXT.get(s.get('answer'), '')}"
        out.append({"question": s["question"], "how": how, "quotes": s.get("quotes") or [],
                    "photo_note": s.get("photo_note")})  # fmt: skip
    return out


def injury_open(resp):
    """Unanswered questions, with any photo note, in table order."""
    by_id = {s["id"]: s for s in resp.get("signs") or []}
    return [(by_id[i]["question"], by_id[i].get("photo_note"))
            for i in resp.get("open_questions") or [] if i in by_id]  # fmt: skip


def injury_notes_on_no(resp):
    """Photo notes on questions answered no (the photo pointed somewhere else)."""
    return [(s["question"], s["photo_note"]) for s in resp.get("signs") or []
            if s.get("answer") == "no" and s.get("photo_note")]  # fmt: skip


def quote_source(q):
    """'NHS website, under "heading"' for a quote shown in the injury result."""
    head = f', under "{q["heading"]}"' if q.get("heading") else ""
    return f"{q.get('source', '')}{head}"


def injury_headline(resp):
    """The headline of an injury result, or "" when it only repeats the badge."""
    headline = (resp.get("headline") or "").strip()
    label = badge(resp.get("level", "UNABLE_TO_ASSESS"))["label"]
    return "" if headline.rstrip(".").lower() == label.lower() else headline


def gap_notes(resp):
    """For 'no concern found': the not-checked items about drug classes, to show above the lists."""
    if resp.get("verdict") != "NO_CONCERN_FOUND":
        return []
    return [x for x in resp.get("not_checked") or [] if "class" in x.lower()]


def prepare_photo(data):
    """The photo as the service would send it to the model: a JPEG of at most 768 pixels a side,
    without metadata such as the location. Raises PhotoError with a message to show."""
    return prepare(data)


def photo_for_injury(resp):
    """Whether a photo sent with a chat message goes to the injury check, given the answer to the
    message (None when only a photo was sent). Yes for a wound message or a message that names no
    medicine; never for an emergency or a question about medicines."""
    if resp is None:
        return True
    if resp.get("verdict") == "EMERGENCY":
        return False
    if resp.get("injury"):
        return True
    return not resp.get("recognized_drugs") and resp.get("message") == MESSAGES["no_drug"]


def with_injury(resp, injury):
    """The chat answer that shows an injury result checked with the photo."""
    if resp and resp.get("injury"):
        return resp | {"injury": injury}
    return {"request_id": injury.get("request_id", ""), "intent": "INJURY",
            "verdict": "UNABLE_TO_ASSESS", "headline": PHOTO_HEADLINE, "notices": [],
            "injury": injury}  # fmt: skip
