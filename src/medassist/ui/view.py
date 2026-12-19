"""What the interface shows, as plain functions with no Streamlit in them (so they can be tested).

The response comes from the API as a dict. Nothing here changes a verdict or a flag; it only
orders, labels and escapes what the API returned.
"""

import html
import json
import re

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

# label, symbol, text colour, background, border. The symbol and the label carry the meaning;
# the colours only support them. No verdict uses green, so nothing looks like an all-clear.
BADGES = {
    "EMERGENCY": ("Emergency", "■", "#ffffff", "#8a1010", "#5c0a0a"),
    "SERIOUS_CONCERN": ("Serious concern", "✖", "#6b0a0a", "#fde8e8", "#b42318"),
    "CAUTION": ("Caution", "▲", "#4d2f00", "#fff0d1", "#b25e09"),
    "POSSIBLE_CONCERN": ("Possible concern", "◆", "#4a3d00", "#fff8d6", "#8a6d00"),
    "NO_CONCERN_FOUND": ("No specific concern found", "●", "#10294d", "#e8eef7", "#2b5da6"),
    "UNABLE_TO_ASSESS": ("Could not assess", "?", "#1f2a30", "#eceff1", "#546e7a"),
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

BANNER = (
    "MedAssist is an information tool, not medical advice. It does not diagnose, prescribe or "
    "change doses, and it is not a medical device. Talk to a pharmacist or prescriber before "
    "starting, stopping or changing any medicine."
)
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
    return f"{flag.get('id', '')}  {kind}: {what}".strip()


def evidence_view(ev):
    """One evidence item as display fields. The quote is shown exactly as stored."""
    return {
        "source": SOURCE_NAME.get(ev.get("source"), ev.get("source") or ""),
        "section": (ev.get("section") or "").replace("_", " "),
        "quote": ev.get("quote"),
        "record": ev.get("record"),
        "url": ev.get("url"),
        "updated": ev.get("source_updated"),
        "retrieved": ev.get("retrieved_at"),
    }


def quote_html(text):
    return f'<blockquote class="ma-quote">{esc(text)}</blockquote>'


def text_html(text):
    return f'<div class="ma-text">{esc(text)}</div>'


def explanation_note(resp):
    if resp.get("explanation_source") == "llm":
        model = (resp.get("data_versions") or {}).get("llm", "a local model")
        return f"Wording written by {model} and checked against the flags and quotes."
    return "Wording from a fixed template built from the flags."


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


def gap_notes(resp):
    """For 'no concern found': the not-checked items about drug classes, to show above the lists."""
    if resp.get("verdict") != "NO_CONCERN_FOUND":
        return []
    return [x for x in resp.get("not_checked") or [] if "class" in x.lower()]
