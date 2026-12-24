"""MedAssist interface. It talks to the API; the profile and the chat live in this browser
session only and are gone when the tab closes or "Clear all" is pressed."""

import streamlit as st

from medassist.safety.disclaimers import DISCLAIMERS
from medassist.ui import view
from medassist.ui.client import ApiClient, UiError
from medassist.ui.injury_render import render_injury

st.set_page_config(page_title="MedAssist", page_icon=None, layout="wide")
st.markdown(view.CSS, unsafe_allow_html=True)

PROFILE_KEYS = {
    "p_conditions": "", "p_allergies": "", "p_current_meds": "", "p_age": "Unknown",
    "p_sex": "Unknown", "p_pregnancy": "Unknown", "p_lactation": "Unknown",
    "p_renal": False, "p_hepatic": False,
}  # fmt: skip
for key, default in PROFILE_KEYS.items():
    st.session_state.setdefault(key, default)
st.session_state.setdefault("history", [])
st.session_state.setdefault("feedback_sent", set())
st.session_state.setdefault("pending", None)


def api():
    return ApiClient()


def clear_all():
    for key, default in PROFILE_KEYS.items():
        st.session_state[key] = default
    clear_chat()


def clear_chat():
    st.session_state["history"] = []
    st.session_state["feedback_sent"] = set()
    st.session_state["pending"] = None


def sidebar_state():
    s = st.session_state
    return {
        "conditions": s["p_conditions"], "allergies": s["p_allergies"],
        "current_meds": s["p_current_meds"],
        "age_group": {"Child": "pediatric", "Adult": "adult", "65 or older": "geriatric"}.get(
            s["p_age"]),
        "sex": {"Female": "female", "Male": "male"}.get(s["p_sex"]),
        "pregnancy": s["p_pregnancy"], "lactation": s["p_lactation"],
        "renal": s["p_renal"], "hepatic": s["p_hepatic"],
    }  # fmt: skip


def banner():
    st.markdown(f'<div class="ma-banner" role="note"><strong>Not medical advice.</strong> '
                f"{view.esc(view.BANNER)}</div>", unsafe_allow_html=True)  # fmt: skip


def render_emergency(resp):
    banner()
    st.markdown(view.badge_html("EMERGENCY"), unsafe_allow_html=True)
    st.markdown(f'<div class="ma-emergency">{view.text_html(resp.get("message") or "")}</div>',
                unsafe_allow_html=True)  # fmt: skip
    st.button("I understand, start over", on_click=clear_chat, key="emergency_reset")


def render_evidence(ev):
    e = view.evidence_view(ev)
    head = f"**{e['source']}**" + (f", section: {e['section']}" if e["section"] else "")
    st.markdown(head)
    if e["quote"]:
        st.markdown(view.quote_html(e["quote"]), unsafe_allow_html=True)
    elif e["record"]:
        st.markdown(view.text_html(e["record"]), unsafe_allow_html=True)
    meta = []
    if e["updated"]:
        meta.append(f"source updated {e['updated']}")
    if e["retrieved"]:
        meta.append(f"retrieved {e['retrieved']}")
    if meta:
        st.caption(", ".join(meta))
    if e["url"]:
        st.markdown(f"[Open the source]({e['url']})")


def render_flag(flag):
    with st.expander(view.flag_title(flag), expanded=flag.get("severity") == "SERIOUS"):
        st.markdown(view.text_html(flag.get("why_flagged", "")), unsafe_allow_html=True)
        st.caption(f"Confidence: {flag.get('confidence', '')}. "
                   f"Agreement of sources: {flag.get('agreement') or 'n/a'}")  # fmt: skip
        for ev in flag.get("evidence") or []:
            render_evidence(ev)
        for note in flag.get("notes") or []:
            st.caption(f"Note: {note}")
        st.markdown(f"**Suggested action:** {view.esc(flag.get('suggested_action', ''))}",
                    unsafe_allow_html=True)  # fmt: skip


def render_understood(resp):
    drugs = resp.get("recognized_drugs") or []
    lines = [f"{view.esc(d['input'])} read as {view.esc(d['ingredient'])} ({d['match']})"
             for d in drugs]  # fmt: skip
    prof = resp.get("profile_used") or {}
    for name in ("conditions", "allergies"):
        for item in prof.get(name) or []:
            label = item if isinstance(item, str) else item.get("name", item.get("set_key", ""))
            lines.append(f"{name[:-1]}: {view.esc(label)}")
    for name in ("age_group", "pregnancy", "lactation", "renal", "hepatic"):
        if prof.get(name):
            shown = "yes" if prof[name] is True else prof[name]
            lines.append(f"{name.replace('_', ' ')}: {view.esc(shown)}")
    lines += [f"left out: {view.esc(x)}" for x in resp.get("left_out") or []]
    if lines:
        with st.expander("What I understood from your message and profile"):
            st.markdown("\n".join(f"- {x}" for x in lines), unsafe_allow_html=True)


def render_injury_reply(resp, index, message):
    """A message about a wound: the injury check on the message, and a way to answer more."""
    st.markdown(view.esc(resp.get("headline", "")), unsafe_allow_html=True)
    for note in resp.get("notices") or []:
        st.info(note)
    render_injury(resp["injury"])
    if st.button("Answer the questions or add a photo", key=f"to_injury_{index}"):
        st.session_state["injury_message"] = message
        st.session_state.pop("injury_result", None)
        st.switch_page("pages/injury_check.py")


def render_response(resp, index, message=""):
    if resp.get("injury"):
        render_injury_reply(resp, index, message)
        return
    st.markdown(view.badge_html(resp["verdict"]), unsafe_allow_html=True)
    st.markdown(f"**{view.esc(resp.get('headline', ''))}**", unsafe_allow_html=True)
    for gap in view.gap_notes(resp):
        st.warning(f"Not checked: {gap}")
    for note in resp.get("notices") or []:
        st.info(note)
    for q in view.clarifications(resp):
        st.warning(f"Question: {q}")
    if resp.get("incomplete_reasons"):
        st.markdown("**Why this is incomplete**")
        st.markdown("\n".join(f"- {view.esc(x)}" for x in resp["incomplete_reasons"]),
                    unsafe_allow_html=True)  # fmt: skip
    for sev, flags in view.group_flags(resp.get("flags") or []):
        st.markdown(f"#### {view.SEVERITY_TITLE[sev]} ({len(flags)})")
        for flag in flags:
            render_flag(flag)
    if resp.get("explanation"):
        st.markdown("**Explanation**")
        st.markdown(view.text_html(resp["explanation"]), unsafe_allow_html=True)
        st.caption(view.explanation_note(resp))
    left, right = st.columns(2)
    with left:
        st.markdown("**What was checked**")
        st.markdown("\n".join(f"- {view.esc(x)}" for x in resp.get("checked") or ["nothing"]),
                    unsafe_allow_html=True)  # fmt: skip
    with right:
        st.markdown("**What was not checked**")
        st.markdown("\n".join(f"- {view.esc(x)}" for x in resp.get("not_checked") or ["-"]),
                    unsafe_allow_html=True)  # fmt: skip
    if resp.get("reported_events"):
        with st.expander("Reported events (FAERS, not part of the verdict)"):
            for line in resp["reported_events"]:
                st.markdown(view.text_html(line), unsafe_allow_html=True)
    render_understood(resp)
    st.caption(DISCLAIMERS.get(resp.get("disclaimer_id"), DISCLAIMERS["standard_v1"]))
    rid = resp.get("request_id", "")
    if rid in st.session_state["feedback_sent"]:
        st.caption("Thanks, your rating was saved (no message text is stored with it).")
    else:
        c1, c2, _ = st.columns([1, 1, 4])
        for col, rating, text in ((c1, "up", "Helpful"), (c2, "down", "Not helpful")):
            if col.button(text, key=f"fb_{rating}_{index}"):
                try:
                    api().feedback(rid, rating)
                    st.session_state["feedback_sent"].add(rid)
                    st.rerun()
                except UiError as err:
                    st.error(view.api_error_text(err))


def ask(message):
    try:
        resp = api().check(message.strip(), view.profile_dict(sidebar_state()))
        item = {"message": message, "resp": resp}
    except UiError as err:
        item = {"message": message, "error": view.api_error_text(err)}
    st.session_state["history"].append(item)


# ---------------------------------------------------------------------------------------
if st.session_state["pending"]:
    text, st.session_state["pending"] = st.session_state["pending"], None
    with st.spinner("Checking the label and interaction data..."):
        ask(text)

last = next((h for h in reversed(st.session_state["history"]) if "resp" in h), None)
if last and last["resp"]["verdict"] == "EMERGENCY" and st.session_state["history"][-1] is last:
    render_emergency(last["resp"])
    st.stop()

with st.sidebar:
    st.header("Your profile")
    st.caption("Kept in this browser tab only. Names can be typed with commas or on new lines.")
    st.text_area("Conditions", key="p_conditions", height=80,
                 help="For example: asthma, chronic kidney disease")  # fmt: skip
    st.text_area("Allergies", key="p_allergies", height=70, help="For example: penicillin")
    st.text_area("Current medicines", key="p_current_meds", height=80,
                 help="For example: warfarin, lisinopril")  # fmt: skip
    st.selectbox("Age group", ["Unknown", "Child", "Adult", "65 or older"], key="p_age")
    st.selectbox("Sex", ["Unknown", "Female", "Male"], key="p_sex")
    st.selectbox("Pregnant", ["Unknown", "Yes", "No"], key="p_pregnancy")
    st.selectbox("Breastfeeding", ["Unknown", "Yes", "No"], key="p_lactation")
    st.checkbox("Reduced kidney function", key="p_renal")
    st.checkbox("Reduced liver function", key="p_hepatic")
    st.button("Clear all", on_click=clear_all, key="clear_all")
    st.download_button("Export profile (JSON)", view.export_profile(sidebar_state()),
                       file_name="medassist_profile.json", mime="application/json",
                       key="export")  # fmt: skip
    st.caption("The export holds the profile only, not your messages or the answers.")

banner()
st.title("MedAssist")
st.write("Ask about a medicine, a combination, or a medicine with your health history. "
         "Every flag shows the text it comes from. For a cut or graze, describe it or open the "
         "Injury check page.")  # fmt: skip

with st.expander("Example questions"):
    for n, example in enumerate(view.EXAMPLES + view.INJURY_EXAMPLES):
        if st.button(example, key=f"example_{n}"):
            st.session_state["pending"] = example
            st.rerun()

for i, item in enumerate(st.session_state["history"]):
    with st.chat_message("user"):
        st.markdown(view.text_html(item["message"]), unsafe_allow_html=True)
    with st.chat_message("assistant"):
        if "error" in item:
            st.error(item["error"])
        else:
            render_response(item["resp"], i, item["message"])

message = st.chat_input("Type your question", max_chars=4000)
if message and message.strip():
    st.session_state["pending"] = message
    st.rerun()

st.divider()
if "version" not in st.session_state:
    try:
        st.session_state["version"] = api().version()
    except UiError:
        st.session_state["version"] = {}
for line in view.footer_lines(st.session_state["version"]):
    st.caption(line)
