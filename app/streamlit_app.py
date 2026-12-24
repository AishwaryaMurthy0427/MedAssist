"""MedAssist interface. It talks to the API; the profile and the chat live in this browser
session only and are gone when the tab closes or "Clear all" is pressed."""

import streamlit as st

from medassist.injury.photo import PhotoError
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


def photo_info():
    """The service's photo settings ({} when photos are off or the service is down)."""
    if "injury_questions" not in st.session_state:
        try:
            st.session_state["injury_questions"] = api().injury_questions()
        except UiError:
            return {}
    info = st.session_state["injury_questions"].get("photo") or {}
    return info if info.get("model") else {}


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
    st.markdown(view.evidence_line_html(ev), unsafe_allow_html=True)
    e = view.evidence_view(ev)
    if e["quote"]:
        st.markdown(view.quote_html(e["quote"]), unsafe_allow_html=True)
    elif e["record"]:
        st.markdown(view.text_html(e["record"]), unsafe_allow_html=True)


def render_flag(flag):
    with st.container(border=True):
        st.markdown(f"**{view.esc(view.flag_title(flag))}**", unsafe_allow_html=True)
        st.markdown(view.text_html(flag.get("why_flagged", "")), unsafe_allow_html=True)
        st.markdown(f"**Suggested action:** {view.esc(flag.get('suggested_action', ''))}",
                    unsafe_allow_html=True)  # fmt: skip
        if flag.get("notes"):
            st.caption(" ".join(f"Note: {n}" for n in flag["notes"]))
        with st.expander(view.evidence_label(flag)):
            st.caption(view.confidence_text(flag))
            for ev in flag.get("evidence") or []:
                render_evidence(ev)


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


def render_incomplete(resp):
    reasons = resp.get("incomplete_reasons") or []
    if not reasons:
        return
    if resp.get("verdict") == "UNABLE_TO_ASSESS":
        st.markdown("**Why this is incomplete**")
        st.markdown("\n".join(f"- {view.esc(x)}" for x in reasons), unsafe_allow_html=True)
    else:
        st.markdown(view.note_html("Not complete: " + "; ".join(reasons) + "."),
                    unsafe_allow_html=True)  # fmt: skip


def render_details(resp, mode):
    """The parts that are read on demand, each in a closed section."""
    if mode == "fold":
        with st.expander("Explanation"):
            st.markdown(view.text_html(resp["explanation"]), unsafe_allow_html=True)
            st.caption(view.explanation_note(resp))
    with st.expander(view.checked_title(resp), expanded=resp["verdict"] == "NO_CONCERN_FOUND"):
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


def to_injury_page(item):
    """Open the injury page with this message and photo, and no earlier answers."""
    for key in [k for k in st.session_state if k.startswith("sign_")]:
        del st.session_state[key]
    st.session_state["injury_text"] = item.get("message", "")
    if item.get("photo"):
        st.session_state["injury_photo"] = {"jpeg": item["photo"], "name": "photo from the chat"}
    else:
        st.session_state.pop("injury_photo", None)
    st.session_state.pop("injury_result", None)
    st.switch_page("pages/injury_check.py")


def render_injury_reply(resp, index, item):
    """A message or photo about a wound: the injury check, and the page to answer the questions."""
    st.caption(resp.get("headline", ""))
    for note in resp.get("notices") or []:
        st.info(note)

    def button():
        if st.button("Answer the warning-sign questions", key=f"to_injury_{index}"):
            to_injury_page(item)

    render_injury(resp["injury"], action=button)


def render_response(resp, index, item):
    if resp.get("injury"):
        render_injury_reply(resp, index, item)
        return
    st.markdown(view.head_html(resp["verdict"], resp.get("headline", "")), unsafe_allow_html=True)
    mode = view.explanation_mode(resp)
    if mode == "show":
        st.markdown(view.text_html(resp["explanation"]), unsafe_allow_html=True)
        if resp.get("explanation_source") == "llm":
            st.caption(view.explanation_note(resp))
    for gap in view.gap_notes(resp):
        st.warning(f"Not checked: {gap}")
    for note in resp.get("notices") or []:
        st.info(note)
    for q in view.clarifications(resp):
        st.warning(f"Question: {q}")
    render_incomplete(resp)
    for sev, flags in view.group_flags(resp.get("flags") or []):
        st.markdown(view.group_html(sev, len(flags)), unsafe_allow_html=True)
        for flag in flags:
            render_flag(flag)
    render_details(resp, mode)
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


def ask(entry):
    """entry is the text of a message, or {"text": ..., "photo": raw bytes or None}.

    Only a resized copy of the photo is kept, for the chat and the injury page."""
    entry = {"text": entry} if isinstance(entry, str) else entry
    text = (entry.get("text") or "").strip()
    item = {"message": text}
    if entry.get("photo"):
        try:
            item["photo"] = view.prepare_photo(entry["photo"])
        except PhotoError as err:
            item["photo_error"] = f"The photo could not be used: {err}."
    photo = item.get("photo")
    if not text and not photo:
        st.session_state["history"].append(item)
        return
    try:
        resp = api().check(text, view.profile_dict(sidebar_state())) if text else None
        if photo and view.photo_for_injury(resp):
            resp = view.with_injury(resp, api().injury(text, {}, photo))
        elif photo and resp["verdict"] != "EMERGENCY":
            item["photo_note"] = view.PHOTO_SKIPPED
        item["resp"] = resp
    except UiError as err:
        refused = err.status and photo
        item["error"] = f"The check was refused: {err}" if refused else view.api_error_text(err)
    st.session_state["history"].append(item)


# ---------------------------------------------------------------------------------------
if st.session_state["pending"]:
    entry, st.session_state["pending"] = st.session_state["pending"], None
    has_photo = isinstance(entry, dict) and entry.get("photo")
    with st.spinner("Checking the message and the photo. The photo check can take a minute..."
                    if has_photo else "Checking the label and interaction data..."):  # fmt: skip
        ask(entry)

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

photos = photo_info()
banner()
st.title("MedAssist")
st.write("Ask about a medicine, a combination, or a medicine with your health history. "
         "Every flag shows the text it comes from.")  # fmt: skip
st.caption(view.PHOTO_HINT if photos else view.NO_PHOTO_HINT)

with st.expander("Example questions"):
    for n, example in enumerate(view.EXAMPLES + view.INJURY_EXAMPLES):
        if st.button(example, key=f"example_{n}"):
            st.session_state["pending"] = example
            st.rerun()

for i, item in enumerate(st.session_state["history"]):
    with st.chat_message("user"):
        if item.get("message"):
            st.markdown(view.text_html(item["message"]), unsafe_allow_html=True)
        if item.get("photo"):
            st.image(item["photo"], width=220, caption="Photo you attached")
    with st.chat_message("assistant"):
        if item.get("photo_error"):
            st.warning(item["photo_error"])
        if item.get("photo_note"):
            st.info(item["photo_note"])
        if "error" in item:
            st.error(item["error"])
        elif item.get("resp"):
            render_response(item["resp"], i, item)

if photos:
    sent = st.chat_input(view.CHAT_PLACEHOLDER, max_chars=4000, accept_file=True,
                         file_type=view.PHOTO_TYPES,
                         max_upload_size=photos.get("max_mb"))  # fmt: skip
    if sent and (sent.text.strip() or sent.files):
        photo = sent.files[0].getvalue() if sent.files else None
        st.session_state["pending"] = {"text": sent.text, "photo": photo}
        st.rerun()
else:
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
