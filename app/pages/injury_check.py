"""Injury check page: warning-sign questions for a cut or graze, with an optional photo.

The questions come from the API. The answers, the description and a resized copy of the photo
live in this browser tab only.
"""

import streamlit as st

from medassist.injury.photo import PhotoError
from medassist.ui import view
from medassist.ui.client import ApiClient, UiError
from medassist.ui.injury_render import render_injury

st.set_page_config(page_title="Injury check", page_icon=None, layout="centered")
st.markdown(view.CSS, unsafe_allow_html=True)
st.markdown(f'<div class="ma-banner" role="note"><strong>Not medical advice.</strong> '
            f"{view.esc(view.BANNER)}</div>", unsafe_allow_html=True)  # fmt: skip
st.title("Injury check")
st.write(view.INJURY_INTRO)

try:
    if "injury_questions" not in st.session_state:
        st.session_state["injury_questions"] = ApiClient().injury_questions()
    info = st.session_state["injury_questions"]
except UiError as err:
    st.error(view.api_error_text(err))
    st.stop()
photos = (info.get("photo") or {}).get("model")


def take_message():
    """The message box was sent: keep its text and photo for this and later checks."""
    sent = st.session_state.get("injury_input")
    if not sent:
        return
    text = sent if isinstance(sent, str) else sent.text
    if text and text.strip():
        st.session_state["injury_text"] = text.strip()
    files = [] if isinstance(sent, str) else sent.files
    if files:
        try:
            jpeg = view.prepare_photo(files[0].getvalue())
            st.session_state["injury_photo"] = {"jpeg": jpeg, "name": files[0].name}
            st.session_state.pop("injury_photo_error", None)
        except PhotoError as err:
            st.session_state["injury_photo_error"] = f"The photo could not be used: {err}."
            return
    st.session_state["injury_go"] = True


def drop_attachments():
    for key in ("injury_text", "injury_photo", "injury_photo_error"):
        st.session_state.pop(key, None)


def clear():
    for key in [k for k in st.session_state if k.startswith(("sign_", "injury_"))]:
        del st.session_state[key]


numbers = " or ".join(info["emergency_numbers"])
st.markdown(f'<div class="ma-emergency">If you cannot stop the bleeding, or blood spurts from '
            f"the wound, call {view.esc(numbers)} now.</div>", unsafe_allow_html=True)  # fmt: skip
st.caption(info["crisis_line"])

st.markdown("**Warning signs**")
st.caption("Answer what you can. Not sure counts like yes, so that a sign is not missed.")
choices = {}
for sign in info["signs"]:
    choices[sign["id"]] = st.radio(sign["question"], list(view.INJURY_CHOICES),
                                   horizontal=True, key=f"sign_{sign['id']}")  # fmt: skip

text = st.session_state.get("injury_text")
photo = st.session_state.get("injury_photo")
if text or photo:
    with st.container(border=True):
        st.markdown("**Sent with your answers**")
        if text:
            st.markdown(view.text_html(text), unsafe_allow_html=True)
        if photo:
            st.image(photo["jpeg"], width=160, caption=photo["name"])
        st.button("Remove the description and photo", key="injury_drop",
                  on_click=drop_attachments)  # fmt: skip
if st.session_state.get("injury_photo_error"):
    st.error(st.session_state["injury_photo_error"])
go = st.button("Check", type="primary", key="injury_check")
st.caption(view.PHOTO_NOTE if photos else view.NO_PHOTO_NOTE)

if photos:
    st.chat_input(view.INJURY_PLACEHOLDER, key="injury_input", max_chars=4000, accept_file=True,
                  file_type=view.PHOTO_TYPES, max_upload_size=info["photo"].get("max_mb"),
                  on_submit=take_message)  # fmt: skip
else:
    st.chat_input("Describe the wound, then send", key="injury_input", max_chars=4000,
                  on_submit=take_message)  # fmt: skip

sent = st.session_state.pop("injury_go", False)
if go or sent:
    answers = view.injury_answers(choices)
    jpeg = photo["jpeg"] if photo else None
    with st.spinner("Checking" + (" the answers and the photo (this can take a minute)..."
                                  if jpeg else " the answers...")):  # fmt: skip
        try:
            st.session_state["injury_result"] = ApiClient().injury(text or "", answers, jpeg)
        except UiError as err:
            st.session_state["injury_result"] = None
            st.error(f"The check was refused: {err}" if err.status else view.api_error_text(err))

result = st.session_state.get("injury_result")
if result:
    st.divider()
    render_injury(result)
    st.button("Clear answers, description and photo", key="injury_clear", on_click=clear)
