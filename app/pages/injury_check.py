"""Injury check page: warning-sign questions for a cut or graze, with an optional photo.

The questions come from the API. The answers and the photo live in this browser tab only.
"""

import streamlit as st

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

numbers = " or ".join(info["emergency_numbers"])
st.markdown(f'<div class="ma-emergency">If you cannot stop the bleeding, or blood spurts from '
            f"the wound, call {view.esc(numbers)} now.</div>", unsafe_allow_html=True)  # fmt: skip
st.caption(info["crisis_line"])

with st.form("injury"):
    message = st.text_area("Describe the wound (optional)", key="injury_message", max_chars=4000,
                           help="For example: a cut on my finger from a kitchen knife")  # fmt: skip
    st.markdown("**Warning signs**")
    st.caption("Answer what you can. Not sure counts like yes, so that a sign is not missed.")
    choices = {}
    for sign in info["signs"]:
        choices[sign["id"]] = st.radio(sign["question"], list(view.INJURY_CHOICES),
                                       horizontal=True, key=f"sign_{sign['id']}")  # fmt: skip
    upload = None
    if info.get("photo", {}).get("model"):
        upload = st.file_uploader("Add a photo of the wound", type=["jpg", "jpeg", "png"],
                                  key="injury_photo")  # fmt: skip
        st.caption(view.PHOTO_NOTE)
    else:
        st.caption("Photos are turned off on this service.")
    go = st.form_submit_button("Check")

if go:
    answers = view.injury_answers(choices)
    photo = upload.getvalue() if upload is not None else None
    with st.spinner("Checking" + (" the answers and the photo (this can take a minute)..."
                                  if photo else " the answers...")):  # fmt: skip
        try:
            st.session_state["injury_result"] = ApiClient().injury(message.strip(), answers, photo)
        except UiError as err:
            st.session_state["injury_result"] = None
            st.error(f"The check was refused: {err}" if err.status else view.api_error_text(err))
    del photo


def clear():
    for key in [k for k in st.session_state if k.startswith(("sign_", "injury_"))]:
        del st.session_state[key]


result = st.session_state.get("injury_result")
if result:
    st.divider()
    render_injury(result)
    st.button("Clear answers and photo", key="injury_clear", on_click=clear)
