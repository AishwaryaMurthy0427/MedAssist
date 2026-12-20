"""Report triage page for professionals. Not for patients: it ranks incoming reports.

Start the API with MEDASSIST_PROFESSIONAL=1 to turn the endpoint on.
"""

import streamlit as st

from medassist.ui.client import ApiClient, UiError

st.set_page_config(page_title="Report triage (professional)", layout="centered")
st.title("Report triage")
st.warning(
    "For pharmacovigilance staff. This ranks an incoming report by how often similar past "
    "reports recorded death, a life-threatening event or hospitalisation. It is not a risk "
    "for any person, it is not advice for patients, and it does not show that a drug caused "
    "anything."
)

with st.form("report"):
    a, b, c = st.columns(3)
    age = a.number_input("Age (years)", 0.0, 125.0, 60.0)
    sex = b.selectbox("Sex", ["F", "M", "unknown"])
    weight = c.number_input("Weight (kg)", 0.0, 500.0, 70.0)
    ingredient = st.text_input("Primary suspect drug")
    indication = st.text_input("Indication (as reported)")
    route = st.text_input("Route (for example Oral)")
    n_suspect = st.number_input("Suspect or interacting drugs", 1, 100, 1)
    n_conc = st.number_input("Concomitant drugs", 0, 200, 0)
    go = st.form_submit_button("Score report")

if go:
    report = {
        "age_years": age, "sex": sex, "weight_kg": weight, "n_suspect": int(n_suspect),
        "n_concomitant": int(n_conc), "ps_ingredient": ingredient or None,
        "ps_indication": indication.strip().lower() or None, "ps_route": route.strip() or None,
    }  # fmt: skip
    try:
        out = ApiClient().triage(report)
        st.metric("Report priority score", f"{out['report_priority']:.1%}")
        st.caption(out["meaning"])
    except UiError as err:
        st.error(f"The triage endpoint did not answer: {err}")
