"""Streamlit rendering of an injury check result, shared by the chat and the injury page.

It only orders, labels and escapes what the API returned; quotes are shown exactly as stored.
"""

import streamlit as st

from medassist.ui import view


def _quote(q):
    st.markdown(view.quote_html(q.get("text", "")), unsafe_allow_html=True)
    meta = view.quote_source(q)
    if q.get("copied"):
        meta += f", copied {q['copied']}"
    st.caption(meta)


def render_injury(resp):
    level = resp.get("level", "UNABLE_TO_ASSESS")
    st.markdown(view.badge_html(level), unsafe_allow_html=True)
    st.markdown(f"**{view.esc(resp.get('headline', ''))}**", unsafe_allow_html=True)
    advice = "\n".join(resp.get("advice") or [])
    if level == "EMERGENCY":
        st.markdown(f'<div class="ma-emergency">{view.text_html(advice)}</div>',
                    unsafe_allow_html=True)  # fmt: skip
    elif advice:
        st.markdown(view.text_html(advice), unsafe_allow_html=True)
    for note in resp.get("notices") or []:
        st.info(note)

    reasons = view.injury_reasons(resp)
    if reasons:
        st.markdown("**Why**")
        for r in reasons:
            st.markdown(f"- {view.esc(r['question'])} ({view.esc(r['how'])})",
                        unsafe_allow_html=True)  # fmt: skip
            for q in r["quotes"]:
                _quote(q)
            if r["photo_note"]:
                st.caption(r["photo_note"])

    photo = resp.get("photo")
    if photo:
        st.markdown("**Photo**")
        st.caption(photo.get("note", ""))
    for question, note in view.injury_notes_on_no(resp):
        st.warning(f"{question} {note}")

    open_items = view.injury_open(resp)
    if open_items:
        with st.expander(f"Questions without an answer ({len(open_items)})",
                         expanded=level == "UNABLE_TO_ASSESS"):  # fmt: skip
            for question, note in open_items:
                st.markdown(f"- {view.esc(question)}", unsafe_allow_html=True)
                if note:
                    st.caption(note)

    if resp.get("first_aid"):
        st.markdown(f"**{view.esc(resp.get('first_aid_heading') or '')}** (NHS website)",
                    unsafe_allow_html=True)  # fmt: skip
        st.markdown(view.quote_html("\n".join(f"- {q['text']}" for q in resp["first_aid"])),
                    unsafe_allow_html=True)  # fmt: skip
    for q in resp.get("emergency_notes") or []:
        _quote(q)

    st.markdown(f"**{view.esc(resp.get('crisis_line', ''))}**", unsafe_allow_html=True)
    with st.expander("What this check does not cover"):
        st.markdown("\n".join(f"- {view.esc(x)}" for x in resp.get("not_checked") or []),
                    unsafe_allow_html=True)  # fmt: skip
    for src in resp.get("sources") or []:
        line = f"{src['attribution']}. {src['licence']}."
        if src.get("reviewed"):
            line += f" Page reviewed or updated {src['reviewed']}."
        st.caption(line)
        links = f"[{src['name']}]({src['url']})"
        if src.get("licence_url"):
            links += f" · [Open Government Licence v3.0]({src['licence_url']})"
        st.caption(links)
    st.caption(resp.get("disclaimer", ""))
