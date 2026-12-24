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


def _source_line(src):
    """Attribution, licence statement, dates and links of one source page on one line."""
    line = f"{src['attribution']}. {src['licence']}."
    if src.get("reviewed"):
        line += f" Page reviewed or updated {src['reviewed']}."
    line += f" [{src['name']}]({src['url']})"
    if src.get("licence_url"):
        line += f" · [Open Government Licence v3.0]({src['licence_url']})"
    return line


def render_injury(resp, action=None):
    """action, when given, draws the next step (the chat's button) right after the questions."""
    level = resp.get("level", "UNABLE_TO_ASSESS")
    st.markdown(view.head_html(level, view.injury_headline(resp)), unsafe_allow_html=True)
    advice = " ".join(resp.get("advice") or [])
    if level == "EMERGENCY":
        st.markdown(f'<div class="ma-emergency">{view.text_html(advice)}</div>',
                    unsafe_allow_html=True)  # fmt: skip
    elif advice:
        st.markdown(view.text_html(advice), unsafe_allow_html=True)
    if resp.get("notices"):
        st.info("\n\n".join(resp["notices"]))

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
        st.markdown(view.note_html(f"Photo: {photo.get('note', '')}"), unsafe_allow_html=True)
    for question, note in view.injury_notes_on_no(resp):
        st.warning(f"{question} {note}")

    open_items = view.injury_open(resp)
    pointed = [(q, note) for q, note in open_items if note]
    if pointed:
        st.markdown("**Questions the photo pointed to**")
        for question, note in pointed:
            st.markdown(f"- {view.esc(question)}", unsafe_allow_html=True)
            st.caption(note)
    rest = [q for q, note in open_items if not note]
    if rest:
        title = "Other questions without an answer" if pointed else "Questions without an answer"
        with st.expander(f"{title} ({len(rest)})"):
            st.markdown("\n".join(f"- {view.esc(q)}" for q in rest), unsafe_allow_html=True)
    if action:
        action()

    if resp.get("first_aid"):
        st.markdown(f"**{view.esc(resp.get('first_aid_heading') or '')}** (NHS website)",
                    unsafe_allow_html=True)  # fmt: skip
        st.markdown(view.quote_html("\n".join(f"- {q['text']}" for q in resp["first_aid"])),
                    unsafe_allow_html=True)  # fmt: skip
    for q in resp.get("emergency_notes") or []:
        _quote(q)

    if resp.get("crisis_line"):
        st.markdown(view.note_html(resp["crisis_line"]), unsafe_allow_html=True)
    with st.expander("What this check does not cover"):
        st.markdown("\n".join(f"- {view.esc(x)}" for x in resp.get("not_checked") or []),
                    unsafe_allow_html=True)  # fmt: skip
    for src in resp.get("sources") or []:
        st.caption(_source_line(src))
    st.caption(resp.get("disclaimer", ""))
