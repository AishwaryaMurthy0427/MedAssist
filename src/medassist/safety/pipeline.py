"""The deterministic request path: triage, parse, check, verdict, template explanation.

An explainer model (Phase 8) can replace the template text. It cannot change the verdict, the
flags or the evidence.
"""

import time
from pathlib import Path

from medassist.engine.ddi import DdiEngine
from medassist.engine.flags import renumber
from medassist.engine.labels import snapshot_ids
from medassist.engine.profile_check import ProfileEngine
from medassist.kb.ingredients import KB_DIR
from medassist.nlu.parser import rule_parser
from medassist.nlu.schemas import Intent
from medassist.safety import guards, language
from medassist.safety.disclaimers import HEADLINES, NOT_CHECKED_ALWAYS
from medassist.safety.response import CheckResponse, RecognizedDrug
from medassist.safety.triage import escalation_text, triage
from medassist.safety.verdict import VerdictInput, decide

GENERIC = "See the evidence below and talk to a pharmacist or prescriber."
DAILYMED = "https://dailymed.nlm.nih.gov/dailymed/lookup.cfm?setid={}"


class SafetyPipeline:
    def __init__(self, parser, ddi, profile_engine, region=None, snapshots=None, index_name=""):
        self.parser, self.ddi, self.profile_engine = parser, ddi, profile_engine
        self.region = region
        self.versions = {"labels": (snapshots or {}).get("openfda_label"),
                         "ddinter": (snapshots or {}).get("ddinter"),
                         "index": index_name, "llm": "deterministic"}  # fmt: skip

    @classmethod
    def load(cls, folder=KB_DIR, index_chunks=None, region=None):
        from medassist.engine.labels import newest_index

        path = Path(index_chunks) if index_chunks else newest_index()
        return cls(
            rule_parser(folder),
            DdiEngine.load(folder, path),
            ProfileEngine.load(folder, path),
            region,
            snapshot_ids(),
            path.parent.name,
        )

    # ---------------------------------------------------------------------------------------
    def answer(self, text, session=None):
        """A CheckResponse for one message. session is an optional SessionProfile."""
        start = time.perf_counter()
        t = triage(text)
        if t:
            return self._emergency(t)
        limited = guards.limit_input(text)
        notes = []
        if limited.truncated:
            notes.append(f"Only the first {guards.MAX_INPUT_CHARS} characters were read.")
        if guards.find_instructions(limited.text):
            notes.append("Instruction-like text in the message was treated as plain text.")
        parsed = self.parser.parse(limited.text, session.profile if session else None)
        profile = session.apply(parsed) if session else parsed.profile_delta
        resp = self._check(parsed, profile, notes)
        resp.data_versions = dict(self.versions)
        resp.data_versions["latency_ms"] = round((time.perf_counter() - start) * 1000, 1)
        return self._lint(resp)

    def _emergency(self, t):
        text = escalation_text(t.categories, self.region)
        return CheckResponse(verdict="EMERGENCY", headline=HEADLINES["EMERGENCY"],
                             explanation=text, message=text,
                             not_checked=["everything: the request was not analysed"],
                             data_versions=dict(self.versions))  # fmt: skip

    def _check(self, parsed, profile, notes):
        drugs = list(parsed.drugs_asked) + [
            d
            for d in profile.current_meds
            if d.set_key not in {a.set_key for a in parsed.drugs_asked}
        ]
        base = dict(
            intent=str(parsed.intent), recognized_drugs=[recognized(d) for d in drugs],
            profile_used=profile_view(profile), unresolved=parsed.unresolved,
            left_out=[f"{e.text} ({e.reason})" for e in parsed.excluded],
        )  # fmt: skip
        questions = [u.question for u in parsed.unresolved] + list(parsed.clarifications)
        questions += [d.question for d in drugs if d.question]
        if parsed.intent == Intent.UNSUPPORTED and not drugs:
            return CheckResponse(verdict="UNABLE_TO_ASSESS", headline=parsed.message or "",
                                 message=parsed.message, questions=questions, notices=notes,
                                 not_checked=list(NOT_CHECKED_ALWAYS),
                                 incomplete_reasons=["the request is outside what this tool does"],
                                 explanation=parsed.message or "", **base)  # fmt: skip
        if parsed.intent == Intent.LABEL_QUESTION:
            return self._label_pointer(parsed, drugs, questions, base, notes)
        ddi = self.ddi.check_list(drugs) if len(drugs) > 1 else None
        prof = self.profile_engine.check(drugs, profile)
        flags = renumber(list(ddi.flags if ddi else []) + list(prof.flags))
        no_label = sorted(set((ddi.no_label if ddi else []) + prof.no_label))
        v = decide(VerdictInput(
            flags=flags, n_drugs=len(drugs), unresolved=len(parsed.unresolved),
            clarifications=len(parsed.clarifications) + sum(1 for d in drugs if d.question),
            no_label=len(no_label),
        ))  # fmt: skip
        checked = (ddi.checked if ddi else []) + prof.checked
        not_checked = list(dict.fromkeys(
            (ddi.not_checked if ddi else []) + prof.not_checked + NOT_CHECKED_ALWAYS
        ))  # fmt: skip
        if no_label:
            not_checked.append("no label text in the index for: " + ", ".join(no_label))
        message = parsed.message
        resp = CheckResponse(
            verdict=v.verdict, headline=HEADLINES[v.verdict], flags=flags, checked=checked,
            not_checked=not_checked, questions=questions, notices=notes, message=message,
            incomplete_reasons=v.reasons, **base,
        )  # fmt: skip
        if v.verdict == "NO_CONCERN_FOUND":
            resp.disclaimer_id = "standard_v1"
        resp.explanation = explain(resp)
        return resp

    def _label_pointer(self, parsed, drugs, questions, base, notes):
        links = []
        for d in drugs:
            for k in self.ddi.label_keys(d.set_key):
                chunks = self.ddi.labels.chunks(k) or self.profile_engine.labels.chunks(k)
                if chunks:
                    links.append(f"{d.input}: {chunks[0]['url']}")
        text = "Label questions are answered from the label itself. " + (
            "Label pages: " + "; ".join(links) + "." if links else "No label page was found."
        )
        return CheckResponse(verdict="UNABLE_TO_ASSESS", headline=HEADLINES["UNABLE_TO_ASSESS"],
                             message=text, explanation=text, questions=questions, notices=notes,
                             incomplete_reasons=["a label question is not a safety check"],
                             not_checked=list(NOT_CHECKED_ALWAYS), **base)  # fmt: skip

    def _lint(self, resp):
        """Every sentence the tool wrote itself must pass the language rules."""
        resp.headline, _ = language.enforce(resp.headline, GENERIC)
        resp.explanation, _ = language.enforce(resp.explanation, GENERIC)
        if resp.message:
            resp.message, _ = language.enforce(resp.message, GENERIC)
        return resp


def recognized(d):
    return RecognizedDrug(input=d.input, ingredient=d.set_key, rxcui=list(d.rxcuis),
                          match=d.match, confidence=d.confidence, question=d.question)  # fmt: skip


def profile_view(p):
    return {
        "conditions": [f"{c.name} ({c.status})" for c in p.conditions],
        "allergies": [a.input for a in p.allergies], "age_group": p.age_group,
        "pregnancy": p.pregnancy, "lactation": p.lactation, "renal": p.renal_status,
        "hepatic": p.hepatic_status,
    }  # fmt: skip


def explain(resp):
    """Plain text built from the flags only: each line cites a flag id and its source."""
    lines = []
    for f in resp.flags:
        src = f.evidence[0] if f.evidence else None
        where = (f" Source: {src.source}, {src.section or src.record}, {src.source_updated}."
                 if src else "")  # fmt: skip
        lines.append(f"[{f.id}] {f.why_flagged}{where} {f.suggested_action}")
        for note in f.notes:
            lines.append(f"[{f.id}] Note: {note}")
    if resp.incomplete_reasons:
        lines.append("Not complete: " + "; ".join(resp.incomplete_reasons) + ".")
    return "\n".join(lines)
