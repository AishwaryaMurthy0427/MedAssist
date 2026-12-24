"""The deterministic request path: triage, parse, check, verdict, template explanation.

An explainer model can replace the template text. It cannot change the verdict, the
flags or the evidence.
"""

import time
from pathlib import Path

from medassist.engine.ddi import DdiEngine
from medassist.engine.flags import renumber
from medassist.engine.labels import snapshot_ids
from medassist.engine.profile_check import ProfileEngine
from medassist.injury.check import check as injury_check
from medassist.injury.check import looks_like_injury
from medassist.kb.bdpm import source_updated
from medassist.kb.ingredients import KB_DIR
from medassist.llm.templates import explain
from medassist.nlu.parser import rule_parser
from medassist.nlu.schemas import Intent
from medassist.safety import guards, language
from medassist.safety.disclaimers import HEADLINES, NOT_CHECKED_ALWAYS
from medassist.safety.response import CheckResponse, RecognizedDrug
from medassist.safety.triage import escalation_text, triage
from medassist.safety.verdict import VerdictInput, decide
from medassist.signals.lookup import SignalStore

GENERIC = "See the evidence below and talk to a pharmacist or prescriber."
DAILYMED = "https://dailymed.nlm.nih.gov/dailymed/lookup.cfm?setid={}"


class StepLimitError(RuntimeError):
    pass


class Trace:
    """Steps with timings. The step limit stops a path that loops or grows."""

    def __init__(self, limit):
        self.limit, self.steps = limit, []

    def run(self, name, fn, *args, **kwargs):
        if len(self.steps) >= self.limit:
            raise StepLimitError(f"more than {self.limit} steps")
        start = time.perf_counter()
        out = fn(*args, **kwargs)
        self.steps.append({"step": name, "ms": round((time.perf_counter() - start) * 1000, 1)})
        return out

    def note(self, **info):
        if self.steps:
            self.steps[-1].update(info)


class SafetyPipeline:
    def __init__(self, parser, ddi, profile_engine, region=None, snapshots=None, index_name="",
                 explainer=None, step_limit=8, llm_name="deterministic", signals=None):  # fmt: skip
        self.signals = signals
        self.parser, self.ddi, self.profile_engine = parser, ddi, profile_engine
        self.explainer, self.step_limit = explainer, step_limit
        self.region = region
        self.french_updated = source_updated()
        self.versions = {"labels": (snapshots or {}).get("openfda_label"),
                         "ddinter": (snapshots or {}).get("ddinter"),
                         "index": index_name, "llm": llm_name}  # fmt: skip

    @property
    def normalizer(self):
        return self.parser.n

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
            signals=SignalStore.load(),
        )

    # ---------------------------------------------------------------------------------------
    def answer(self, text, session=None, extra_unresolved=None):
        """A CheckResponse for one message. session is an optional SessionProfile.

        extra_unresolved are items from a structured profile that could not be recognised.
        """
        start = time.perf_counter()
        trace = Trace(self.step_limit)
        t = trace.run("triage", triage, text)
        if t:
            resp = self._emergency(t)
            resp.trace = trace.steps
            return resp
        limited = trace.run("input", guards.limit_input, text)
        notes = []
        if limited.truncated:
            notes.append(f"Only the first {guards.MAX_INPUT_CHARS} characters were read.")
        if guards.find_instructions(limited.text):
            notes.append("Instruction-like text in the message was treated as plain text.")
        parsed = trace.run("parse", self.parser.parse, limited.text,
                           session.profile if session else None)  # fmt: skip
        trace.note(parser=parsed.parser, **getattr(self.parser, "last", {}))
        parsed.unresolved = [*parsed.unresolved, *(extra_unresolved or [])]
        profile = session.apply(parsed) if session else parsed.profile_delta
        resp = trace.run("check", self._check, parsed, profile, notes)
        if self.explainer and resp.flags and resp.verdict != "EMERGENCY":
            text_out, source, why = trace.run("explain", self.explainer.explain, resp)
            resp.explanation, resp.explanation_source = text_out, source
            trace.note(source=source, fallback=why)
        resp = trace.run("lint", self._lint, resp)
        resp.data_versions = dict(self.versions)
        resp.data_versions["latency_ms"] = round((time.perf_counter() - start) * 1000, 1)
        resp.trace = trace.steps
        return resp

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
        french = [d for d in drugs if d.source == "french"]
        if french:
            notes.append(french_notice(french, self.french_updated))
        base = dict(
            intent=str(parsed.intent), recognized_drugs=[recognized(d) for d in drugs],
            profile_used=profile_view(profile), unresolved=parsed.unresolved,
            left_out=[f"{e.text} ({e.reason})" for e in parsed.excluded],
        )  # fmt: skip
        questions = [u.question for u in parsed.unresolved] + list(parsed.clarifications)
        questions += [d.question for d in drugs if d.question]
        if looks_like_injury(parsed.free_text):
            if not drugs:
                return self._injury(parsed, base, notes)
            notes.append(INJURY_NOTICE)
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
            no_label=len(no_label), no_class=list(ddi.no_class if ddi else []),
        ))  # fmt: skip
        checked = (ddi.checked if ddi else []) + prof.checked
        not_checked = [x for x in dict.fromkeys(
            (ddi.not_checked if ddi else []) + prof.not_checked + NOT_CHECKED_ALWAYS
        ) if x not in COVERED_BY_ALWAYS]  # fmt: skip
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
        if self.signals:
            lines = [self.signals.line(d.set_key) for d in drugs]
            resp.reported_events = [x for x in lines if x]
        resp.explanation = explain(resp)
        return resp

    def _injury(self, parsed, base, notes):
        """A message about a wound and no medicine: the injury check on the message alone."""
        inj = injury_check(parsed.free_text, region=self.region)
        if parsed.message and list(parsed.declined) != ["no_drug"]:
            notes.append(parsed.message)
        base["intent"] = "INJURY"
        return CheckResponse(verdict="UNABLE_TO_ASSESS", headline=INJURY_HEADLINE,
                             message=INJURY_HEADLINE, explanation=INJURY_HEADLINE, injury=inj,
                             notices=notes, incomplete_reasons=[INJURY_REASON],
                             not_checked=list(inj.not_checked), **base)  # fmt: skip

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
        resp.reported_events = [x for x in resp.reported_events if language.is_clean(x)]
        return resp


# engine items that say the same as an item of NOT_CHECKED_ALWAYS
COVERED_BY_ALWAYS = {"dose", "interactions with food, alcohol or supplements"}
INJURY_HEADLINE = (
    "This looks like a question about a wound. The injury check below uses the warning signs "
    "published by the NHS and MedlinePlus."
)
INJURY_REASON = "the message is about a wound, which the medicine check does not cover"
INJURY_NOTICE = (
    "Your message also mentions a wound. The medicine check does not cover wounds; the Injury "
    "check page asks about the warning signs."
)


def french_notice(drugs, updated=None):
    """Said when a name was read through the French medicine database."""
    names = ", ".join(f"{d.input} as {d.set_key}" for d in drugs)
    source = "base de donnees publique des medicaments" + (
        f", updated {updated}" if updated else ""
    )
    return (
        f"Read through the French medicine database ({source}): {names}. The answer comes from "
        "US drug labels, which may differ from the French product information for the same "
        "medicine."
    )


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
