"""Population engine: pregnancy, lactation, age group, renal and hepatic status.

It returns the label's own words. It never computes or suggests a dose.
"""

import re

from medassist.engine.flags import Evidence, Flag
from medassist.engine.labels import date_text, sentence_around
from medassist.index.sections import (
    BOXED,
    CONTRA,
    GER,
    HEPATIC,
    LACT,
    OTHER,
    PED,
    PREG,
    RENAL,
    WARN,
)

# kind -> (flag type, label sections that are about it, words that tie other sections to it)
LACT_WORDS = r"lactat|nursing (?:mother|wom|infant)|breast[\s-]?(?:feed|milk)"  # fmt: skip
LIVER_WORDS = (r"hepatic impairment|hepatic (?:disease|failure)"
               r"|liver (?:disease|impairment|failure)|cirrhosis")  # fmt: skip
KINDS = {
    "pregnancy": ("PREGNANCY", (PREG,), r"pregnan|fetal|fetus|teratogen"),
    "lactation": ("LACTATION", (LACT,), LACT_WORDS),
    "pediatric": ("AGE", (PED,), r"pediatric|paediatric|children|infants?|neonat|adolescent"),
    "geriatric": ("AGE", (GER,), r"geriatric|elderly|older (?:adult|patient|people)"),
    "renal": ("RENAL", (RENAL,), r"renal|kidney|creatinine clearance"),
    "hepatic": ("HEPATIC", (HEPATIC,), LIVER_WORDS),
}
STRONG = {CONTRA: ("SERIOUS", 0), BOXED: ("SERIOUS", 1), WARN: ("MODERATE", 2)}
ACTION = "Ask your pharmacist or prescriber about {drug} and {what}."
WHAT = {"pregnancy": "pregnancy", "lactation": "breastfeeding", "pediatric": "use in children",
        "geriatric": "use in older adults", "renal": "kidney problems",
        "hepatic": "liver problems"}  # fmt: skip
LEAD = 500


def kinds_for(profile):
    out = []
    if profile.pregnancy:
        out.append("pregnancy")
    if profile.lactation:
        out.append("lactation")
    if profile.age_group in ("pediatric", "geriatric"):
        out.append(profile.age_group)
    if profile.renal_status == "impaired":
        out.append("renal")
    if profile.hepatic_status == "impaired":
        out.append("hepatic")
    return out


class PopulationEngine:
    def __init__(self, labels, snapshots=None):
        self.labels = labels
        self.snap = snapshots or {}
        self.rx = {k: re.compile(v[2], re.I) for k, v in KINDS.items()}

    def label_keys(self, key):
        if self.labels.has_label(key):
            return [key]
        return [p for p in key.split(" + ") if self.labels.has_label(p)]

    def check(self, drug_key, drug_name, kind):
        """(flag or None, text of a gap or None). The gap says why nothing could be shown."""
        flag_type, own_sections, _ = KINDS[kind]
        rx = self.rx[kind]
        strong, own = [], []
        for lk in self.label_keys(drug_key):
            for c in self.labels.chunks(lk):
                m = rx.search(c["text"])
                if c["section"] in STRONG and m:
                    strong.append(
                        (STRONG[c["section"]], c, sentence_around(c["text"], m.start(), m.end()))
                    )
                elif c["section"] in own_sections or (c["section"] == OTHER and m):
                    own.append(
                        (
                            c,
                            sentence_around(c["text"], m.start(), m.end())
                            if m
                            else c["text"][:LEAD].strip(),
                        )
                    )
        if not strong and not own:
            return None, f"{kind} text for {drug_name}: none found in the label sections searched"
        strong.sort(key=lambda s: s[0][1])
        evidence = [self._evidence(c, q) for _, c, q in strong[:2]]
        if strong:
            severity, how = strong[0][0][0], strong[0][1]["section"]
            why = f"The label's {how.lower().replace('_', ' ')} text mentions {kind}."
            confidence = "MEDIUM"
        else:
            severity, confidence = "UNKNOWN", "MEDIUM"
            why = f"The label has a {kind} section; its own words are quoted."
        if own and len(evidence) < 3:
            evidence.append(self._evidence(*own[0]))
        return Flag(type=flag_type, severity=severity, confidence=confidence, drugs=[drug_name],
                    condition=kind, why_flagged=why, evidence=evidence,
                    suggested_action=ACTION.format(drug=drug_name, what=WHAT[kind]),
                    agreement="label_strong" if strong else "label_section"), None  # fmt: skip

    def _evidence(self, chunk, quote):
        return Evidence(source="FDA_LABEL", set_id=chunk["set_id"], section=chunk["section"],
                        quote=quote, url=chunk["url"],
                        source_updated=date_text(chunk["effective_time"]),
                        retrieved_at=self.snap.get("openfda_label"))  # fmt: skip
