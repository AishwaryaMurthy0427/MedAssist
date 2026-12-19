"""The patient profile for one session. It lives in memory only and holds no free text."""

from medassist.nlu.normalize import Normalizer
from medassist.nlu.schemas import ParsedRequest, PatientProfile

SCALARS = ("age_group", "sex", "pregnancy", "lactation")


class SessionProfile:
    def __init__(self, normalizer: Normalizer):
        self.n = normalizer
        self.profile = PatientProfile()
        self.forced_renal = self.forced_hepatic = None  # set by a form, not by a sentence

    def apply(self, parsed: ParsedRequest):
        """Merge what the request stated into the profile and return the profile."""
        delta, p = parsed.profile_delta, self.profile
        for name in SCALARS:
            if getattr(delta, name) is not None:
                setattr(p, name, getattr(delta, name))
        p.conditions = self._merge(p.conditions, delta.conditions, lambda c: c.ui)
        p.allergies = self._merge(p.allergies, delta.allergies, lambda d: d.set_key)
        p.current_meds = self._merge(p.current_meds, delta.current_meds, lambda d: d.set_key)
        for e in parsed.excluded:
            if e.key and e.reason in ("negated", "past"):
                self._remove(e.kind, e.key)
        renal, hepatic = self.n.organ_status(p.conditions)
        p.renal_status, p.hepatic_status = (
            renal or self.forced_renal,
            hepatic or self.forced_hepatic,
        )
        return p

    @staticmethod
    def _merge(old, new, key):
        merged = {key(x): x for x in old}
        merged.update({key(x): x for x in new})
        return list(merged.values())

    def _remove(self, kind, key):
        p = self.profile
        if kind == "condition":
            p.conditions = [c for c in p.conditions if c.ui != key]
        elif kind == "allergy":
            p.allergies = [a for a in p.allergies if a.set_key != key]
        elif kind == "drug":
            p.current_meds = [m for m in p.current_meds if m.set_key != key]

    def export(self):
        return self.profile.model_dump(mode="json")

    def load(self, data):
        self.profile = PatientProfile.model_validate(data)

    def clear(self):
        self.profile = PatientProfile()
