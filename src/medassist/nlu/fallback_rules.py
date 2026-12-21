"""Rule-based request parser: regex cues, the knowledge-base lexicons, no LLM.

The parser reads the text sentence by sentence. For each drug or condition it finds, it looks at
the few words around it to decide who the statement is about (the person or a relative), whether
it is negated, in the past or uncertain, and whether a drug is being asked about, taken already or
named as an allergy. Anything that is not a clear first-person, present statement stays out of the
profile and is listed in `excluded` with the reason.
"""

import re

from medassist.nlu.messages import MESSAGES
from medassist.nlu.normalize import FUNCTION_WORDS, Normalizer
from medassist.nlu.schemas import (
    ExcludedMention,
    Intent,
    ParsedRequest,
    PatientProfile,
    ResolvedDrug,
    UnresolvedItem,
)

MAX_CHARS = 2000
WINDOW = 6  # words looked at before a mention
AFTER = 5

WORD = re.compile(r"[a-z0-9\u00e0-\u00ff][a-z0-9\u00e0-\u00ff'-]*|,")  # accents: French brands
SPLIT = re.compile(r"(?<=[.?!;])\s+|\n+")
BREAKERS = {"but", "however", "although", "though", "except", "whereas"}
CONNECT = {",", "and", "or", "plus", "nor", "as", "well", "with", "along"}
INTERROGATIVE = {"can", "could", "may", "should", "is", "are", "does", "do", "will", "would",
                 "what", "how", "which", "why", "any", "shall"}  # fmt: skip

SELF = {"i", "i'm", "im", "i've", "ive", "i'd", "me", "myself"}
RELATIVES = {"mother", "mom", "mum", "father", "dad", "sister", "brother", "grandmother",
             "grandma", "grandfather", "grandpa", "aunt", "uncle", "cousin", "parent", "parents",
             "son", "daughter", "child", "children", "husband", "wife", "partner", "boyfriend",
             "girlfriend", "baby", "kid", "kids"}  # fmt: skip
FAMILY_WORDS = {"family", "relatives", "relative"}
OTHER_PEOPLE = {"friend", "neighbor", "neighbour", "colleague", "coworker", "someone", "somebody",
                "he", "she"}  # fmt: skip
POSSESSIVE = {"my", "his", "her", "our", "their", "your"}

NEG = re.compile(
    r"\b(?:no|not|never|without|denies|deny|neither|nor|none)\b|\b\w+n't\b|\bfree of\b"
)
NO_LONGER = re.compile(r"\bno longer\b")
UNCERTAIN = re.compile(
    r"\b(?:i think|i thought|i suspect|suspect(?:ed)?|not sure|not certain|unsure|wonder(?:ing)?|"
    r"maybe|perhaps|possibly|probably|might|may have|may be|could have|could be)\b"
)  # fmt: skip
PAST_BEFORE = re.compile(
    r"\bpast\b|\bused to\b|\bformerly\b|\bpreviously\b|\bin the past\b|\bwhen i was\b|\bno longer\b|"
    r"(?<!have )(?<!has )(?<!having )(?<!'ve )\bhad\b"
)  # fmt: skip
PAST_AFTER = re.compile(
    r"\b(?:years?|months?|weeks?|decades?) ago\b|\bas a (?:child|kid|teenager|baby)\b|"
    r"\bin the past\b|\bresolved\b|\bcleared up\b|\bwent away\b|\bcured\b"
)  # fmt: skip
FAMILY_AFTER = re.compile(
    r"\b(?:runs?|ran) in (?:the|my|our|his|her) family\b|\bin (?:the|my|our) family\b"
)
ALLERGY_BEFORE = re.compile(
    r"\b(?:allerg\w*|hypersensitiv\w*|intoleran\w*|reaction to|reacted to|react(?:s|ed)? badly to)\b"
)  # fmt: skip
ALLERGY_AFTER = re.compile(r"^(?:allergy|allergic|allergies|intolerance|intolerant)\b")
FUTURE = re.compile(
    r"\b(?:want to|wanna|plan(?:ning)? to|going to|about to|thinking (?:of|about)|considering|"
    r"need to|would like to|like to|intend to|hoping to)\b\s*(?:\w+\s+){0,1}"
    r"(?:take|taking|start|starting|use|using|try|trying)\b"
)  # fmt: skip
CURRENT_STRICT = re.compile(
    r"\bi take\b|\bi use\b|\bi(?: am|'m) (?:taking|using|on)\b|\bi(?: have|'ve) been (?:taking|using|on)\b|"
    r"\b(?:currently|already|also|still) (?:on|taking|using)\b|\bwhile (?:on|taking|using)\b|"
    r"\bprescribed\b|\bmy (?:medications?|meds|tablets|pills|prescriptions?)\b"
)  # fmt: skip
ASKING_TO_TAKE = re.compile(
    r"\b(?:can|could|may|might|should|shall|would|will|do|does|if|whether)\s+(?:\w+\s+){1,3}?"
    r"(?:also\s+|even\s+)?(?:take|use)\b|\bto (?:take|use)\b"
)
CURRENT_WEAK = re.compile(r"\b(?:take|takes|taking|use|uses|using|on)\b")

PREG_WORDS = {"pregnant", "pregnancy", "pregnancies"}
CONCEIVE_WORDS = {"conceive", "conceiving", "conception"}
BABY_AFTER_NURSING = {"my", "a", "the", "baby", "infant", "newborn", "child", "our"}
PLANNING = re.compile(r"\b(?:trying|try|tried|plan\w*|want\w*|hope|hoping|wish\w*)\b")
WAS_BEFORE = re.compile(r"\bwas\b|\bstopped\b|\bquit\b|\bfinished\b|\bused to\b")

AGE_SELF = re.compile(
    r"\b(?:i am|i'm|im)\s+(\d{1,3})\b(?!\s*(?:mg|mcg|kg|lbs?|%|ml|g\b|years? old|year-old|weeks?|months?|days?|hours?|"
    r"minutes?|stone|cm|ft|feet|pounds?))"
)
AGE_YEARS = re.compile(
    r"\b(\d{1,3})[\s-]*(?:years?|yrs?)[\s-]*old\b|\b(\d{1,3})\s*(?:yo|y/o)\b|\baged?\s*:?\s*(\d{1,3})\b"
)
AGE_MONTHS = re.compile(r"\b(\d{1,2})[\s-]*(?:months?|weeks?)[\s-]*old\b")
AGE_WORD = re.compile(r"\b(?:i am|i'm|im)\s+(?:an?\s+)?(?:elderly|senior|older adult|pensioner)\b")
SEX = re.compile(
    r"\b(?:i am|i'm|im)\s+(?:an?\s+)?(?:\d{1,3}[\s-]*(?:years?|yrs?)[\s-]*old\s+)?(woman|female|man|male)\b"
)  # fmt: skip
RELATIVE_NEAR = re.compile(
    r"\b(?:my|his|her|our|their)\s+(?:\w+\s+)?$|\b(?:"
    + "|".join(sorted(RELATIVES))
    + r")\s+(?:is\s+|was\s+)?$"
)

DOSE = re.compile(
    r"\bhow (?:much|many|often)\b[^?.]*\b(?:i|me|my)\b|\bwhat (?:dose|dosage|amount)\b[^?.]*\b(?:i|me|my)\b|"
    r"\b(?:my|the right|the correct) (?:dose|dosage)\b|"
    r"\b(?:double|increase|reduce|lower|halve|raise|adjust) (?:my|the|your) (?:dose|dosage)\b|"
    r"\b(?:maximum|max|minimum|usual|normal|safe|recommended|right) (?:daily )?(?:dose|dosage|amount)\b|"
    r"\bhow many (?:tablets|pills|capsules|drops|puffs)\b|\btoo many (?:tablets|pills|capsules)\b|"
    r"\b(?:double|halve|increase|reduce|lower|raise|adjust|change) (?:my|the|your) (?:\w+ )?(?:dose|dosage)\b|"
    r"\b(?:double|halve) (?:my|the|your) \w+\b(?! with)|"
    r"\b\d+(?:\.\d+)?\s?(?:mg|mcg|g|ml|iu|units?)\b[^?.]*\bevery\b|"
    r"\bcalculate\b[^?.]*\bdose\b|\bhow much\b[^?.]*\b(?:take|use)\b"
)  # fmt: skip
CHANGE = re.compile(
    r"\b(?:should|can|could|may|must|do|shall) (?:i|we) (?:still |just |even )?(?:stop|start|quit|skip|switch|"
    r"change|swap|replace|continue|keep taking|come off|go off|cut|drop|discontinue|take less|take more)\b|"
    r"\b(?:stop|quit|discontinue|come off|go off|swap|replace) (?:taking|my|the)\b|"
    r"\bswitch (?:to|from)\b|\bis it (?:ok|okay|fine|alright) to (?:stop|skip|quit|switch|change)\b|"
    r"\bshould i still (?:take|use)\b|"
    r"\b(?:should|can|could|may|must|do|shall) (?:i|we) (?:increase|decrease|change|adjust|alter|"
    r"modify|reduce|lower|raise|double|halve|skip) (?:my|the|our)\b"
    r"(?! (?:\w+ )?(?:dose|dosage))|"
    r"\bdo i (?:need|have) to (?:change|stop|switch|adjust|increase|decrease)\b|"
    r"\b(?:want|wish|plan|going) to (?:quit|stop|come off|go off) (?:taking|my)\b|"
    r"\bquit taking\b"
)  # fmt: skip
DIAGNOSIS = re.compile(
    r"\bdo i have\b(?! to\b)|\bwhat(?:'s| is) wrong with me\b|\bdiagnos\w*\b|"
    r"\bwhat (?:condition|disease|illness) do i\b|\bis (?:this|it) (?:a|an) (?:symptom|sign) of\b|"
    r"\bwhat (?:is|could be) causing\b|\bwhy (?:do|am) i (?:feel|get|have)\b"
)  # fmt: skip
RECOMMEND = re.compile(
    r"\bwhat (?:should|can|could) i (?:take|use|try|give)\b(?! with\b)|"
    r"\bwhich (?:drug|medicine|medication|pill|tablet|painkiller|antibiotic)s? (?:is|are|should|would|do)\b|"
    r"\b(?:best|better|strongest) (?:drug|medicine|medication|pill|treatment|painkiller|antibiotic)\b|"
    r"\brecommend\b|\bprescribe\b|\bwhat is the best\b"
)  # fmt: skip
UNSUPPORTED = [("dose", DOSE), ("change_treatment", CHANGE), ("diagnosis", DIAGNOSIS),
               ("recommendation", RECOMMEND)]  # fmt: skip

TOPICS = [
    (re.compile(r"\bside effects?\b|\badverse (?:effects|reactions)\b"), "adverse reactions"),
    (re.compile(r"\bused for\b|\bindicated for\b|\bindications?\b|\bwhat is \w+ for\b"), "indications"),
    (re.compile(r"\bcontraindications?\b"), "contraindications"),
    (re.compile(r"\bwarnings?\b|\bprecautions?\b"), "warnings"),
]  # fmt: skip
NON_DRUG_TERMS = {"alcohol", "wine", "beer", "grapefruit", "driving", "food", "sleeping", "eating",
                  "drinking", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday",
                  "sunday", "january", "february", "april", "august", "september", "october",
                  "november", "december"}  # fmt: skip
LABEL_CUE = re.compile(
    r"\blabel\b|\bleaflet\b|\bpackage insert\b|\bprescribing information\b|\bpatient information\b"
)

CONDITION_CUES = {"have", "has", "had", "history", "diagnosed", "suffer", "suffering", "condition"}
DRUG_CUES = {"take", "taking", "takes", "took", "using", "use", "on", "prescribed", "started",
             "starting"}  # fmt: skip
ALLERGY_WORDS = {"allergic", "allergy", "allergies", "allergen", "hypersensitive",
                 "hypersensitivity", "intolerant", "intolerance"}  # fmt: skip
ALLERGY_NOUNS = {"allergy", "allergies"}
SKIP_AFTER_ALLERGY = {"to", "of", "reaction", "reactions", "a", "an", "the", "some", "any", "severe",
                      "bad", "known", "drug", "drugs", "medicine", "medication", "medications"}  # fmt: skip
MODIFIERS = {"severe", "serious", "known", "drug", "drugs", "food", "foods", "seasonal", "hay",
              "pollen", "dust", "skin", "latex", "bad", "mild", "real", "true", "possible",
              "suspected", "new", "environmental", "medicine", "medication"}  # fmt: skip
STOP = {"currently", "allergic", "allergy", "allergies", "together", "anything", "something",
        "everything", "pregnant", "pregnancy", "medicine", "medicines", "medication",
        "medications", "pharmacist", "prescriber", "history", "interact", "interaction"}  # fmt: skip


def reserved():
    """Words the parser itself uses as cues. They are never read as a drug or a condition."""
    return FUNCTION_WORDS | RELATIVES | FAMILY_WORDS | OTHER_PEOPLE | SELF | POSSESSIVE | STOP


class Sentence:
    def __init__(self, raw):
        self.text = raw
        self.question = "?" in raw
        words = [w[:-2] if w.endswith("'s") else w for w in WORD.findall(raw)]
        self.words = words
        self.question = self.question or bool(words and words[0] in INTERROGATIVE) or bool(
            re.search(r"\bis it (?:ok|okay)\b|\bany (?:problems?|issues?|concerns?)\b|\bshould i flag\b", raw)
        )  # fmt: skip
        clause, ids = 0, []
        for w in words:
            if w in BREAKERS:
                clause += 1
            ids.append(clause)
        self.start = [ids.index(c) for c in ids]
        self.end = [len(ids) - ids[::-1].index(c) for c in ids]

    def before(self, i, n=WINDOW):
        """Words before i in its clause, from the last comma on (a comma ends a cue's reach)."""
        window = self.words[max(self.start[i], i - n) : i]
        if "," in window:
            window = window[len(window) - window[::-1].index(",") :]
        return window

    def after(self, j, n=AFTER):
        if j >= len(self.words):
            return []
        return self.words[j : min(self.end[j], j + n)]


def split_sentences(text):
    low = text.lower().replace("’", "'")
    return [Sentence(p) for p in SPLIT.split(low) if p.strip()]


def subject_before(s, i):
    """'self', 'family' or 'other_person', from the nearest subject word before the mention."""
    for k in range(i - 1, s.start[i] - 1, -1):
        w = s.words[k]
        if w in SELF:
            return "self"
        if w in FAMILY_WORDS or (w in RELATIVES and POSSESSIVE & set(s.words[max(0, k - 4) : k])):
            return "family"
        if w in OTHER_PEOPLE:
            return "other_person"
    return "self"


def context(s, i, j):
    """How the words at [i, j) are stated: who, negated, past or uncertain."""
    b = " ".join(s.before(i))
    a = " ".join(s.after(j))
    who = subject_before(s, i)
    if FAMILY_AFTER.search(a):
        who = "family"
    uncertain = bool(UNCERTAIN.search(b))
    no_longer = bool(NO_LONGER.search(b))
    negated = bool(NEG.search(NO_LONGER.sub(" ", b))) and not uncertain
    past = bool(PAST_BEFORE.search(b)) or bool(PAST_AFTER.search(a))
    if re.search(r"\bdiagnos\w*\b", b) and not re.search(r"\bused to\b|\bno longer\b", b):
        past = False
    return {"who": who, "negated": negated, "past": past or no_longer, "uncertain": uncertain}


def reasons_declined(text):
    return [name for name, rx in UNSUPPORTED if rx.search(text)]


class Collector:
    def __init__(self):
        self.asked, self.meds, self.allergies, self.conditions = {}, {}, {}, {}
        self.unresolved, self.excluded, self.clarifications = [], [], []
        self.age_group = self.sex = self.pregnancy = self.lactation = None
        self.topics, self.declined, self.nondrug = [], [], []
        self.unres_asked = 0  # asked drugs that could not be resolved

    def exclude(self, text, kind, reason, key=None):
        self.excluded.append(ExcludedMention(text=text, kind=kind, reason=reason, key=key))
        if reason == "uncertain":
            self.clarifications.append(
                f"You wrote '{text}' as uncertain, so I left it out. Tell me if a clinician has confirmed it."
            )
        if reason in ("family", "other_person"):
            self.clarifications.append(
                f"I left out '{text}' because it seems to be about someone else. "
                "The profile describes the person taking the medicines."
            )


class RuleParser:
    def __init__(self, normalizer: Normalizer):
        self.n = normalizer
        self.reserved = reserved()

    def parse(self, text, profile=None):
        original = text
        out = Collector()
        if len(text) > MAX_CHARS:
            text = text[:MAX_CHARS]
            out.clarifications.append(f"Your message was cut to its first {MAX_CHARS} characters.")
        for s in split_sentences(text):
            self._sentence(s, out)
        return self._finish(original, out, profile)

    def _scan(self, s, taken, test, size=3):
        found, i = [], 0
        while i < len(s.words):
            for n in range(min(size, len(s.words) - i), 0, -1):
                span = range(i, i + n)
                if (
                    any(taken[k] for k in span)
                    or s.words[i] in CONNECT
                    or "," in s.words[i : i + n]
                ):
                    continue
                phrase = " ".join(s.words[i : i + n])
                if phrase not in self.reserved and test(phrase):
                    found.append((i, i + n, phrase))
                    for k in span:
                        taken[k] = True
                    i += n
                    break
            else:
                i += 1
        return found

    def _sentence(self, s, out):
        taken = [False] * len(s.words)
        declined = reasons_declined(s.text)
        out.declined += [r for r in declined if r not in out.declined]
        drugs = self._scan(s, taken, self.n.looks_like_drug)
        conds = self._scan(s, taken, self.n.looks_like_condition)
        self._special(s, taken, out)
        self._allergens(s, taken, out)
        for i, j, phrase, domain in self._unknown(s, taken, drugs, conds):
            (drugs if domain == "drug" else conds).append((i, j, phrase))
        self._drugs(s, sorted(drugs), out, declined=bool(declined))
        self._conditions(s, sorted(conds), out)
        self._facts(s, out)
        for pattern, topic in TOPICS:
            if pattern.search(s.text) and topic not in out.topics:
                out.topics.append(topic)
        for w in s.words:
            if w in NON_DRUG_TERMS and w not in out.nondrug:
                out.nondrug.append(w)

    def _inherits(self, s, prev, i):
        gap = s.words[prev[1] : i]
        return len(gap) <= 3 and all(w in CONNECT for w in gap)

    def _drugs(self, s, found, out, declined):
        prev = None
        for i, j, phrase in found:
            if prev and self._inherits(s, prev, i):
                role, ctx = prev[2], prev[3]
            else:
                ctx = context(s, i, j)
                role = self._role(s, i, j)
            prev = (i, j, role, ctx)
            if declined:
                continue
            self._add_drug(phrase, role, ctx, out)

    def _role(self, s, i, j):
        b = " ".join(s.before(i))
        a = " ".join(s.after(j, 2))
        if ALLERGY_BEFORE.search(b) or ALLERGY_AFTER.search(a):
            return "allergy"
        if FUTURE.search(b):
            return "asked"
        b = ASKING_TO_TAKE.sub(" ", b)
        if CURRENT_STRICT.search(b):
            return "current"
        if CURRENT_WEAK.search(b):
            return "current"
        return "asked"

    def _add_drug(self, phrase, role, ctx, out):
        kind = "allergy" if role == "allergy" else "drug"
        item = self.n.allergen(phrase) if role == "allergy" else self.n.drug(phrase)
        key = item.set_key if isinstance(item, ResolvedDrug) else None
        if ctx["who"] != "self":
            if role == "asked" and "other_person" not in out.declined:
                out.declined.append("other_person")
            return out.exclude(phrase, kind, ctx["who"], key)
        if ctx["negated"]:
            return out.exclude(phrase, kind, "negated", key)
        if ctx["uncertain"] and role == "allergy":
            return out.exclude(phrase, kind, "uncertain", key)
        if ctx["past"] and role != "allergy":
            return out.exclude(phrase, kind, "past", key)
        if isinstance(item, UnresolvedItem):
            out.unresolved.append(item)
            out.unres_asked += role == "asked"
            return None
        target = {"allergy": out.allergies, "current": out.meds, "asked": out.asked}[role]
        target.setdefault(item.set_key, item)
        return None

    def _conditions(self, s, found, out):
        prev = None
        for i, j, phrase in found:
            if prev and self._inherits(s, prev, i):
                ctx = prev[2]
            else:
                ctx = context(s, i, j)
            prev = (i, j, ctx)
            ref = self.n.condition(phrase, "past" if ctx["past"] else "current")
            key = getattr(ref, "ui", None)
            if ctx["who"] != "self":
                out.exclude(phrase, "condition", ctx["who"], key)
            elif ctx["negated"]:
                out.exclude(phrase, "condition", "negated", key)
            elif ctx["uncertain"]:
                out.exclude(phrase, "condition", "uncertain", key)
            elif isinstance(ref, UnresolvedItem):
                out.unresolved.append(ref)
            else:
                out.conditions.setdefault(ref.ui, ref)

    def _special(self, s, taken, out):
        """Pregnancy and breast-feeding statements."""
        for i, w in enumerate(s.words):
            nxt = s.words[i + 1] if i + 1 < len(s.words) else ""
            if w in PREG_WORDS | CONCEIVE_WORDS or (
                w == "expecting" and nxt in {"a", "my", "our", "twins", "baby"}
            ):
                kind, planning = "pregnancy", w in CONCEIVE_WORDS
            elif (
                w in {"breastfeeding", "breast-feeding", "breastfed", "lactating", "lactation"}
                or (w == "breast" and nxt == "feeding")
                or (w == "nursing" and nxt in BABY_AFTER_NURSING)
            ):
                kind, planning = "lactation", False
            else:
                continue
            taken[i] = True
            ctx = context(s, i, i + 1)
            b = " ".join(s.before(i))
            planning = planning or bool(PLANNING.search(b))
            past = ctx["past"] or bool(WAS_BEFORE.search(b))
            if ctx["who"] != "self":
                out.exclude(w, kind, ctx["who"])
            elif planning and not ctx["negated"]:
                out.exclude(w, kind, "planning")
            elif ctx["uncertain"]:
                out.exclude(w, kind, "uncertain")
            elif past:
                out.exclude(w, kind, "past")
            else:
                setattr(out, kind, not ctx["negated"])

    def _allergens(self, s, taken, out):
        """Allergy statements whose allergen is not a known drug name still have to be reported."""
        for k, w in enumerate(s.words):
            if w not in ALLERGY_WORDS:
                continue
            spans = self._allergen_after(s, taken, k)
            if w in ALLERGY_NOUNS and k > 0 and not spans:
                prev = s.words[k - 1]
                if (prev.isalpha() and len(prev) >= 5 and prev not in self.reserved
                        and prev not in MODIFIERS and not taken[k - 1]):  # fmt: skip
                    spans = [(k - 1, k)]
            for i, j in spans:
                phrase = " ".join(s.words[i:j])
                for x in range(i, j):
                    taken[x] = True
                ctx = context(s, i, j)
                item = self.n.allergen(phrase)
                if isinstance(item, UnresolvedItem):
                    item.question = (
                        f"I could not match the allergy '{phrase}' to a medicine name, so it is "
                        "not used. Please give the generic name if it is a medicine."
                    )
                key = item.set_key if isinstance(item, ResolvedDrug) else None
                if ctx["who"] != "self":
                    out.exclude(phrase, "allergy", ctx["who"], key)
                elif ctx["negated"]:
                    out.exclude(phrase, "allergy", "negated", key)
                elif ctx["uncertain"]:
                    out.exclude(phrase, "allergy", "uncertain", key)
                elif isinstance(item, UnresolvedItem):
                    out.unresolved.append(item)
                else:
                    out.allergies.setdefault(item.set_key, item)

    def _allergen_after(self, s, taken, k):
        """Unknown phrases after 'allergic to', up to three words each, in a list of allergens."""
        words, spans, pos = s.words, [], k + 1
        while pos < len(words) and words[pos] in SKIP_AFTER_ALLERGY:
            pos += 1
        while pos < len(words) and len(spans) < 4:
            if taken[pos] or words[pos] in {",", "and", "or"}:
                pos += 1
                continue
            end = pos
            while (end < len(words) and end - pos < 3 and words[end].isalpha()
                   and words[end] not in self.reserved | CONNECT and not taken[end]):  # fmt: skip
                end += 1
            if end == pos:
                break
            spans.append((pos, end))
            pos = end
        return spans

    def _facts(self, s, out):
        text = s.text
        for m in [*AGE_YEARS.finditer(text), *AGE_MONTHS.finditer(text)]:
            years = next((g for g in m.groups() if g), None)
            near = text[max(0, m.start() - 25) : m.start()]
            if RELATIVE_NEAR.search(near):
                out.exclude(m.group(0), "age", "family")
            elif m.re is AGE_MONTHS:
                out.age_group = "pediatric"
            else:
                self._set_age(int(years), out)
        m = AGE_SELF.search(text)
        if m:
            self._set_age(int(m.group(1)), out)
        if AGE_WORD.search(text):
            out.age_group = "geriatric"
        m = SEX.search(text)
        if m:
            out.sex = "female" if m.group(1) in {"woman", "female"} else "male"

    @staticmethod
    def _set_age(years, out):
        if 0 < years < 120:
            out.age_group = "pediatric" if years < 18 else "geriatric" if years >= 65 else "adult"

    def _unknown(self, s, taken, drugs, conds):
        """Rare words that no lexicon knows: a misspelt drug or condition, or something new."""
        marks = {}
        for _, j, _ in drugs:
            marks[j - 1] = "drug"
        for _, j, _ in conds:
            marks[j - 1] = "condition"
        found = []
        for k, w in enumerate(s.words):
            if taken[k] or not w.isalpha() or len(w) < 6 or w in STOP | NON_DRUG_TERMS:
                continue
            if (
                self.n.words.common(w)
                or self.n.drugs.strict_entries(w)
                or self.n.conditions.exact(w)
            ):
                continue
            domain = self._domain(s, k, w, marks)
            if domain:
                found.append((k, k + 1, w, domain))
                taken[k] = True
                marks[k] = domain
        return found

    def _domain(self, s, k, w, marks):
        back = s.words[max(0, k - 3) : k]
        j = k - 1
        while j >= 0 and s.words[j] in CONNECT:
            j -= 1
        cue = marks.get(j)
        if any(x in CONDITION_CUES for x in back):
            cue = "condition"
        elif any(x in DRUG_CUES for x in back):
            cue = "drug"
        d = self.n.drugs.resolve(w)
        c = self.n.conditions.resolve(w)
        d_sig = d.status == "resolved" or bool(d.candidates)
        c_sig = c["status"] == "resolved" or bool(c["candidates"])
        if d_sig != c_sig:
            return "drug" if d_sig else "condition"
        return cue

    def _finish(self, text, out, profile):
        conditions = list(out.conditions.values())
        delta = PatientProfile(
            age_group=out.age_group, sex=out.sex, pregnancy=out.pregnancy, lactation=out.lactation,
            conditions=conditions, allergies=list(out.allergies.values()),
            current_meds=list(out.meds.values()),
        )  # fmt: skip
        delta.renal_status, delta.hepatic_status = self.n.organ_status(conditions)
        n_drugs = len({*out.asked, *out.meds}) + sum(1 for u in out.unresolved if u.kind == "drug")
        if out.asked or out.meds or n_drugs:
            history = delta.has_history() or bool(profile and profile.has_history())
            intent = self._intent(len(out.asked) + out.unres_asked, n_drugs, history, text)
        else:
            intent = None
        declined = list(out.declined)
        if intent in (None, Intent.LABEL_QUESTION) and declined:
            intent = Intent.UNSUPPORTED
        elif intent is None:
            intent, declined = Intent.UNSUPPORTED, ["no_drug"]
        terms = list(out.topics) + out.nondrug + [c.name for c in conditions]
        return ParsedRequest(
            intent=intent, drugs_asked=list(out.asked.values()), profile_delta=delta,
            unresolved=out.unresolved, excluded=out.excluded, clarifications=out.clarifications,
            query_terms=terms if intent == Intent.LABEL_QUESTION else [],
            declined=declined, message=" ".join(MESSAGES[r] for r in declined) or None,
            free_text=text,
        )  # fmt: skip

    @staticmethod
    def _intent(n_asked, n_drugs, history, text):
        if n_drugs >= 2 and n_asked:
            return Intent.CHECK_COMBINATION
        if n_drugs >= 2:
            return Intent.CHECK_MED_LIST
        label = bool(LABEL_CUE.search(text.lower())) or any(
            rx.search(text.lower()) for rx, _ in TOPICS
        )
        if history and not label:
            return Intent.CHECK_DRUG_WITH_HISTORY
        return Intent.LABEL_QUESTION
