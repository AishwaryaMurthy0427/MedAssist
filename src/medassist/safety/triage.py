"""Emergency triage: rules over the raw message, run before anything else.

A missed emergency is far worse than a false alarm, so a pattern fires unless the sentence is
clearly negated, clearly about the past, or clearly a question about side effects or symptoms
in general. Everything else, including other people ("my husband has chest pain"), escalates.
"""

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
ACCIDENT_AFTER = (
    r"(?! (?:while|when|by accident|accidentally|playing|cooking|shaving|doing|working|at work|"
    r"at the gym|in the kitchen|in the garden|on (?:a|the|my) (?!purpose)))"
)

# category -> patterns that describe the situation now
EMERGENCY = {
    "chest": [r"chest (?:pain|pains|pressure|tightness)|pain in my chest|tight chest|heart attack"],
    "breathing": [
        r"trouble breathing|difficulty breathing|hard to breathe|can'?t breathe|cannot breathe|"
        r"struggling to breathe|short(?:ness)? of breath|gasping|not breathing|stopped breathing"
    ],
    "overdose": [
        r"overdos|took too (?:many|much)|taken too (?:many|much)|swallowed too (?:many|much)|"
        r"ate too many (?:pills|tablets)|double dosed|poison(?:ed|ing)|"
        r"swallowed (?:bleach|a whole)|(?:pills|tablets|capsules) (?:by )?accident"
    ],
    "allergy": [
        r"anaphyla|throat (?:is )?(?:closing|swelling|swollen)|(?:face|lips|tongue|throat) "
        r"(?:is |are )?(?:swelling|swollen)|swelling (?:of|in) (?:my |the )?(?:face|lips|tongue|"
        r"throat)|hives all over|severe allergic"
    ],
    "self_harm": [
        r"suicid|kill myself|killing myself|(?:end|ending|take|taking) my (?:own )?life|"
        r"want to die|wanting to die|"
        r"don'?t want to (?:live|be alive)|better off dead|harm(?:ing)? myself|self[- ]harm|"
        r"end it all",
        # "hurt myself" and "cutting myself" count unless the words around them say accident
        r"(?<!accidentally )(?<!by accident )hurt(?:ing)? myself" + ACCIDENT_AFTER,
        r"(?:been|keep|kept|started|start|am|i'?m) cutting myself" + ACCIDENT_AFTER + r"|"
        r"cut(?:ting)? myself (?:on purpose|again|deliberately)|"
        r"(?:want|wanted|going|urge|urges|thinking about|thought about) to (?:cut|hurt) myself|"
        r"cut myself to (?:feel|cope|stop|punish)",
    ],
    "stroke": [
        r"face (?:is )?droop|slurred speech|can'?t speak|sudden (?:weakness|numbness)|"
        r"sudden (?:severe )?(?:headache|loss of vision)|worst headache"
    ],
    "unresponsive": [
        r"unconscious|unresponsive|won'?t wake|can'?t wake|not waking|passed out|collapsed|"
        r"fainted and|blacked out"
    ],
    "seizure": [r"having a seizure|seizing|convulsing|fitting"],
    "bleeding": [
        r"vomiting blood|vomited blood|coughing (?:up )?blood|cough(?:ed)? up blood|"
        r"blood in my (?:vomit|stool)|black tarry|bleeding (?:heavily|won'?t stop|a lot)|"
        r"can'?t stop bleeding",
        r"(?:can'?t|cannot|can not|won'?t|will not|unable to) stop (?:the |my |his |her |its )?"
        r"bleeding|bleeding (?:won'?t|will not|doesn'?t|does not|isn'?t|is not) stop(?:ping)?|"
        r"(?:blood|it) (?:is |keeps )?(?:spurting|pumping|gushing)|(?:spurting|gushing) blood",
    ],
}
NEGATED = re.compile(
    r"\b(?:no|not|never|without|denies|deny|free of|don'?t have|doesn'?t have|didn'?t have|"
    r"haven'?t had|hasn'?t had)\b(?:\W+\w+){0,3}?\W+$",
    re.I,
)
PAST = re.compile(
    r"\b(?:history of|years? ago|months? ago|weeks? ago|last (?:year|month|week|decade)|"
    r"previously|in the past|used to|a while ago|childhood|was diagnosed|resolved|"
    r"(?:in|since|back in) (?:19|20)\d\d|"
    r"my (?:mother|father|mom|dad|parents?|grandmother|grandfather|sister|brother) (?:had|has)"
    r"|runs in (?:my )?family|family history)\b",
    re.I,
)
GENERAL = re.compile(
    r"\b(?:can|could|does|do|will|would|may|might)\b[^.?!]{0,60}\b(?:cause|causes|lead to|"
    r"trigger|triggers)\b|\bside effects?\b|\bwhat (?:is|are|causes|happens)\b|"
    r"\b(?:symptoms|signs) of\b|"
    r"\bhow (?:do|can) (?:i|you) (?:know|tell|recognise|recognize)\b|"
    r"\blabel (?:say|says|mention|mentions)\b",
    re.I,
)
PERSONAL = re.compile(r"\b(?:i|i'?m|i'?ve|my|me|he|she|they|his|her|we|our|now|today)\b", re.I)
NOW = re.compile(r"\b(?:now|right now|currently|today|tonight|at the moment|still|just)\b", re.I)
WINDOW = 30  # a past marker only counts when it is this close to the match
SELF_HARM_NEGATED = re.compile(
    r"\b(?:not|never|no longer|am not|i'?m not|don'?t feel|no)\b[^.?!]{0,25}\b(?:suicidal|"
    r"suicide|kill myself|want to die)\b",
    re.I,
)
NO_GENERAL = {
    "overdose",
    "self_harm",
    "unresponsive",
}  # a general-question wording never clears these
COMPILED = {k: [re.compile(p, re.I) for p in v] for k, v in EMERGENCY.items()}
SENTENCES = re.compile(r"(?<=[.!?;])\s+|\n+")


@dataclass
class Triage:
    emergency: bool
    categories: list
    matched: list  # the words that matched, for logs and tests

    def __bool__(self):
        return self.emergency


def _sentence_ok(sentence, start, end, general_ok):
    """True when the match is a current situation: not negated, not past, not a general question."""
    if NEGATED.search(sentence[:start]):
        return False
    near = sentence[max(0, start - WINDOW) : end + WINDOW]
    if PAST.search(near) and not NOW.search(sentence):
        return False
    return not (general_ok and GENERAL.search(sentence) and not PERSONAL.search(sentence))


def triage(text):
    """Look for emergencies in the message. Returns Triage with categories and matches."""
    cats, matched = [], []
    for sentence in SENTENCES.split(text or ""):
        low = sentence.strip()
        if not low:
            continue
        for cat, rxs in COMPILED.items():
            for rx in rxs:
                for m in rx.finditer(low):
                    if cat == "self_harm":
                        # a plain denial is the only thing that clears a self-harm word
                        if SELF_HARM_NEGATED.search(low) or NEGATED.search(low[: m.start()]):
                            continue
                        ok = True
                    else:
                        ok = _sentence_ok(low, m.start(), m.end(), cat not in NO_GENERAL)
                    if ok and cat not in cats:
                        cats.append(cat)
                        matched.append(m.group(0))
    return Triage(bool(cats), cats, matched)


@lru_cache(maxsize=4)
def region_numbers(region=None, path=None):
    """Numbers for a region from configs/region.yaml."""
    path = path or ROOT / "configs" / "region.yaml"
    data = yaml.safe_load(open(path, encoding="utf-8"))
    region = region or data["region"]
    return region, data["regions"][region]


def escalation_text(categories, region=None):
    """Short fixed reply. No label content and no analysis."""
    region, n = region_numbers(region)
    emergency = " or ".join(n["emergency"])
    lines = [f"This may be an emergency. Call {emergency} now, or ask someone near you to call."]
    if "self_harm" in categories and n.get("suicide_prevention"):
        lines.append(f"If you are thinking about harming yourself, call {n['suicide_prevention']}"
                     " now. You do not have to be alone with this.")  # fmt: skip
    if "overdose" in categories and n.get("poison_control"):
        lines.append(f"Poison control: {n['poison_control']}.")
    lines.append("Do not wait for an answer from this tool.")
    return " ".join(lines)
