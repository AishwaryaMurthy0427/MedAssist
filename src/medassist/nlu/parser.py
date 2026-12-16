"""One interface for text to ParsedRequest, so a model-based parser can replace the rules."""

from typing import Protocol

from medassist.kb.ingredients import KB_DIR
from medassist.nlu.fallback_rules import RuleParser
from medassist.nlu.normalize import Normalizer
from medassist.nlu.schemas import ParsedRequest, PatientProfile


class RequestParser(Protocol):
    def parse(self, text: str, profile: PatientProfile | None = None) -> ParsedRequest: ...


def rule_parser(folder=KB_DIR):
    return RuleParser(Normalizer.load(folder))
