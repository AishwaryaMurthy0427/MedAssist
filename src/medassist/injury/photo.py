"""Photo pointers for the injury check: a local vision model answers fixed yes/no questions.

The answers can only point to questions. They never answer a question, never change the level,
and the model is never asked whether a wound is healing or infected. The photo is resized and
re-encoded in memory (which drops metadata such as the location), sent to the local Ollama
server, and never written to disk or logged. Only the yes/no findings are kept in memory, keyed
by a hash of the photo, so that sending the same photo again with new answers is quick.
"""

import base64
import binascii
import hashlib
import io
import re
import time
from collections import OrderedDict
from dataclasses import dataclass, field

import requests

DEFAULT_MODEL = "moondream:1.8b"
MAX_BYTES = 8 * 1024 * 1024  # a policy choice: phone photos are usually smaller
MAX_PIXELS = 40_000_000
MAX_SIDE = 768  # a policy choice: enough detail for the questions, quicker on a CPU
FORMATS = {"JPEG", "PNG"}
CACHE_SIZE = 32
GATE = "is_wound"
QUESTIONS = {  # moondream mostly answers "Yes, ..." or "No, ..." to a plain question
    GATE: "Is there a wound, cut, graze or other injury on the skin in this image?",
    "heavy_bleeding": "Is there a lot of blood in this image?",
    "object": "Is there an object such as glass, metal or wood stuck in the wound?",
    "dirt": "Is there dirt, soil or gravel in the wound?",
    "pus": "Is there yellow or green pus in the wound?",
    "redness": "Is the skin around the wound red?",
    "swelling": "Is the skin around the wound swollen?",
    "gaping": "Are the edges of the wound wide apart?",
}
WORD = re.compile(r"[a-z']+")
NEGATIVE = {"no", "not", "isn't", "aren't", "without", "none", "nothing"}
WOUND_WORDS = {"wound", "wounds", "cut", "cuts", "graze", "grazes", "injury", "injuries",
               "scratch", "scratches", "laceration", "abrasion", "scrape", "gash"}  # fmt: skip
ANSWER_WORDS = 12  # only the start of an answer is read


class PhotoError(ValueError):
    """The upload is not a photo this check accepts. The message is safe to show."""


@dataclass
class PhotoResult:
    status: str  # used | not_wound | unclear | failed
    cues: tuple = ()  # questions answered yes, besides the wound question
    model: str | None = None
    detail: str = ""  # fixed text when the check failed
    answers: dict = field(default_factory=dict)  # question id -> True, False or None
    ms: float = 0.0
    cached: bool = False


def decode(text):
    """Bytes of a base64 photo, refusing anything that is not base64 or is too large."""
    if len(text or "") > MAX_BYTES * 4 // 3 + 4:
        raise PhotoError("the photo is larger than 8 MB")
    try:
        data = base64.b64decode(text or "", validate=True)
    except (binascii.Error, ValueError) as err:
        raise PhotoError("the photo is not valid base64") from err
    if not data:
        raise PhotoError("the photo is empty")
    return data


def prepare(data):
    """JPEG bytes of the photo, at most MAX_SIDE pixels on a side, with no metadata."""
    from PIL import Image, ImageOps, UnidentifiedImageError

    if len(data) > MAX_BYTES:
        raise PhotoError("the photo is larger than 8 MB")
    try:
        with Image.open(io.BytesIO(data)) as im:
            if im.format not in FORMATS:
                raise PhotoError("only JPEG and PNG photos are accepted")
            if im.width * im.height > MAX_PIXELS:
                raise PhotoError("the photo has too many pixels")
            out = ImageOps.exif_transpose(im).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as err:
        raise PhotoError("the file could not be read as a photo") from err
    out.thumbnail((MAX_SIDE, MAX_SIDE))
    buf = io.BytesIO()
    out.save(buf, "JPEG", quality=90)
    return buf.getvalue()


def yes_no(text, nouns=None):
    """True or False from the start of an answer, None when it says neither.

    "Yes"/"No" as the first word decides. Otherwise a negative word means False, and, when
    nouns are given, naming one of them without a negative word means True.
    """
    words = WORD.findall((text or "").lower().replace("\u2019", "'"))[:ANSWER_WORDS]
    if not words:
        return None
    if words[0] in ("yes", "no"):
        return words[0] == "yes"
    if NEGATIVE & set(words):
        return False
    if nouns and nouns & set(words):
        return True
    return None


class OllamaVision:
    """One question about one image through the local Ollama server."""

    def __init__(self, model=DEFAULT_MODEL, host="http://localhost:11434", timeout=180.0):
        self.model, self.host, self.timeout = model, host.rstrip("/"), timeout

    def available(self):
        try:
            r = requests.get(f"{self.host}/api/tags", timeout=2)
            names = {m["name"] for m in r.json().get("models", [])}
            return self.model in names or f"{self.model}:latest" in names
        except (requests.RequestException, ValueError):
            return False

    def ask(self, image_b64, question):
        body = {"model": self.model, "prompt": question, "images": [image_b64],
                "stream": False, "keep_alive": "10m",
                "options": {"temperature": 0, "num_predict": 16, "seed": 7}}  # fmt: skip
        r = requests.post(f"{self.host}/api/generate", json=body, timeout=self.timeout)
        r.raise_for_status()
        return r.json().get("response", "")


class PhotoChecker:
    """Runs the fixed questions on a prepared photo. model is OllamaVision or a stand-in."""

    def __init__(self, model):
        self.model = model
        self.cache = OrderedDict()

    def check(self, jpeg):
        key = hashlib.sha256(jpeg).hexdigest()
        if key in self.cache:
            self.cache.move_to_end(key)
            hit = self.cache[key]
            return PhotoResult(hit.status, hit.cues, hit.model, hit.detail, dict(hit.answers),
                               0.0, True)  # fmt: skip
        result = self._run(jpeg)
        if result.status != "failed":
            self.cache[key] = result
            while len(self.cache) > CACHE_SIZE:
                self.cache.popitem(last=False)
        return result

    def _run(self, jpeg):
        start = time.perf_counter()
        name = getattr(self.model, "model", None)
        image = base64.b64encode(jpeg).decode("ascii")
        answers = {}
        try:
            answers[GATE] = yes_no(self.model.ask(image, QUESTIONS[GATE]), WOUND_WORDS)
            if answers[GATE] is True:
                for qid, question in QUESTIONS.items():
                    if qid != GATE:
                        answers[qid] = yes_no(self.model.ask(image, question))
        except (requests.RequestException, ValueError, KeyError):
            return PhotoResult("failed", (), name, "the local photo model did not answer",
                               answers, (time.perf_counter() - start) * 1000)  # fmt: skip
        ms = (time.perf_counter() - start) * 1000
        if answers[GATE] is None:
            return PhotoResult("unclear", (), name, "", answers, ms)
        if answers[GATE] is False:
            return PhotoResult("not_wound", (), name, "", answers, ms)
        cues = tuple(q for q, a in answers.items() if q != GATE and a is True)
        return PhotoResult("used", cues, name, "", answers, ms)


def unavailable(model_name):
    """The result when no photo model can be reached."""
    return PhotoResult("failed", (), model_name, "the photo model is not available")
