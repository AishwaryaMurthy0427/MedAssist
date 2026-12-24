"""FastAPI service. It holds one pipeline and, for /ask, short-lived in-memory sessions."""

import datetime
import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from medassist.api.queries import drug_info, signal_info
from medassist.api.schemas import (
    AskRequest,
    AskResponse,
    CheckRequest,
    FeedbackRequest,
    InjuryRequest,
    TriageRequest,
)  # fmt: skip
from medassist.injury import photo as injury_photo
from medassist.injury.check import check as injury_check
from medassist.injury.check import questions as injury_questions
from medassist.injury.response import InjuryResponse
from medassist.nlu.profile import SessionProfile
from medassist.nlu.schemas import (
    ConditionRef,
    Intent,
    ParsedRequest,
    PatientProfile,
    ResolvedDrug,
    UnresolvedItem,
)  # fmt: skip
from medassist.safety import guards
from medassist.safety.response import CheckResponse

ROOT = Path(__file__).resolve().parents[3]
VERSION = "0.8.0"
MAX_SESSIONS, SESSION_TTL = 200, 3600.0
SEVERITY_RANK = {"SERIOUS": 0, "MODERATE": 1, "MINOR": 2, "UNKNOWN": 3}
log = logging.getLogger("medassist.api")


def profile_from_input(n, p):
    """(PatientProfile, unresolved items) from names typed into a form."""
    out, lost = PatientProfile(age_group=p.age_group, sex=p.sex, pregnancy=p.pregnancy,
                               lactation=p.lactation), []  # fmt: skip
    for text in p.conditions:
        got = n.condition(text)
        (out.conditions if isinstance(got, ConditionRef) else lost).append(got)
    for text in p.allergies:
        got = n.allergen(text)
        (out.allergies if isinstance(got, ResolvedDrug) else lost).append(got)
    for text in p.current_meds:
        got = n.drug(text)
        (out.current_meds if isinstance(got, ResolvedDrug) else lost).append(got)
    renal, hepatic = n.organ_status(out.conditions)
    out.renal_status, out.hepatic_status = renal or p.renal_status, hepatic or p.hepatic_status
    return out, [x for x in lost if isinstance(x, UnresolvedItem)]


class Sessions:
    def __init__(self, normalizer):
        self.n, self.items = normalizer, {}

    def get(self, sid):
        now = time.time()
        self.items = {k: v for k, v in self.items.items() if now - v[1] < SESSION_TTL}
        if sid and sid in self.items:
            session = self.items[sid][0]
        else:
            sid, session = uuid.uuid4().hex, SessionProfile(self.n)
            if len(self.items) >= MAX_SESSIONS:
                self.items.pop(min(self.items, key=lambda k: self.items[k][1]))
        self.items[sid] = (session, now)
        return sid, session


def build_photo_checker():
    """The photo checker from configs/app.yaml, or None when photos are turned off."""
    from medassist.settings import load_settings

    cfg = load_settings().app
    name = os.environ.get("MEDASSIST_VISION_MODEL", cfg.vision_model or "")
    if not name:
        return None
    host = os.environ.get("MEDASSIST_LLM_HOST") or cfg.llm_host
    return injury_photo.PhotoChecker(injury_photo.OllamaVision(name, host, cfg.vision_timeout))


def create_app(pipeline=None, info=None, feedback_path=None, log_path=None, triage_dir=None,
               photo_checker=None):  # fmt: skip
    """pipeline, info and photo_checker are given in tests; otherwise they are built on start-up
    (the photo checker on the first photo)."""
    state = {"pipeline": pipeline, "info": info or {"mode": "deterministic", "model": None},
             "sessions": None}  # fmt: skip
    if photo_checker is not None:
        state["photo"] = photo_checker
    feedback_path = Path(feedback_path or ROOT / "data" / "feedback.jsonl")
    log_path = Path(log_path or ROOT / "data" / "logs" / "requests.jsonl")

    @asynccontextmanager
    async def lifespan(app):
        if state["pipeline"] is None:
            from medassist.llm.factory import build_pipeline

            state["pipeline"], state["info"] = build_pipeline()
        state["sessions"] = Sessions(state["pipeline"].normalizer)
        yield

    app = FastAPI(title="MedAssist", version=VERSION, lifespan=lifespan)

    def pipe():
        if state["pipeline"] is None:
            raise HTTPException(503, "the pipeline is not loaded")
        if state["sessions"] is None:
            state["sessions"] = Sessions(state["pipeline"].normalizer)
        return state["pipeline"]

    @app.middleware("http")
    async def request_id(request: Request, call_next):
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex
        request.state.request_id = rid
        start = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            log.exception("unhandled error request_id=%s path=%s", rid, request.url.path)
            response = JSONResponse({"detail": "internal error", "request_id": rid}, 500)
        ms = (time.perf_counter() - start) * 1000
        response.headers["x-request-id"] = rid
        log.info("request_id=%s %s %s %s %.0fms", rid, request.method, request.url.path,
                 response.status_code, ms)  # fmt: skip
        return response

    def append_log(request_id, rec):
        rec["request_id"] = request_id
        rec["date"] = datetime.date.today().isoformat()  # the day only, no time
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    def write_log(request_id, text, resp, ms):
        top = min((f.severity for f in resp.flags), key=SEVERITY_RANK.get, default=None)
        extra = {"n_drugs": len(resp.recognized_drugs), "n_unresolved": len(resp.unresolved),
                 "n_flags": len(resp.flags), "top_severity": top,
                 "explanation_source": resp.explanation_source,
                 "mode": state["info"]["mode"]}  # fmt: skip
        rec = guards.log_record(text, resp.intent, resp.verdict, {f.type for f in resp.flags}, ms,
                                extra=extra)  # fmt: skip
        append_log(request_id, rec)

    def run(request, text, session, extra=None):
        start = time.perf_counter()
        resp: CheckResponse = pipe().answer(text, session, extra)
        resp.request_id = request.state.request_id
        write_log(resp.request_id, text, resp, (time.perf_counter() - start) * 1000)
        return resp

    @app.post("/check", response_model=CheckResponse)
    def check(body: CheckRequest, request: Request):
        n = pipe().normalizer
        session, extra = SessionProfile(n), None
        if body.profile:
            given, extra = profile_from_input(n, body.profile)
            session.forced_renal, session.forced_hepatic = given.renal_status, given.hepatic_status
            session.apply(ParsedRequest(intent=Intent.LABEL_QUESTION, profile_delta=given,
                                        free_text=""))  # fmt: skip
        return run(request, body.message, session, extra)

    @app.post("/ask", response_model=AskResponse)
    def ask(body: AskRequest, request: Request):
        sid, session = state["sessions"].get(body.session_id) if pipe() else (None, None)
        resp = run(request, body.message, session)
        return AskResponse(session_id=sid, needs_clarification=bool(resp.questions),
                           questions=resp.questions, response=resp)  # fmt: skip

    @app.get("/injury/questions")
    def injury_question_list():
        """The warning-sign questions, the emergency numbers and whether photos are on."""
        out = injury_questions(getattr(state["pipeline"], "region", None))
        if "photo" in state:
            model = getattr(state["photo"].model, "model", None) if state["photo"] else None
        else:
            from medassist.settings import load_settings

            model = os.environ.get("MEDASSIST_VISION_MODEL", load_settings().app.vision_model)
        out["photo"] = {"model": model or None, "max_mb": injury_photo.MAX_BYTES // 2**20,
                        "formats": sorted(injury_photo.FORMATS)}  # fmt: skip
        return out

    @app.post("/injury", response_model=InjuryResponse)
    def injury(body: InjuryRequest, request: Request):
        """Warning signs for a cut, graze or other small wound, from the NHS and MedlinePlus.

        Rules on the answers decide the level. A photo only points to questions: it never
        answers one and never lowers the level. The photo is not stored and not logged.
        """
        start = time.perf_counter()
        photo = None
        if body.photo_base64:
            try:
                jpeg = injury_photo.prepare(injury_photo.decode(body.photo_base64))
            except injury_photo.PhotoError as err:
                raise HTTPException(422, str(err)) from None
            if "photo" not in state:
                state["photo"] = build_photo_checker()
            checker = state["photo"]
            photo = checker.check(jpeg) if checker else injury_photo.unavailable(None)
            del jpeg
        region = getattr(state["pipeline"], "region", None)
        try:
            resp = injury_check(body.message, body.answers, photo, region=region)
        except ValueError as err:
            raise HTTPException(422, str(err)) from None
        resp.request_id = request.state.request_id
        extra = {"n_signs_raised": len(resp.reasons), "n_open": len(resp.open_questions),
                 "n_photos": int(photo is not None),
                 "photo_status": photo.status if photo else None,
                 "mode": state["info"]["mode"]}  # fmt: skip
        ms = (time.perf_counter() - start) * 1000
        append_log(resp.request_id, guards.log_record(body.message, "INJURY", resp.level, set(),
                                                      ms, extra=extra))  # fmt: skip
        return resp

    @app.get("/drug/{ingredient}")
    def drug(ingredient: str):
        return drug_info(pipe(), ingredient)

    @app.get("/signal")
    def signal(ingredient: str, reaction: str | None = None, limit: int = 10,
               screened_only: bool = True):  # fmt: skip
        """Reported-event statistics for an ingredient (FAERS), not a safety verdict."""
        out = signal_info(pipe(), ingredient, reaction, limit, screened_only)
        if out is None:
            raise HTTPException(503, "the signal table has not been built")
        return out

    @app.post("/triage")
    def triage_report(body: TriageRequest):
        """Priority score for an incoming report. Professional use only (MEDASSIST_PROFESSIONAL=1).

        The champion model answers. The challenger scores the same report in shadow mode: its
        number goes to a log and is never returned.
        """
        if os.environ.get("MEDASSIST_PROFESSIONAL") != "1":
            raise HTTPException(404, "not found")
        from medassist.signals import serving

        folder = Path(triage_dir) if triage_dir else serving.MODELS
        if "triage" not in state:
            state["triage"] = serving.load_pair(folder)
        champion, challenger = state["triage"]
        if champion is None:
            raise HTTPException(503, "no triage model has been trained")
        record = body.model_dump()
        if record.get("ps_ingredient"):
            got = pipe().normalizer.drug(record["ps_ingredient"][:200])
            record["ps_ingredient"] = None if isinstance(got, UnresolvedItem) else got.set_key
        score = champion.score([record])[0]
        if challenger is not None:
            serving.shadow_log(score, challenger.score([record])[0], folder / "shadow.jsonl")
        return {
            "report_priority": round(score, 4),
            "meaning": serving.NOTE,
            "model": champion.meta.get("algorithm"),
            "trained": champion.meta.get("trained"),
        }

    @app.post("/feedback")
    def feedback(body: FeedbackRequest):
        rec = {"request_id": body.request_id, "rating": body.rating,
               "comment": guards.redact(body.comment or ""), "time": time.time()}  # fmt: skip
        feedback_path.parent.mkdir(parents=True, exist_ok=True)
        with feedback_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        return {"status": "stored"}

    @app.get("/health")
    def health():
        ok = state["pipeline"] is not None
        return {"status": "ok" if ok else "loading", "mode": state["info"]["mode"],
                "pipeline_loaded": ok, "llm_note": state["info"].get("reason", "")}  # fmt: skip

    @app.get("/version")
    def version():
        p = state["pipeline"]
        return {"version": VERSION, "mode": state["info"]["mode"], "model": state["info"]["model"],
                "data_versions": p.versions if p else {}}  # fmt: skip

    return app


def app_factory():
    return create_app()
