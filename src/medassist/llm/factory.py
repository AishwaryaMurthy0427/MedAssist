"""Build the pipeline for a mode. A model that cannot be reached means deterministic mode."""

import os

from medassist.llm.client import OllamaClient
from medassist.llm.explain import LLMExplainer
from medassist.llm.extract import LLMParser
from medassist.safety.pipeline import SafetyPipeline
from medassist.settings import load_settings


def build_pipeline(mode=None, model=None, client=None, core=None):
    """(pipeline, info). core is an existing deterministic pipeline to wrap, for tests.

    mode and model default to configs/app.yaml and the MEDASSIST_MODE and MEDASSIST_LLM_MODEL
    environment variables. info says which mode is actually running and why.
    """
    cfg = load_settings().app
    mode = mode or os.environ.get("MEDASSIST_MODE") or cfg.mode
    model = model or os.environ.get("MEDASSIST_LLM_MODEL") or cfg.llm_model
    pipe = core or SafetyPipeline.load()
    info = {"mode": "deterministic", "model": None, "reason": ""}
    if mode != "llm":
        return pipe, info
    if client is None:
        if not model:
            info["reason"] = "no model configured"
            return pipe, info
        host = os.environ.get("MEDASSIST_LLM_HOST") or cfg.llm_host
        client = OllamaClient(model, host, cfg.llm_timeout)
    if not client.available():
        info["reason"] = f"model {client.model} is not reachable"
        return pipe, info
    if cfg.llm_parser:
        pipe.parser = LLMParser(pipe.parser, client, timeout=cfg.llm_timeout)
    if cfg.llm_explainer:
        pipe.explainer = LLMExplainer(client, timeout=cfg.llm_timeout)
    pipe.step_limit = cfg.step_limit
    pipe.versions["llm"] = client.model
    return pipe, {"mode": "llm", "model": client.model, "reason": ""}
