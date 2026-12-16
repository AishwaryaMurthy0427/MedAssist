"""Cross-encoder rerank of the best fused candidates."""

from medassist.index.embed import MODELS, CrossEncoder

_model = None


def rerank(query, hits, top, model_dir=MODELS / "MedCPT-Cross-Encoder"):
    """Reorder the first `top` hits by cross-encoder score; the rest keep their order."""
    global _model
    if not hits or not query.strip():
        return hits
    if _model is None:
        _model = CrossEncoder(model_dir)
    head, tail = hits[:top], hits[top:]
    scores = _model.score(query, [h.text for h in head])
    for h, s in zip(head, scores, strict=True):
        h.rerank_score = s
    return sorted(head, key=lambda h: -h.rerank_score) + tail
