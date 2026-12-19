"""Plain templates: the explanation used when no model is configured or the model's text fails."""


def explain(resp):
    """Text built from the flags only: each line cites a flag id and its source."""
    lines = []
    for f in resp.flags:
        src = f.evidence[0] if f.evidence else None
        where = (f" Source: {src.source}, {src.section or src.record}, {src.source_updated}."
                 if src else "")  # fmt: skip
        lines.append(f"[{f.id}] {f.why_flagged}{where} {f.suggested_action}")
        for note in f.notes:
            lines.append(f"[{f.id}] Note: {note}")
    if resp.incomplete_reasons:
        lines.append("Not complete: " + "; ".join(resp.incomplete_reasons) + ".")
    return "\n".join(lines)
