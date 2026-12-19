"""Write thumbs-down ratings as candidate gold cases to data/feedback_candidates.jsonl."""

from medassist.monitoring.feedback import export

rows = export()
print(f"{len(rows)} candidate(s) written to data/feedback_candidates.jsonl")
print("They are not added to any gold set. Reproduce each case, then decide.")
