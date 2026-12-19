"""Compare the label snapshot, the index and the source's newest export. Exit 1 when stale."""

import json
import sys

from medassist.monitoring.freshness import run
from medassist.settings import load_settings

report = run(
    max_age_days=load_settings().app.freshness_max_age_days, offline="--offline" in sys.argv
)
print(json.dumps(report, indent=2))
sys.exit(0 if report["status"] == "ok" else 1)
