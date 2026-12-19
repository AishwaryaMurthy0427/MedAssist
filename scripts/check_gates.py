"""Compare data/eval/latest.json with eval/thresholds.json. Exit 1 if any gate fails.

make gates                       check the last `make eval` run
uv run python scripts/check_gates.py --record   write the thresholds from the last run
"""

import datetime as dt
import json
import sys

from medassist.eval import gates

LATEST = gates.ROOT / "data" / "eval" / "latest.json"


def main():
    if not LATEST.exists():
        raise SystemExit("no results yet: run `make eval` first")
    run = json.loads(LATEST.read_text())
    if "--record" in sys.argv:
        old = gates.load() if gates.THRESHOLDS.exists() else {}
        new = {
            "recorded": dt.date.today().isoformat(),
            "note": "Recorded from a measured run. Change a threshold only on purpose, "
            "with a reason in the commit message.",
            "meta": run["meta"],
            "gates": gates.record(run["metrics"]),
            "ci": old.get("ci", {}),
        }  # fmt: skip
        gates.THRESHOLDS.write_text(json.dumps(new, indent=2) + "\n", encoding="utf-8")
        print(f"thresholds written to {gates.THRESHOLDS}")
        return
    cfg = gates.load()
    bad = gates.check(run["metrics"], cfg["gates"])
    for name, rule in cfg["gates"].items():
        value = run["metrics"].get(name)
        flag = "FAIL" if any(b[0] == name for b in bad) else "ok"
        print(f"{flag:<5}{name:<28}{value!s:<12}{rule}")
    if bad:
        raise SystemExit(f"{len(bad)} gate(s) failed")
    print("all gates passed")


if __name__ == "__main__":
    main()
