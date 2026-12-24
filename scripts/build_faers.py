"""Load the downloaded FAERS quarters, build the signal table and the report feature table.

uv run python scripts/build_faers.py [--skip-load] [--skip-signals]
"""

import sys

from medassist.nlu.parser import rule_parser
from medassist.signals import build, features, load

if "--skip-load" not in sys.argv:
    print("loaded", load.build())
normalizer = rule_parser().n
if "--skip-signals" not in sys.argv:
    print("signals", build.build_signals(normalizer=normalizer, snapshot=load.newest_snapshot()))
print("features", features.build_features(normalizer=normalizer))
