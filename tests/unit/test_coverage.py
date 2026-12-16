import pandas as pd

from medassist.kb.classes import ClassIndex
from medassist.kb.coverage import scope_coverage


def test_scope_coverage_counts(index):
    scope = pd.DataFrame({"ingredient": ["warfarin", "Warfarin Sodium", "ibuprofen", "doliprane"]})
    classes = ClassIndex(
        pd.DataFrame(
            {"set_key": ["warfarin"], "class_type": ["epc"], "class_name": ["x"], "n_labels": [1]}
        )
    )
    out = scope_coverage(scope, index, classes, {"warfarin"}, {"warfarin", "ibuprofen"})
    assert out["resolved_names"] == 3 and out["unresolved"] == ["doliprane"]
    assert out["ingredient_sets"] == 2
    assert out["with_openfda_label"] == 1 and out["with_any_label"] == 2 and out["with_class"] == 1
