"""Standard texts. Each has an id with a version suffix; change the text by adding a new id."""

DISCLAIMERS = {
    "standard_v1": (
        "MedAssist is an information tool built from public drug labels and a public "
        "interaction database. It cannot see your full medical record and is not a substitute "
        "for a pharmacist or doctor. Do not start, stop or change any medicine because of this "
        "result without talking to your prescriber or pharmacist."
    ),
    "no_concern_v1": (
        "No specific concern was found in the sources listed below. This is not a guarantee "
        "of safety."
    ),
}
DEFAULT_DISCLAIMER = "standard_v1"

# Always listed beside a result (spec section 13.1)
NOT_CHECKED_ALWAYS = [
    "dosing",
    "over-the-counter products outside the index",
    "supplements and herbal products",
    "food and alcohol, unless a label sentence covers them",
    "genetic factors",
    "laboratory values",
]

HEADLINES = {
    "EMERGENCY": "This may be an emergency.",
    "SERIOUS_CONCERN": (
        "A serious concern was found. Talk to a pharmacist or prescriber before using these "
        "together or before relying on this result."
    ),
    "CAUTION": "A point needing caution was found. Talk to a pharmacist or prescriber about it.",
    "POSSIBLE_CONCERN": (
        "A possible concern was found. It is worth asking a pharmacist or prescriber."
    ),
    "NO_CONCERN_FOUND": DISCLAIMERS["no_concern_v1"],
    "UNABLE_TO_ASSESS": (
        "I could not assess this fully, so I cannot give a result. The reasons are listed below."
    ),
}
