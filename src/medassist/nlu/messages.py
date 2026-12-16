"""Fixed replies for requests the tool does not handle."""

MESSAGES = {
    "dose": (
        "I cannot work out or adjust doses. Please ask your pharmacist or prescriber "
        "how much to take."
    ),
    "change_treatment": (
        "I cannot advise you to start, stop or change a medicine. Please talk to your "
        "pharmacist or prescriber before making any change."
    ),
    "diagnosis": (
        "I cannot diagnose conditions or explain symptoms. If you are worried about "
        "symptoms, please speak to a doctor or pharmacist."
    ),
    "recommendation": (
        "I cannot recommend or prescribe a medicine. I can check medicines you already "
        "take or are considering against the label and interaction data."
    ),
    "other_person": (
        "I describe one person at a time, the person taking the medicines, and I can only "
        "check them with their own details. If this is for someone else, ask a pharmacist "
        "who can see their full record."
    ),
    "no_drug": (
        "I could not find a medicine name in your message. Please tell me which "
        "medicines you take or want to ask about."
    ),
}
