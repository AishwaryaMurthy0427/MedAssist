"""Measure the rule parser on the real KB: latency and false positives on ordinary sentences."""

import statistics
import time

from medassist.nlu.parser import rule_parser

ORDINARY = [
    "What time does the pharmacy open on Sunday?",
    "My father went to the hospital last week and I want to book a visit.",
    "I would like to know more about how medicine labels are written.",
    "Please tell me what a side effect is.",
    "Can you help me understand this page?",
    "I feel tired and I want some advice about sleeping better.",
    "The weather is hot today and I am drinking water.",
    "Thank you, that was clear.",
    "How long does a visit to the clinic usually take?",
    "I am looking for a guide on healthy eating.",
    "Where can I find the opening hours of the local store?",
    "My sister is travelling to Spain in October.",
    "Could you explain what the warning section of a label is?",
    "I walked to the shop this morning and bought some bread.",
    "What does the word dosage mean in plain language?",
    "I am worried about my exam results next week.",
    "Is there a way to export this conversation?",
    "My neighbour has a new dog and it barks at night.",
    "Please summarise how this tool works.",
    "We are planning a family dinner on Friday.",
]
REAL = [
    "Can I take Advil with Coumadin if I have a history of stomach ulcer?",
    "I take warfarin, lisinopril and metformin. I have kidney disease and I am pregnant.",
    "Can I take Tylenol with Zoloft?",
    "I take Lipitor and Plavix and Prilosec",
    "I'm allergic to penicillin. Can I take amoxicillin?",
]

parser = rule_parser()
for t in REAL:
    parser.parse(t)
times = []
for _ in range(40):
    for t in REAL:
        s = time.perf_counter()
        parser.parse(t)
        times.append((time.perf_counter() - s) * 1000)
times.sort()
flagged = []
for t in ORDINARY:
    r = parser.parse(t)
    if r.drugs_asked or r.profile_delta.current_meds or r.profile_delta.conditions or r.unresolved:
        flagged.append(t)
p95 = times[int(0.95 * len(times))]
print(f"parses {len(times)}  median {statistics.median(times):.1f} ms  p95 {p95:.1f} ms")
print(f"ordinary sentences {len(ORDINARY)}  flagged {len(flagged)}")
for t in flagged:
    print("  flagged:", t)
