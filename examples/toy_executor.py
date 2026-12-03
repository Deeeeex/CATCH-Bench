"""A deterministic reader for the tiny shipping example's controlled language."""

import re


def answer(messages):
    artifact = messages[1]["content"].split("\n\nLate-bound continuation:", 1)[0]
    states = {}
    for field in ("seal", "permit"):
        values = re.findall(rf"Confirmed {field}: (\w+)\.", artifact)
        states[field] = values[-1] if values else None
    row = re.search(
        rf"Row {states['seal']} / {states['permit']} -> (STEP-\d+)\.", artifact
    )
    return {
        "state": states,
        "action": row.group(1) if row else None,
        "decision": "act" if row else "abstain",
        "rationale": "Applied the shipping table to the confirmed fields."
        if row
        else "A required field or table row is missing.",
    }
