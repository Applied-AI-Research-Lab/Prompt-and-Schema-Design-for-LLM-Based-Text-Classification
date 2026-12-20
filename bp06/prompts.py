from __future__ import annotations

QUESTION_ID = "target"
READOUT_PREFILL = "Best answer: ["


def state_text(rec: dict) -> str:
    return rec["state"]


def systemone_question(rec: dict) -> dict:
    return {"type": "choice", "instructions": rec["instructions"], "criteria": dict(rec["criteria"])}


def all_questions(rec: dict) -> dict:
    extras = rec.get("extra_questions") or {}
    target = {QUESTION_ID: systemone_question(rec)}
    order = rec.get("question_order")
    if order:
        allq = {**target, **extras}
        if sorted(order) != sorted(allq):
            raise ValueError(f"question_order does not match the questions of {rec['id']}")
        return {q: allq[q] for q in order}
    return {**extras, **target} if rec.get("target_last") else {**target, **extras}


def jev_payload(rec: dict, model: str) -> dict:
    return {"model": model, "state": state_text(rec), "questions": all_questions(rec)}


def openai_question(name: str, q: dict) -> dict:
    if q["type"] == "choice":
        return {"type": "choice", "name": name, "instructions": q["instructions"],
                "choices": [{"value": v, "description": d} for v, d in q["criteria"].items()]}
    if q["type"] == "noul":
        return {"type": "predicate", "name": name, "instructions": q["instructions"]}
    if q["type"] == "score":
        levels = [{"label": d.split(" (")[0], "description": d} for d in q["criteria"]]
        return {"type": "score", "name": name, "instructions": q["instructions"], "levels": levels}
    raise ValueError(q["type"])


def openai_payload(rec: dict, model: str) -> dict:
    return {"model": model, "input": state_text(rec),
            "questions": [openai_question(n, q) for n, q in all_questions(rec).items()]}


def clef_record(rec: dict) -> dict:
    return {"state": state_text(rec), "questions": all_questions(rec)}


def pplx_row(rec: dict) -> dict:
    return {"state": state_text(rec), "question": systemone_question(rec)}


def readout_user_prompt(rec: dict) -> str:
    lines = [f"[{i}] {opt}: {rec['criteria'][opt]}" for i, opt in enumerate(rec["options"], start=1)]
    return (
        f"{state_text(rec)}\n\n"
        f"Question: {rec['instructions']}\n\n"
        "Options:\n" + "\n".join(lines) + "\n\n"
        "Reply with the number of the single best option."
    )


def generative_user_prompt(rec: dict) -> str:
    lines = [f"- {opt}: {rec['criteria'][opt]}" for opt in rec["options"]]
    return (
        f"{state_text(rec)}\n\n"
        f"Question: {rec['instructions']}\n\n"
        "Options (use the option id before the colon):\n" + "\n".join(lines) + "\n\n"
        'Respond with JSON only: {"answer": "<option id>", "confidence": <integer 0-100, '
        "your probability that the answer is correct>}"
    )


def generative_schema(rec: dict) -> dict:
    return {
        "type": "object",
        "properties": {
            "answer": {"type": "string", "enum": list(rec["options"])},
            "confidence": {"type": "integer", "minimum": 0, "maximum": 100},
        },
        "required": ["answer", "confidence"],
        "additionalProperties": False,
    }


def verbalized_probs(answer: str | None, confidence: float | None, options: list[str]) -> dict[str, float]:
    k = len(options)
    if answer not in options or confidence is None:
        return {o: 1.0 / k for o in options}
    c = min(max(float(confidence) / 100.0, 0.0), 1.0)
    rest = (1.0 - c) / (k - 1) if k > 1 else 0.0
    return {o: (c if o == answer else rest) for o in options}
