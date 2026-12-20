from bp06.prompts import openai_payload
from bp06.records import LENGTH_LEVELS
from bp06.runners.api import parse_openai


def make_rec(target_last=False):
    extras = {
        "issue": {"type": "choice", "instructions": "Main issue?", "criteria": {"fees": "Fees or interest", "fraud": "Fraud or scam"}},
        "refund": {"type": "noul", "instructions": "Is the consumer asking for money back?"},
        "length": {"type": "score", "instructions": "How long is the complaint?", "criteria": LENGTH_LEVELS},
    }
    return {"id": "x", "state": "Complaint: charged twice.", "instructions": "Which product?",
            "options": ["credit_card", "mortgage"], "criteria": {"credit_card": "Credit card", "mortgage": "Mortgage"},
            "extra_questions": extras, "target_last": target_last}


def test_payload_types_and_order():
    p = openai_payload(make_rec(), "gpt-6-luna")
    assert p["model"] == "gpt-6-luna" and p["input"] == "Complaint: charged twice."
    assert [q["name"] for q in p["questions"]] == ["target", "issue", "refund", "length"]
    assert [q["type"] for q in p["questions"]] == ["choice", "choice", "predicate", "score"]
    assert p["questions"][0]["choices"] == [{"value": "credit_card", "description": "Credit card"},
                                            {"value": "mortgage", "description": "Mortgage"}]
    assert [lv["label"] for lv in p["questions"][3]["levels"]] == ["Short", "Medium", "Long"]
    assert [q["name"] for q in openai_payload(make_rec(True), "m")["questions"]][-1] == "target"


def test_parse_answers():
    data = {"model": "gpt-6-luna", "usage": {"input_tokens": 99}, "answers": [
        {"type": "choice", "name": "target", "choice": "credit_card", "confidence": 0.9,
         "probabilities": [{"value": "credit_card", "probability": 0.9}, {"value": "mortgage", "probability": 0.1}]},
        {"type": "choice", "name": "issue", "probabilities": [{"value": "fees", "probability": 0.7}, {"value": "fraud", "probability": 0.3}]},
        {"type": "predicate", "name": "refund", "probability": 1.0},
        {"type": "refusal", "name": "length"}]}
    probs, meta = parse_openai(make_rec(), data)
    assert probs == {"credit_card": 0.9, "mortgage": 0.1}
    assert meta["extra"] == {"issue": {"fees": 0.7, "fraud": 0.3}, "refund": 1.0, "length": None}
    assert meta["model_returned"] == "gpt-6-luna" and meta["usage"]["input_tokens"] == 99
