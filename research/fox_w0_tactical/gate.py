"""Admission gate for a learned-model tactical controller selector."""


def admit(evidence: dict) -> dict:
    rules = {
        "causal_model": evidence.get("causal_model") is True,
        "alternative_defined": evidence.get("alternative_defined") is True,
        "learned_value": bool(evidence.get("value_checkpoint")),
        "value_calibrated": evidence.get("value_calibrated") is True,
        "reliability_defined": evidence.get("reliability_defined") is True,
        "latency_budget": float(evidence.get("latency_p99_ms", float("inf")))
                          <= float(evidence.get("latency_budget_ms", 0.0)),
    }
    failed = [key for key, value in rules.items() if not value]
    return {"status": "PASS" if not failed else "STOP", "rules": rules, "failed": failed}
