"""
Loan Processing: model extraction, scoring and switch routing
==============================================================

The intake state asks the model to extract typed fields from a free text
application. Function steps then score the risk, ``switch`` routes on the
decision, and the applicant is notified.

Flow:
  intake -> credit_check -> assess_risk -> decide
    approved | review -> documentation -> notify
    denied            -> notify

Run:
    export LLM_MODEL=ollama_chat/<your-model>
    python examples/workflows/loan_processing/run.py
"""

import os
import sys

from fsm_llm.core.codes import Status
from fsm_llm.workflows.builder import Workflow

APPLICATION = """
I am Sarah Mitchell. I have worked full-time at Cascade Technologies for 4 years
and earn $92,000 per year. I ask for a personal loan of $35,000 for a kitchen
remodel, repaid over 60 months. I still owe $12,500 on an auto loan.
"""

FIELDS = {
    "applicant_name": ("str", "the applicant's full name"),
    "annual_income": ("int", "the yearly salary in dollars, digits only"),
    "loan_amount_requested": ("int", "the loan amount in dollars, digits only"),
    "loan_purpose": ("str", "what the loan is for"),
    "loan_term_months": ("int", "the repayment period in months"),
    "existing_debts": ("int", "the outstanding debt in dollars, digits only"),
}

# What the institution already knows: the bureau and account records.
RECORDS = {"reported_score": 720, "years_employed": 4, "monthly_rent": 1800}

INTAKE = {
    "conversation": {
        "response_instructions": "",
        "field_extractions": [
            {
                "field_name": name,
                "field_type": kind,
                "context_keys": ["application"],
                "extraction_instructions": f"Extract '{name}', {meaning}, from the "
                "'application' text in the context.",
            }
            for name, (kind, meaning) in FIELDS.items()
        ],
    }
}


def credit_check(reported_score: int) -> dict:
    score = min(850, reported_score + 15)
    print(f"  [Credit] bureau score {score}")
    return {"bureau_score": score}


def assess_risk(
    annual_income: int,
    loan_amount_requested: int,
    existing_debts: int,
    bureau_score: int,
    years_employed: int,
    monthly_rent: int,
) -> dict:
    income = float(annual_income)
    dti = (float(existing_debts) / 36 + monthly_rent) / (income / 12) * 100
    lti = float(loan_amount_requested) / income * 100
    risk = 50 - min(20, (bureau_score - 600) / 10) - min(10, years_employed * 2)
    risk = max(0, min(100, risk + max(0, dti - 30) + max(0, lti - 40)))
    if risk <= 30 and bureau_score >= 700:
        decision = "approved"
    else:
        decision = "review" if risk <= 60 else "denied"
    print(f"  [Risk] score {risk:.1f}/100, DTI {dti:.1f}%: {decision}")
    return {
        "risk_score": round(risk, 1),
        "approval_decision": decision,
        "rate_pct": round(5.5 + risk / 20, 2),
    }


def documentation(
    loan_amount_requested: int, rate_pct: float, loan_term_months: int
) -> dict:
    rate = rate_pct / 1200
    months = int(loan_term_months)
    growth = (1 + rate) ** months
    payment = float(loan_amount_requested) * rate * growth / (growth - 1)
    print(f"  [Documents] agreement prepared, ${payment:.2f} per month")
    return {"monthly_payment": round(payment, 2)}


def notify(applicant_name: str, approval_decision: str) -> dict:
    print(f"  [Notify] {applicant_name}: your application is {approval_decision}")
    return {"notification_sent": True}


def build_flow() -> Workflow:
    scored = ["annual_income", "loan_amount_requested", "existing_debts"]
    return (
        Workflow("loan_processing", "Process a loan application")
        .state("intake", INTAKE)
        .step(
            "credit_check",
            credit_check,
            takes=["reported_score"],
            gives=["bureau_score"],
        )
        .step(
            "assess_risk",
            assess_risk,
            takes=[*scored, "bureau_score", "years_employed", "monthly_rent"],
            gives=["risk_score", "approval_decision", "rate_pct"],
        )
        .switch(
            "decide",
            "approval_decision",
            {"approved": "documentation", "review": "documentation"},
            default="notify",
        )
        .step(
            "documentation",
            documentation,
            takes=["loan_amount_requested", "rate_pct", "loan_term_months"],
            gives=["monthly_payment"],
        )
        .step(
            "notify",
            notify,
            takes=["applicant_name", "approval_decision"],
            gives=["notification_sent"],
        )
    )


def main():
    model = os.environ.get("LLM_MODEL")
    if not (model or "").strip():
        sys.exit("LLM_MODEL is not set: export it (for example ollama_chat/<model>).")

    result = build_flow().run({"application": APPLICATION, **RECORDS}, model=model)
    print(f"\nWorkflow status: {result.status.value}")

    checks = {"workflow_completed": result.status is Status.OK}
    decided = ["risk_score", "approval_decision", "monthly_payment"]
    for key in [*FIELDS, *decided, "notification_sent"]:
        checks[key] = result.outputs.get(key)
    extracted = 0
    for key, value in checks.items():
        ok = value not in (None, False, "")
        extracted += ok
        status = "EXTRACTED" if ok else "MISSING"
        print(f"  {key:25s}: {str(value)[:40]:40s} [{status}]")
    print(f"\nExtraction rate: {extracted}/{len(checks)}")


if __name__ == "__main__":
    main()
