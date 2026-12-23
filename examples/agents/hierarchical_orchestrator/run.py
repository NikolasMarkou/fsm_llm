"""
Hierarchical Orchestrator — Nested Multi-Level Delegation
==========================================================

Demonstrates a hierarchical orchestrator pattern where the top-level
orchestrator delegates to mid-level orchestrators, which in turn
delegate to specialized workers. This creates a tree of agents.

Architecture:
  Top Orchestrator
  ├── Research Lead (orchestrator)
  │   ├── Market researcher (worker)
  │   └── Technical researcher (worker)
  └── Strategy Lead (orchestrator)
      ├── SWOT analyst (worker)
      └── Recommendation writer (worker)

Run:
    export LLM_MODEL=ollama_chat/<your-model>
    python examples/agents/hierarchical_orchestrator/run.py
"""

import os
import sys

from fsm_llm.agents import Agent
from fsm_llm.core.codes import Status
from fsm_llm.core.results import RunResult


def market_researcher(subtask: str) -> RunResult:
    """Market research specialist."""
    s = subtask.lower()
    if any(kw in s for kw in ["market", "size", "growth", "trend"]):
        return RunResult(
            status=Status.OK,
            answer="Market analysis: The global electric vehicle market reached $500B in 2024, "
            "growing at 25% CAGR. China leads with 60% of sales. Battery costs dropped "
            "to $139/kWh. Key trend: solid-state batteries expected by 2027.",
        )
    if any(kw in s for kw in ["competitor", "player", "company"]):
        return RunResult(
            status=Status.OK,
            answer="Competitive landscape: Tesla (18% market share), BYD (16%), "
            "Volkswagen Group (8%), Hyundai-Kia (7%), GM (5%). "
            "New entrants: Rivian, Lucid, Chinese brands NIO and XPeng expanding globally.",
        )
    return RunResult(status=Status.OK, answer=f"Market research on: {subtask[:100]}")


def tech_researcher(subtask: str) -> RunResult:
    """Technology research specialist."""
    s = subtask.lower()
    if any(kw in s for kw in ["battery", "technology", "tech"]):
        return RunResult(
            status=Status.OK,
            answer="Technology assessment: Current lithium-ion: 250 Wh/kg. "
            "Solid-state promises 500+ Wh/kg. Charging: 350kW fast charging standard. "
            "Autonomous driving: Level 3 available, Level 4 in testing. "
            "V2G (vehicle-to-grid) becoming a revenue opportunity.",
        )
    if any(kw in s for kw in ["infrastructure", "charging"]):
        return RunResult(
            status=Status.OK,
            answer="Infrastructure: 2.7M public chargers globally. Need 14M by 2030. "
            "Gap: rural areas underserved. Ultra-fast (350kW+) only 5% of network. "
            "Home charging dominates at 80% of daily charging events.",
        )
    return RunResult(status=Status.OK, answer=f"Technical research on: {subtask[:100]}")


def swot_analyst(subtask: str) -> RunResult:
    """SWOT analysis specialist."""
    return RunResult(
        status=Status.OK,
        answer="SWOT Analysis:\n"
        "STRENGTHS: Zero emissions, lower operating costs, government incentives, "
        "technology improving rapidly.\n"
        "WEAKNESSES: High upfront cost, range anxiety, charging infrastructure gaps, "
        "battery degradation concerns.\n"
        "OPPORTUNITIES: Fleet electrification, energy storage services, "
        "autonomous EV taxis, developing market expansion.\n"
        "THREATS: Raw material supply constraints (lithium, cobalt), "
        "grid capacity limits, hydrogen fuel cell competition, policy changes.",
    )


def recommendation_writer(subtask: str) -> RunResult:
    """Strategy recommendation specialist."""
    return RunResult(
        status=Status.OK,
        answer="Strategic recommendations:\n"
        "1. INVEST in solid-state battery partnerships (2-3 year horizon)\n"
        "2. BUILD charging network in underserved regions (first-mover advantage)\n"
        "3. TARGET fleet operators for B2B sales (higher volume, predictable demand)\n"
        "4. DEVELOP V2G capabilities as differentiator\n"
        "5. PARTNER with Chinese manufacturers for cost-competitive models",
    )


def create_research_lead(model: str) -> Agent:
    """Create the research lead orchestrator."""

    def research_worker(subtask: str) -> RunResult:
        s = subtask.lower()
        if any(kw in s for kw in ["market", "competitor", "sales", "growth"]):
            return market_researcher(subtask)
        return tech_researcher(subtask)

    return Agent(
        "orchestrator",
        model=model,
        max_iterations=10,
        temperature=0.5,
        worker_factory=research_worker,
        max_workers=2,
    )


def create_strategy_lead(model: str) -> Agent:
    """Create the strategy lead orchestrator."""

    def strategy_worker(subtask: str) -> RunResult:
        s = subtask.lower()
        if any(
            kw in s for kw in ["swot", "strength", "weakness", "opportunity", "threat"]
        ):
            return swot_analyst(subtask)
        return recommendation_writer(subtask)

    return Agent(
        "orchestrator",
        model=model,
        max_iterations=10,
        temperature=0.5,
        worker_factory=strategy_worker,
        max_workers=2,
    )


def main():
    model = os.environ.get("LLM_MODEL")
    if not (model or "").strip():
        sys.exit(
            "LLM_MODEL is not set: export it (for example ollama_chat/<your-model>), "
            "or run `python scripts/eval_examples.py`, which passes it."
        )
    api_key = os.environ.get("OPENAI_API_KEY")

    if not api_key and "ollama" not in model.lower():
        print("Set OPENAI_API_KEY or use: export LLM_MODEL=ollama_chat/<your-model>")
        return

    # Create mid-level orchestrators
    research_lead = create_research_lead(model)
    strategy_lead = create_strategy_lead(model)

    # Top-level orchestrator delegates to mid-level leads
    def top_worker(subtask: str) -> RunResult:
        s = subtask.lower()
        if any(
            kw in s for kw in ["research", "market", "technology", "competitor", "data"]
        ):
            return research_lead.run(subtask)
        elif any(
            kw in s for kw in ["strategy", "swot", "recommend", "plan", "analysis"]
        ):
            return strategy_lead.run(subtask)
        else:
            return RunResult(status=Status.OK, answer=f"Delegated: {subtask[:100]}")

    top_orchestrator = Agent(
        "orchestrator",
        model=model,
        max_iterations=15,
        temperature=0.7,
        worker_factory=top_worker,
        max_workers=2,
    )

    task = (
        "Create a comprehensive strategic analysis of the electric vehicle industry. "
        "Phase 1: Research market trends, competitive landscape, and technology status. "
        "Phase 2: Perform SWOT analysis and develop strategic recommendations."
    )

    print("=" * 60)
    print("Hierarchical Orchestrator — Nested Delegation")
    print("=" * 60)
    print(f"Model: {model}")
    print("Architecture: Top -> Research Lead + Strategy Lead -> Workers")
    print(f"Task: {task[:80]}...")
    print("-" * 60)

    try:
        result = top_orchestrator.run(task)

        print(f"\nFinal Analysis:\n{result.answer}")
        print(f"\nSuccess: {result.success}")
        print(f"Iterations: {result.detail['iterations_used']}")
    except Exception as e:
        print(f"Error: {e}")
        return

    print("\n" + "=" * 60)
    print("VERIFICATION")
    print("=" * 60)
    checks = {
        "answer_present": result.answer is not None and len(str(result.answer)) > 10,
        "iterations_ok": result.detail["iterations_used"] >= 1,
        "completed": result.success,
    }
    extracted = 0
    for key, passed in checks.items():
        status = "EXTRACTED" if passed else "MISSING"
        if passed:
            extracted += 1
        print(f"  {key:25s}: {passed!s:40s} [{status}]")
    print(
        f"\nExtraction rate: {extracted}/{len(checks)} ({100 * extracted / len(checks):.0f}%)"
    )


if __name__ == "__main__":
    main()
