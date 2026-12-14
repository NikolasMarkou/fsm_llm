"""
Parallel Workflow Steps: concurrent fetches, then a summary
============================================================

``Workflow.parallel`` writes one FSM state that runs its functions at once and
merges their keys when all of them succeeded. No model is called.

Run:
    python examples/workflows/parallel_steps/run.py
"""

import asyncio
import time

from fsm_llm.core.codes import Status
from fsm_llm.workflows.builder import Workflow


async def fetch_weather(city: str) -> dict:
    await asyncio.sleep(0.5)  # simulated network delay
    return {"weather_data": f"{city}: 22C, sunny"}


async def fetch_news(topic: str) -> dict:
    await asyncio.sleep(0.5)
    return {"news_data": f"{topic}: 3 articles found"}


async def fetch_events(city: str) -> dict:
    await asyncio.sleep(0.5)
    return {"events_data": f"{city}: 5 upcoming events"}


def summarize(weather_data: str, news_data: str, events_data: str) -> dict:
    return {"summary": f"{weather_data} | {news_data} | {events_data}"}


DATA = ["weather_data", "news_data", "events_data"]


def main():
    flow = (
        Workflow("parallel_fetch", "Fetch three sources at once, then summarize")
        .parallel(
            "fetch_all",
            [
                ("weather", fetch_weather, ["city"], ["weather_data"]),
                ("news", fetch_news, ["topic"], ["news_data"]),
                ("events", fetch_events, ["city"], ["events_data"]),
            ],
        )
        .step("summarize", summarize, takes=DATA, gives=["summary"])
    )
    started = time.monotonic()
    result = flow.run({"city": "London", "topic": "technology"})
    print(f"Workflow status: {result.status.value}")
    print(f"Execution time: {time.monotonic() - started:.2f}s (three 0.5s fetches)")
    print(f"Summary: {result.outputs.get('summary')}\n")

    checks = {"workflow_completed": result.status is Status.OK}
    checks.update({key: result.outputs.get(key) for key in [*DATA, "summary"]})
    extracted = 0
    for key, value in checks.items():
        ok = value not in (None, False, "")
        extracted += ok
        status = "EXTRACTED" if ok else "MISSING"
        print(f"  {key:25s}: {str(value)[:40]:40s} [{status}]")
    print(f"\nExtraction rate: {extracted}/{len(checks)}")


if __name__ == "__main__":
    main()
