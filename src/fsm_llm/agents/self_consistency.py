"""SelfConsistencyAgent: parallel scaling through several generations and a majority vote.

The machine is the graph template ``patterns/self_consistency.json`` run by ``PatternAgent``: ``start`` seeds
the temperatures, ``sample_all`` is a ``parallel`` state that applies the private primitive
``self_consistency_sample`` once per temperature, and ``vote`` applies ``self_consistency_vote`` to the samples
that came. Both primitives are in ``self_consistency_steps``. No handler is bound and no thread pool is owned:
the fan-out is the engine's (``aoffload_all``).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, ClassVar

from fsm_llm.agents.constants import ContextKeys, Defaults
from fsm_llm.agents.self_consistency_steps import majority_vote
from fsm_llm.core.definitions import AgentError
from fsm_llm.logging import logger
from fsm_llm.tools import require_int_limit

from .definitions import AgentConfig
from .pattern_agent import PatternAgent


def sample_temperatures(num_samples: int) -> list[float]:
    """The temperature of each of *num_samples* samples, spread over ``Defaults.SAMPLE_TEMPERATURE_RANGE``
    (the middle of the range for one sample)."""
    low, high = Defaults.SAMPLE_TEMPERATURE_RANGE
    if num_samples == 1:
        return [(low + high) / 2]
    return [low + (high - low) * i / (num_samples - 1) for i in range(num_samples)]


def _bounded(name: str, value: int, ceiling: int | float | None) -> int:
    if ceiling is not None and value > ceiling:
        raise AgentError(f"{name} must be an int from 1 to {int(ceiling)}, got {value}")
    return value


class SelfConsistencyAgent(PatternAgent):
    """
    Self-consistency agent using parallel sampling and majority vote.

    Runs the same prompt N times at different temperatures, then selects the final answer via majority
    vote or a user-supplied aggregation function.

    Usage::

        from fsm_llm.agents import SelfConsistencyAgent

        agent = SelfConsistencyAgent(num_samples=5)
        result = agent.run("What is the capital of France?")
        print(result.answer)

        # Custom aggregation
        agent = SelfConsistencyAgent(
            num_samples=7,
            aggregation_fn=lambda samples: max(samples, key=len),
        )
    """

    takes_tools: ClassVar[bool] = False

    # Run outputs caller context may not seed (D-052 of plan 06a5ec0a).
    _run_output_keys = frozenset(
        {
            ContextKeys.SAMPLES,
            ContextKeys.AGGREGATED_ANSWER,
        }
    )

    def __init__(
        self,
        config: AgentConfig | None = None,
        num_samples: int = Defaults.NUM_SAMPLES,
        aggregation_fn: Callable[[list[str]], str] | None = None,
        max_workers: int = 1,
        **api_kwargs: Any,
    ) -> None:
        """
        Initialize a self-consistency agent.

        :param config: Agent configuration (defaults to AgentConfig())
        :param num_samples: Number of independent generations (1 to 64)
        :param aggregation_fn: Custom aggregation function (default: majority vote)
        :param max_workers: Samples generated at once (1 to 32). ``1`` (default) is serial. More run
            side by side through the engine's ``parallel`` state; the aggregation always sees the
            samples in sample order, so it is the same as serial.
        :param api_kwargs: Additional kwargs passed to fsm_llm.API
        """
        from .pattern_files import load_envelope  # lazy: reads the file

        envelope = load_envelope("self_consistency")
        # the ceilings are the file's own (its option bounds): one source, refused here before the
        # temperatures are built, never clamped
        options = envelope.body.options_schema.properties
        num_samples = _bounded(
            "num_samples",
            require_int_limit("num_samples", num_samples, minimum=1),
            options["temperatures"].maxItems,
        )
        max_workers = _bounded(
            "max_workers",
            require_int_limit("max_workers", max_workers, minimum=1),
            options["max_workers"].maximum,
        )
        self.aggregation_fn = aggregation_fn or majority_vote
        super().__init__(
            envelope,
            config=config,
            options={
                "temperatures": sample_temperatures(num_samples),
                "max_workers": max_workers,
            },
            callables={"aggregation_fn": self.aggregation_fn},
            **api_kwargs,
        )
        self.num_samples = num_samples
        self.max_workers = max_workers

        logger.info(
            f"SelfConsistencyAgent initialized with {self.num_samples} samples, "
            f"model={self.config.model}, max_workers={self.max_workers}"
        )
