"""SemanticToolRegistry: retrieval, ``top_k`` bounds, embedding-failure log level."""

from __future__ import annotations

from unittest.mock import patch

from fsm_llm.agents.semantic_tools import SemanticToolRegistry


class TestSemanticToolRetrieveTopK:
    """F-AI-18: ``top_k=0`` meant the default and ``-1`` all but one."""

    @staticmethod
    def _registry() -> SemanticToolRegistry:
        registry = SemanticToolRegistry(
            embed_fn=lambda texts: [[float(len(t)), 1.0] for t in texts]
        )
        for i in range(12):
            registry.register_function(
                lambda: "x", name=f"tool_{i}", description="d" * (i + 1)
            )
        return registry

    def test_a_valid_top_k_still_limits(self):
        assert len(self._registry().retrieve("query", top_k=2)) == 2


class TestSemanticToolsLogLevel:
    """Verify embedding failures logged at warning level."""

    def test_embed_failure_logs_warning(self):
        """Failed embedding logs warning, not debug."""
        from fsm_llm.agents.semantic_tools import SemanticToolRegistry

        with patch.object(
            SemanticToolRegistry,
            "_get_embedding",
            side_effect=RuntimeError("no model"),
        ):
            with patch("fsm_llm.agents.semantic_tools.logger") as mock_logger:
                registry = SemanticToolRegistry(auto_embed=True)
                registry.register_function(
                    lambda x: x, name="test-tool", description="Test"
                )
                warning_calls = [
                    c
                    for c in mock_logger.warning.call_args_list
                    if "test-tool" in str(c)
                ]
                assert len(warning_calls) > 0


class TestSemanticToolRegistry:
    """Tests for SemanticToolRegistry."""

    def test_fallback_for_small_registry(self):
        """Small registries return all tools without embedding."""
        from fsm_llm.agents.semantic_tools import SemanticToolRegistry

        registry = SemanticToolRegistry(auto_embed=False)
        for i in range(5):
            registry.register_function(
                lambda x: x, name=f"tool-{i}", description=f"Tool {i}"
            )
        result = registry.retrieve("query")
        assert len(result) == 5  # All tools returned
