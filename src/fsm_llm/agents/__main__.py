"""
CLI entry point for fsm_llm.agents.

Usage:
    python -m fsm_llm.agents --info
    python -m fsm_llm.agents --version
"""

from __future__ import annotations

import argparse
import sys

from .__version__ import __version__


def setup_argument_parser() -> argparse.ArgumentParser:
    """Configure the argument parser."""
    parser = argparse.ArgumentParser(
        prog="fsm_llm.agents",
        description="FSM-LLM agent patterns, tools, HITL approval and memory",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"fsm_llm.agents {__version__}",
    )
    parser.add_argument(
        "--info",
        action="store_true",
        help="Show package information",
    )
    return parser


def main() -> None:
    """CLI entry point."""
    parser = setup_argument_parser()
    args = parser.parse_args()

    if args.info:
        print(f"fsm_llm.agents v{__version__}")
        print("Agent patterns for FSM-LLM (see create_agent):")
        print(
            "  - Agent: a pattern file (react, reflexion, rewoo, ...) run by one engine body"
        )
        print("  - HumanInTheLoop: Approval gates, escalation, and overrides")
        print("  - ToolRegistry: Tool management with schema and execution")
        print()
        print("Usage:")
        print("  from fsm_llm.agents import create_agent, ToolRegistry")
        print()
        print("  registry = ToolRegistry()")
        print(
            '  registry.register_function(my_tool, name="search", description="Search the web")'
        )
        print('  agent = create_agent("react", registry)')
        print('  result = agent.run("What is the weather in Paris?")')
        print("  print(result.answer)")
        sys.exit(0)

    parser.print_help()


if __name__ == "__main__":
    main()
