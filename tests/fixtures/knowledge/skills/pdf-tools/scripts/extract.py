#!/usr/bin/env python3
"""Print the text of each page of a PDF (a fixture: never run by fsm_llm)."""

import sys


def main(path: str) -> int:
    print(f"would read {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
