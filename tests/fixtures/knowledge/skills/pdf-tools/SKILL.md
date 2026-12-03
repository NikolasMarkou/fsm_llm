---
name: pdf-tools
description: Extract text and tables from PDF files. Use when the user names a PDF or asks to read one.
license: Apache-2.0
allowed-tools: Read Bash(python scripts/extract.py:*)
metadata:
  author: fsm-llm tests
---

# PDF tools

1. Read [reference.md](reference.md) for the page model.
2. Run `scripts/extract.py FILE` to print the text of each page.

| Option | Meaning |
| --- | --- |
| `--pages 1-3` | only these pages |
| `--tables` | print tables as CSV |
