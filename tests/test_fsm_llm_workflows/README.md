# test_fsm_llm_workflows

The pytest suite for `fsm_llm.workflows`: the builder that writes an FSM and the tools its states apply. No test calls a model or the network.

`test_builder.py` runs built flows on `API`: sequence, branch, switch, assign, parallel, retry, failure edges, dependency waves, wait, a call of a built-in pattern, a hand-written state, and the flows the builder refuses.

```bash
.venv/bin/python -m pytest tests/test_fsm_llm_workflows/
```
