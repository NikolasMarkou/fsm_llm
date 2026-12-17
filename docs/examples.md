# Examples

> Covers FSM-LLM v0.16.0

The repository holds runnable examples in the categories below. Each is a folder with a `run.py` and
its FSM JSON. The examples are not part of this site: the links below open the folders on
GitHub.

The examples are not in the installed package (`pip install llm-fsm`). Clone the repository to get them
(`git clone https://github.com/NikolasMarkou/fsm_llm.git`) and run one from the clone:

```bash
python examples/basic/simple_greeting/run.py     # needs a model: an OpenAI key, or a local Ollama
```

Set the model first (`LLM_MODEL`, see the [Quick Start](quickstart.md)); an example makes real
model calls. No example has a default model: a script that needs one and finds `LLM_MODEL` unset or
blank exits 1 with one line on stderr. `fsm-llm-eval examples` passes the model to every script it
runs, and a local `.env` read with `--env-file` is the place for a machine default.

| Category | Highlights |
|----------|------------|
| [Basic](https://github.com/NikolasMarkou/fsm_llm/tree/main/examples/basic) | [simple_greeting](https://github.com/NikolasMarkou/fsm_llm/tree/main/examples/basic/simple_greeting), [form_filling](https://github.com/NikolasMarkou/fsm_llm/tree/main/examples/basic/form_filling), [multi_turn_extraction](https://github.com/NikolasMarkou/fsm_llm/tree/main/examples/basic/multi_turn_extraction), [triage_persona](https://github.com/NikolasMarkou/fsm_llm/tree/main/examples/basic/triage_persona) (persona-only roles, no catalog) |
| [Intermediate](https://github.com/NikolasMarkou/fsm_llm/tree/main/examples/intermediate) | [book_recommendation](https://github.com/NikolasMarkou/fsm_llm/tree/main/examples/intermediate/book_recommendation), [product_recommendation](https://github.com/NikolasMarkou/fsm_llm/tree/main/examples/intermediate/product_recommendation), [adaptive_quiz](https://github.com/NikolasMarkou/fsm_llm/tree/main/examples/intermediate/adaptive_quiz) |
| [Advanced](https://github.com/NikolasMarkou/fsm_llm/tree/main/examples/advanced) | [e_commerce](https://github.com/NikolasMarkou/fsm_llm/tree/main/examples/advanced/e_commerce) (FSM stacking), [support_pipeline](https://github.com/NikolasMarkou/fsm_llm/tree/main/examples/advanced/support_pipeline), [concurrent_conversations](https://github.com/NikolasMarkou/fsm_llm/tree/main/examples/advanced/concurrent_conversations) |
| [Classification](https://github.com/NikolasMarkou/fsm_llm/tree/main/examples/classification) | [intent_routing](https://github.com/NikolasMarkou/fsm_llm/tree/main/examples/classification/intent_routing), [smart_helpdesk](https://github.com/NikolasMarkou/fsm_llm/tree/main/examples/classification/smart_helpdesk), [multi_intent](https://github.com/NikolasMarkou/fsm_llm/tree/main/examples/classification/multi_intent) |
| [Reasoning](https://github.com/NikolasMarkou/fsm_llm/tree/main/examples/reasoning) | [math_tutor](https://github.com/NikolasMarkou/fsm_llm/tree/main/examples/reasoning/math_tutor) |
| [Workflows](https://github.com/NikolasMarkou/fsm_llm/tree/main/examples/workflows) | [order_processing](https://github.com/NikolasMarkou/fsm_llm/tree/main/examples/workflows/order_processing), [parallel_steps](https://github.com/NikolasMarkou/fsm_llm/tree/main/examples/workflows/parallel_steps), [conditional_branching](https://github.com/NikolasMarkou/fsm_llm/tree/main/examples/workflows/conditional_branching) |
| [Agents](https://github.com/NikolasMarkou/fsm_llm/tree/main/examples/agents) | [react_search](https://github.com/NikolasMarkou/fsm_llm/tree/main/examples/agents/react_search), [plan_execute](https://github.com/NikolasMarkou/fsm_llm/tree/main/examples/agents/plan_execute), [reflexion](https://github.com/NikolasMarkou/fsm_llm/tree/main/examples/agents/reflexion), [debate](https://github.com/NikolasMarkou/fsm_llm/tree/main/examples/agents/debate), [orchestrator](https://github.com/NikolasMarkou/fsm_llm/tree/main/examples/agents/orchestrator), [agent_per_state](https://github.com/NikolasMarkou/fsm_llm/tree/main/examples/agents/agent_per_state) (a full agent loop in each state), [role_models_per_phase](https://github.com/NikolasMarkou/fsm_llm/tree/main/examples/agents/role_models_per_phase) (a model per phase), [team_blackboard](https://github.com/NikolasMarkou/fsm_llm/tree/main/examples/agents/team_blackboard) (runs that share a memory), [team_contract_net](https://github.com/NikolasMarkou/fsm_llm/tree/main/examples/agents/team_contract_net) (bids from spawned runs, then an award) |
| [Meta](https://github.com/NikolasMarkou/fsm_llm/tree/main/examples/meta) | [build_fsm](https://github.com/NikolasMarkou/fsm_llm/tree/main/examples/meta/build_fsm), [build_workflow](https://github.com/NikolasMarkou/fsm_llm/tree/main/examples/meta/build_workflow), [build_agent](https://github.com/NikolasMarkou/fsm_llm/tree/main/examples/meta/build_agent) |

All of them are on GitHub under [`examples/`](https://github.com/NikolasMarkou/fsm_llm/tree/main/examples).

## They are evaluation baselines

The examples are the baselines for `fsm-llm-eval examples`, which runs them in parallel and
scores each from 0 to 4. The score is a heuristic that overstates quality; see
[Evaluate](evaluate.md) for the method and the recorded runs, and the
[command line page](cli.md) for the flags. Do not edit the examples unless a
maintainer asks: changing one moves the baseline.

## Next steps

The [Quick Start](quickstart.md) builds a first conversation, and the [Command line](cli.md) page
lists the flags of `fsm-llm-eval`.
