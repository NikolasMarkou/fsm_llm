<p align="center">
  <a href="https://www.apache.org/licenses/LICENSE-2.0">
    <img alt="License: Apache-2.0" src="https://img.shields.io/badge/License-Apache_2.0-blue.svg">
  </a>
  <img alt="Python Version" src="https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13%20%7C%203.14%20%7C%203.15-blue">
  <img alt="Version" src="https://img.shields.io/badge/version-0.17.0-green">
  <a href="https://github.com/NikolasMarkou/fsm_llm/actions/workflows/python-package.yml">
    <img alt="Tests" src="https://github.com/NikolasMarkou/fsm_llm/actions/workflows/python-package.yml/badge.svg">
  </a>
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/NikolasMarkou/fsm_llm/main/images/fsm-llm-logo-1.png" alt="FSM-LLM Logo" width="500"/>
</p>

<h3 align="center">Chatbots and AI agents that follow your rules.</h3>

Language models are great at talking and bad at sticking to a process. Ask one to run a booking, an intake form or a support line and it will skip a question, jump ahead or invent a step.

**FSM-LLM** splits the job in two. You draw the process: the steps, and what must be true to move from one to the next. The model does the talking: it understands what the user said, picks out the facts and writes the reply. It can sound as natural as you like, and it still cannot take payment before it has an address.

---

## What you can build

| You want | You get | See it |
|---|---|---|
| **A form that fills itself in by chatting** | A bot that asks for what is missing, accepts answers in any order and handles corrections | [Form filling](https://github.com/NikolasMarkou/fsm_llm/tree/main/examples/basic/form_filling) |
| **A support desk** | Messages sorted by intent and routed to the right flow | [Smart helpdesk](https://github.com/NikolasMarkou/fsm_llm/tree/main/examples/classification/smart_helpdesk) |
| **A shopping assistant** | One main conversation that hands off to smaller ones (checkout, returns) and comes back | [E-commerce](https://github.com/NikolasMarkou/fsm_llm/tree/main/examples/advanced/e_commerce) |
| **An agent that uses your tools** | It searches, calculates or calls your APIs, and asks a person before it does anything risky | [Human approval](https://github.com/NikolasMarkou/fsm_llm/tree/main/examples/agents/hitl_approval) |
| **A team of agents** | A manager that splits the work and workers that do it | [Orchestrator](https://github.com/NikolasMarkou/fsm_llm/tree/main/examples/agents/hierarchical_orchestrator) |
| **A tutor** | Step-by-step reasoning in the middle of a normal chat | [Math tutor](https://github.com/NikolasMarkou/fsm_llm/tree/main/examples/reasoning/math_tutor) |
| **A back-office process** | Branches, parallel steps and waiting for something to happen, with or without a model | [Order processing](https://github.com/NikolasMarkou/fsm_llm/tree/main/examples/workflows/order_processing) |
| **Any of the above, by describing it** | A builder that writes the bot, workflow or agent from a sentence, then lets you refine it by chat | [Build a bot](https://github.com/NikolasMarkou/fsm_llm/tree/main/examples/meta/build_fsm) |

---

## Key Features

### You decide the flow

Each step of a conversation is a *state*, and each arrow between states can carry a rule: "go to checkout once we have an address". Rules are checked in plain Python, so the same facts always lead to the same place. The model is only asked to choose when two arrows are equally valid.

### The model does the language

Tell a state what to find out ("the user's name and party size") and FSM-LLM extracts it from free text. It can also sort a message into one of your categories, such as *refund*, *complaint* or *just browsing*. It works with OpenAI, Anthropic, Ollama and anything else [LiteLLM](https://github.com/BerriAI/litellm) supports, including models on your own machine.

### Agents, ready to use

Give a list of Python functions to `create_agent` and pick how it should think. The patterns that use your tools are `react`, `reflexion`, `rewoo`, `plan_execute`, `native_fc`, `parallel_react`, `reasoning_react`, `verified_react` and `auto_memory`. The others organise the thinking itself: `debate`, `self_consistency`, `maker_checker`, `adapt`, `swarm`, `orchestrator` (you supply the workers), `prompt_chain` (you supply the steps) and `evaluator_optimizer` (you supply the evaluator).

Agents can use MCP servers, remember things between steps and call other agents over HTTP.

### A human in the loop

Mark a tool as needing approval and the agent stops to ask you. The check is enforced by the framework, not by a line in the prompt, so the model cannot talk its way past it.

### Reasoning, workflows and more

- **`fsm_llm.reasoning`**: hand it a problem and it picks one of the reasoning strategies (deduction, analogy, critique and others), works through it and checks the answer. One call: `fsm_llm.reasoning.solve(problem)`.
- **`fsm_llm.workflows`**: describe a process out of ordinary Python functions (`step`, `branch`, `switch`, `assign`, `parallel`, `wait`, `call`, `state`) and run it. A model is involved only if you want one.
- **`fsm_llm.synthesis`** (experimental): for jobs you cannot plan ahead, a model writes a small state machine on the spot, and it only runs after passing a series of checks.
- **Knowledge and skills**: plug in Open Knowledge Format bundles or Agent Skills folders as reference material for your bots and agents.

### Built for when things go wrong

- A model call fails halfway through a message? The turn is undone, not left half finished.
- The process crashes? Give the event log a directory and resume the conversation where it stopped.
- A conversation went sideways on turn 7? Keep its history (`event_log=EventLog()` or a directory) and fork it from turn 6.
- Worried about a runaway bot? Give it a budget in steps or seconds.

### See it and test it

- **A web dashboard** to launch bots, chat with them, watch them move between states and build new ones.
- **Diagrams** of any bot, in the terminal, as Mermaid or as Graphviz.
- **Tests without a model**: script what the model would say and assert where the conversation goes. No API key, no network, no cost.
- **Scored evaluations** when you do want to know how a real model performs.

---

## Why FSM-LLM?

| | A big prompt | FSM-LLM |
|---|---|---|
| What happens next? | Whatever the model decides today | What your rules say |
| Required information | You hope it remembers to ask | The bot does not move on without it |
| Risky actions | "Please ask before refunding" | It cannot refund until a person says yes |
| Changing the process | Rewrite the prompt and re-test everything | Add a state or move an arrow |
| Finding a bug | Read transcripts and guess | See which state it was in, and replay it |
| Writing tests | Needs a live model | Runs offline in seconds |

It is a good fit when your conversation has steps: intake, onboarding, booking, triage, tutoring, internal tools. If you want open-ended chat with no structure at all, a plain model call is simpler.

---

## Installation

You need Python 3.11 or newer (tested on 3.11 to 3.15).

1.  **Install the package.** It is called `llm-fsm` on PyPI and imported as `fsm_llm`:
    ```bash
    python -m venv .venv && source .venv/bin/activate
    pip install llm-fsm
    ```
    > `fsm-llm` on PyPI is a different, unrelated project. If you installed that one by mistake, run `pip uninstall fsm-llm` first.

2.  **Pick a model**, hosted or local:
    ```bash
    export LLM_MODEL=openai/gpt-4o-mini          # with OPENAI_API_KEY set
    # or
    export LLM_MODEL=ollama_chat/qwen3.5:4b      # with Ollama running locally
    ```
    There is no default model, so nothing calls a provider you did not choose. A `.env` file is read only if you ask for it, with `fsm_llm.load_env()` or `--env-file`.

3.  **Add extras if you need them.** The core is enough for bots, agents, reasoning and workflows.

    ```bash
    pip install "llm-fsm[monitor]"   # the web dashboard
    pip install "llm-fsm[all]"       # everything
    ```

    | Extra | What it adds |
    |---|---|
    | `monitor` | The dashboard (the package `llm-fsm-monitor`, with fastapi, uvicorn, jinja2) |
    | `design` | The design chat (the package `llm-fsm-design`) |
    | `okf`, `skills` | Knowledge bundles and Agent Skills folders (`llm-fsm-okf`, `llm-fsm-skills`) |
    | `mcp` | Tools from MCP servers (mcp) |
    | `otel` | Tracing for the dashboard (opentelemetry-api, opentelemetry-sdk) |
    | `a2a` | Calling agents over HTTP (httpx) |
    | `reasoning`, `agents`, `meta`, `workflows`, `eval`, `synthesis`, `testing` | Nothing extra to download; the code is already included |
    | `all` | All of the above |
    | `dev` | Tools for contributors |

---

## Quick Start

### 1. Your first bot

A bot is a JSON file. This one has two steps: learn the user's name, then say goodbye. Save it as `greeter.json`:

```json
{
  "name": "Greeter",
  "description": "Learns the user's name, then says goodbye",
  "initial_state": "ask_name",
  "persona": "A friendly assistant",
  "states": {
    "ask_name": {
      "id": "ask_name",
      "description": "Find out the user's name",
      "conversation": {
        "purpose": "Learn the user's name",
        "extraction_instructions": "Extract the user's name if they gave it",
        "response_instructions": "Greet the user and ask for their name if you do not know it yet",
        "required_context_keys": ["name"]
      },
      "transitions": [
        {
          "target_state": "goodbye",
          "description": "The name is known",
          "conditions": [
            {
              "description": "A name was collected",
              "requires_context_keys": ["name"],
              "logic": {"has_context": "name"}
            }
          ]
        }
      ]
    },
    "goodbye": {
      "id": "goodbye",
      "description": "Say goodbye",
      "conversation": {
        "purpose": "Wrap up the conversation",
        "response_instructions": "Say a short goodbye to the user by name. Do not ask a question"
      }
    }
  }
}
```

Read it top to bottom: start in `ask_name`, try to find a `name`, and move to `goodbye` once there is one. Now talk to it:

```python
from fsm_llm import API

api = API.from_file("greeter.json")
conv_id, opening = api.start_conversation()
print("bot:", opening)
print("bot:", api.converse("Hi, I'm Alice.", conv_id))
print(api.get_data(conv_id))
```

A real run with a small local model:

```text
bot: Hello! How do you do? I'm here to get to know you better. What's your name?
bot: Nice meeting you, Alice! It was a pleasure getting to know you.
{'name': 'Alice'}
```

Prefer the terminal? `fsm-llm --fsm greeter.json` does the same thing, and keeps a log file in `./logs`.

### 2. Try it with no model at all

No key and no Ollama yet? Script the model's side and run the same bot offline:

```python
from fsm_llm import API
from fsm_llm.testing import ScriptedLLM

llm = ScriptedLLM(
    extraction_data={"name": "Alice"},
    responses={"ask_name": "What is your name?", "goodbye": "Goodbye, Alice!"},
)
api = API.from_file("greeter.json", llm_interface=llm)
conv_id, opening = api.start_conversation()
print(opening)                                                # What is your name?
print(api.converse("I am Alice", conv_id))                    # Goodbye, Alice!
print(api.get_data(conv_id), api.get_current_state(conv_id))  # {'name': 'Alice'} goodbye
```

That is also how you test a bot. Script the user too, and assert what should happen:

```python
from fsm_llm import API
from fsm_llm.testing import (
    ScriptedLLM, ScriptedUser, assert_context, assert_path, assert_state,
)

llm = ScriptedLLM(extraction_data={"name": "Alice"}, responses={"goodbye": "Bye!"},
                  default_response="Hi!")
run = ScriptedUser(["I am Alice"]).run(API.from_file("greeter.json", llm_interface=llm))
assert_state(run, "goodbye")
assert_context(run, name="Alice")
assert_path(run, ["ask_name", "goodbye"])
print("the bot passes", run.states)                           # the bot passes ('ask_name', 'goodbye')
```

### 3. See what happened

Every conversation writes an event log: each turn, each move from one state to the next, each value the model extracted. Pass your own log to keep it after the conversation ends, and read it for an audit line:

```python
from fsm_llm import API
from fsm_llm.runtime import EventLog

log = EventLog()  # in memory; EventLog("logs/") keeps it on disk
api = API.from_file("greeter.json", model="ollama_chat/qwen3.5:4b", event_log=log)
conversation_id, _ = api.start_conversation()
api.converse("I am Alice", conversation_id)

for event in log.query(conversation_id, types=["transition"]):
    if event["executed"]:
        print("audit:", event["from_state"], "->", event["to_state"])
```

To act on the way (save a lead, send an email), give the bot a tool and let a state `call` it; to compute a value, bind it with `set` when a state is entered. There are no hooks.

### 4. An agent with a tool

```python
from fsm_llm.agents import create_agent, tool


@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


agent = create_agent("react", [add], model="ollama_chat/qwen3.5:4b")
result = agent("What is 19 + 23? Use the add tool.")
print(result.answer)   # 19 + 23 equals 42.
```

### 5. A workflow, no model needed

Big orders go to review, small ones ship. This prints `ok review`:

```python
from fsm_llm.workflows import Workflow

flow = (
    Workflow("orders")
    .step("load", lambda: {"amount": 1500}, takes=(), gives=["amount"],
          when=[({">=": [{"var": "amount"}, 1000]}, "review")], next="ship")
    .step("review", lambda amount: {"route": "review"}, takes=["amount"], gives=["route"], next="end")
    .step("ship", lambda amount: {"route": "ship"}, takes=["amount"], gives=["route"], next="end")
)

result = flow.run()
print(result.status.value, result.outputs["route"])
```

A bot, an agent and a workflow are all graphs, so one can call another. Put them in one registry with `workflow.as_executable("refund", takes=["amount"], gives=["mailed"])` and `agent.as_executable("helper")`, and name them in a `call` state: see the [chat_agent_workflow](https://github.com/NikolasMarkou/fsm_llm/tree/main/examples/workflows/chat_agent_workflow) example.

### 6. A problem that needs thinking

```python
from fsm_llm.reasoning import solve

result = solve(
    "If all cats are mammals and Tom is a cat, what is Tom?",
    model="ollama_chat/qwen3.5:4b",
)
print(result.answer)
```

---

## How It Works

Every message goes through the same three moments:

```text
   "Hi, I'm Alice"
          |
          v
   1. UNDERSTAND   the model pulls out the facts         ->  name = Alice
          |
          v
   2. DECIDE       your rules pick the next state        ->  name is known, go to goodbye
          |                (no model involved)
          v
   3. REPLY        the model answers from the new state  ->  "Lovely to meet you, Alice!"
```

If no rule matches, the bot stays where it is and keeps asking. If anything fails, the whole message is undone.

Most states are ordinary conversation states. When you need more, there are a few other kinds:

| State kind | What it does |
|---|---|
| `conversation` | Talks to the user. The default |
| `llm` | One structured model call, for example to pick a tool (this was called `completion` in older definition files) |
| `call` | Runs a tool or another bot, and routes on how it went |
| `parallel` | Runs several things at once and joins the results |
| `wait` | Pauses until something happens outside: a payment, an approval, another run finishing |
| `synthesize` | Has a model write the steps for a goal, checks them, then runs them (experimental) |

The design behind it is one page: [the vision](https://github.com/NikolasMarkou/fsm_llm/blob/main/docs/idea.md).

---

## In-Depth Documentation

| I want to | Read |
|---|---|
| Understand the idea | [The vision](https://github.com/NikolasMarkou/fsm_llm/blob/main/docs/idea.md) |
| See it work | The [examples](https://github.com/NikolasMarkou/fsm_llm/tree/main/examples), each a folder with a `run.py` |
| Know how it is built | The [source](https://github.com/NikolasMarkou/fsm_llm/tree/main/src/fsm_llm): each package has its notes in an `AGENTS.md` |

---

## Examples and Command-Line Tools

### Examples

Every example is a folder with a `run.py` you can read and run. They live in the [GitHub repository](https://github.com/NikolasMarkou/fsm_llm/tree/main/examples).

| Category | Good ones to start with |
|---|---|
| Basic | simple_greeting, form_filling, multi_turn_extraction |
| Intermediate | book_recommendation, product_recommendation, adaptive_quiz |
| Advanced | e_commerce, support_pipeline, concurrent_conversations |
| Classification | intent_routing, smart_helpdesk, multi_intent |
| Reasoning | math_tutor |
| Workflows | order_processing, parallel_steps, chat_agent_workflow |
| Agents | react_search, hitl_approval, debate, team_blackboard |
| Meta | build_fsm, meta_from_spec, meta_review_loop |

### Command-line tools

| Command | What it does |
|---|---|
| `fsm-llm --fsm bot.json` | Chat with a bot in the terminal |
| `fsm-llm-visualize --fsm bot.json` | Draw it |
| `fsm-llm-validate --fsm bot.json` | Check it for mistakes, no model needed |
| `fsm-llm-meta` | Build a bot, workflow or agent by describing it |
| `fsm-llm-design` | Build one in a chat and keep changing the draft (`pip install llm-fsm[design]`) |
| `fsm-llm-run ID` | Run a saved or built-in workflow, agent or strategy |
| `fsm-llm-monitor` | Open the web dashboard at http://127.0.0.1:8420 |
| `fsm-llm-eval` | Score your own test conversations against a real model |
| `fsm-llm-okf` | Browse, search and check knowledge bundles (`pip install llm-fsm[okf]`) |
| `fsm-llm-skills` | List and check Agent Skills folders (`pip install llm-fsm[skills]`) |
| `fsm-llm-run reasoning.solve --input problem="..."` | Solve a problem from the terminal |

Every command prints its flags with `--help`.

---

## Quality, CI and Release

- The test suite runs offline, with no API key and no model.
- CI runs on Linux (Python 3.11 to 3.15) and Windows (3.11 and 3.15), with linting, type checks and dependency audits.
- Dependencies are pinned, and releases are published to PyPI from a tagged build with attestations.

---

## Status

FSM-LLM is at version 0.17.0 and still young. To set expectations:

- **Solid:** the core engine, the event log, nested conversations, validation and the testing tools.
- **Depends on your model:** agents, reasoning, workflows that call a model, and the builder. They are tested against scripted models, and a small local model will not behave like a large hosted one.
- **Experimental:** synthesis.
- **For development:** the dashboard. It is not meant to be exposed to the internet.
- **Partial:** MCP support is client only, and human approval inside agent loops works for every pattern that takes your tools. The patterns that take none (`debate`, `orchestrator`, `adapt` and others) refuse an approver; give one to the agents an orchestrator's `worker_factory` makes.

How models are evaluated, including the unflattering parts, is written up in [EVALUATE.md](https://github.com/NikolasMarkou/fsm_llm/blob/main/EVALUATE.md). What changed between versions is in the [changelog](https://github.com/NikolasMarkou/fsm_llm/blob/main/CHANGELOG.md).

---

## Contributing

Contributions are welcome, from a typo fix to a new agent pattern. Start with [CONTRIBUTING](https://github.com/NikolasMarkou/fsm_llm/blob/main/CONTRIBUTING.md). To report a vulnerability, see [SECURITY](https://github.com/NikolasMarkou/fsm_llm/blob/main/SECURITY.md).

---

## License

[Apache 2.0](https://github.com/NikolasMarkou/fsm_llm/blob/main/LICENSE). Use it, change it, ship it, including in commercial products. Keep the notice.

---

## Acknowledgments

FSM-LLM is built on [LiteLLM](https://github.com/BerriAI/litellm), [Pydantic](https://docs.pydantic.dev), [loguru](https://github.com/Delgan/loguru) and [JsonLogic](https://jsonlogic.com), and was developed against local models served by [Ollama](https://ollama.com). Thanks to everyone who has reported issues and tried it on their own models.

---

## References

<details>
<summary><b>Research and standards behind the library</b></summary>

- **ReAct: Synergizing Reasoning and Acting in Language Models**: Yao, S., et al. (2022). *ICLR 2023*.
- **ReWOO: Decoupling Reasoning from Observations for Efficient Augmented Language Models**: Xu, B., et al. (2023).
- **Reflexion: Language Agents with Verbal Reinforcement Learning**: Shinn, N., et al. (2023). *NeurIPS*.
- **Plan-and-Solve Prompting: Improving Zero-Shot Chain-of-Thought Reasoning by Large Language Models**: Wang, L., et al. (2023). *ACL*.
- **Self-Consistency Improves Chain of Thought Reasoning in Language Models**: Wang, X., et al. (2022). *ICLR 2023*.
- **Chain-of-Thought Prompting Elicits Reasoning in Large Language Models**: Wei, J., et al. (2022). *NeurIPS*.
- **Improving Factuality and Reasoning in Language Models through Multiagent Debate**: Du, Y., et al. (2023).
- **Building Effective Agents** (prompt chaining, orchestrator-workers, evaluator-optimizer): Anthropic (2024).
- **Probable Inference, the Law of Succession, and Statistical Inference**: Wilson, E. B. (1927). *Journal of the American Statistical Association*.
- Standards: Model Context Protocol, Agent2Agent Protocol, Open Knowledge Format v0.2, Agent Skills (agentskills.io), JsonLogic, OpenTelemetry.

</details>
