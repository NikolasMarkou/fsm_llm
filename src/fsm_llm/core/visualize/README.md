# visualize

`fsm_llm.core.visualize` (in `src/fsm_llm/core/visualize/`) draws an FSM definition as a diagram. It outputs ASCII art for the terminal, a Mermaid `stateDiagram-v2` document, or a Graphviz DOT `digraph`.

## What it is for

In this project a bot is a finite state machine (FSM): a JSON file with named states and the transitions between them. Such a file is hard to read once it has more than a few states. This package turns it into a picture. A person can print it with the `fsm-llm-visualize` command, and Python code can get the same graph as data or as text. It only reads the definition. It never calls a model and never runs the FSM.

## How it works

```text
          FSM definition (JSON file, dict or FSMDefinition)
                              │
                              ▼
                ┌───────────────────────────┐
                │ shape checks              │   bad input:
                │ initial state exists      │   ValueError
                │ every target exists       │
                └───────────────────────────┘
                              │
              ┌───────────────┴───────────────┐
              ▼                               ▼
   ┌─────────────────────┐         ┌─────────────────────┐
   │ visualize_fsm_ascii │         │ build_fsm_graph     │
   │ full, compact or    │         │ FSMGraph: nodes     │
   │ minimal style       │         │ and edges           │
   └─────────────────────┘         └─────────────────────┘
              │                               │
              │                      ┌────────┴────────┐
              │                      ▼                 ▼
              │                 to_mermaid           to_dot
              │                      │                 │
              └──────────────────────┴────────┬────────┘
                                              ▼
                                        diagram text
```

The ASCII renderer works from the raw dict only; `build_fsm_graph` takes a dict or an `FSMDefinition`. Mermaid and DOT both work from an `FSMGraph`, which is a small frozen data model (a list of nodes and a list of edges).

A state with no transitions is drawn as terminal (an end state). A state that names a role gets a `[role: name]` mark. A state with no role adds nothing to any output.

The three ASCII styles:

- `full`: a header box, then METADATA, PERSONA (only when the FSM has a persona), STATES and TRANSITIONS boxes, then a STATE DIAGRAM title box, a legend, one box per state, a `Connections:` list and a `Loops:` list (the last only when the FSM has a loop).
- `compact`: a header box, a one-line persona box when there is a persona, a STATE DIAGRAM title box, a legend, then one line per state with its outgoing transitions as a tree.
- `minimal`: a plain `FSM: <name>` line, one `[state]` line per state with its forward transitions, and a legend line.

## Files

- `__init__.py` - re-exports the public names.
- `shapes.py` - input checks and small readers shared by all renderers.
- `graph.py` - `FSMGraph` and its node and edge models, `build_fsm_graph`, `to_mermaid`, `to_dot`.
- `ascii_render.py` - `visualize_fsm_ascii` and the header, metadata, persona, states, transitions and legend sections.
- `ascii_styles.py` - the diagram body for each of the three ASCII styles.
- `ascii_layout.py` - box characters, icons, row fitting, state ordering, state boxes, loop detection.
- `cli.py` - `visualize_fsm_from_file` and the `fsm-llm-visualize` command.

## How to use it

From a shell:

```bash
fsm-llm-visualize --fsm bot.json
fsm-llm-visualize --fsm bot.json --style compact
fsm-llm-visualize --fsm bot.json --format mermaid
fsm-llm-visualize --fsm bot.json --format dot
```

`fsm-llm --mode visualize --fsm bot.json` prints the ASCII diagram too.

From Python:

```python
from fsm_llm.core.visualize import build_fsm_graph, to_mermaid

fsm = {
    "name": "Demo",
    "initial_state": "start",
    "states": {
        "start": {"transitions": [{"target_state": "done", "description": "finish"}]},
        "done": {},
    },
}
print(to_mermaid(build_fsm_graph(fsm)))
```

This prints:

```text
stateDiagram-v2
    [*] --> start
    start --> done : P100 finish
    done --> [*]
```

The same names can be imported from `fsm_llm` directly, except `ASCII_STYLES` and `OUTPUT_FORMATS`.

## Things to know

- `--style` (`full`, `compact`, `minimal`) applies to ASCII output only. The default is `full`.
- The renderers check the basic shape of the input. They do not run the FSM validator, so a diagram does not mean the definition is valid.
- A transition to a state that does not exist, or an `initial_state` that is not a state, is refused with a `ValueError` for every style and format.
- `visualize_fsm_from_file` does not raise on a bad file. It returns a string that starts with `Error:`. The command logs that line and exits with a non-zero code.
- The diagram goes to standard output; error lines go to standard error.
- In ASCII boxes, descriptions and purposes are mostly wrapped onto more lines. A row that is still too wide is usually shortened in the middle with a `…`, so state ids that share a long prefix stay distinguishable.
- The `compact` style shortens some text at the end with `[...]` instead: a long persona in its one-line persona box, and long purposes and transition descriptions in its diagram.
- "Maximum Path Length" in the full style is exact for a graph without loops. With loops it can be lower than the true longest path.
- Mermaid renames a state id that is not a plain identifier, or is a keyword such as `end`, to a generated alias and keeps the real id as the label.
- DOT output is plain text. Graphviz is not needed to produce it.
- The state kind (`conversation`, `call`, ...) is stored in the graph data but no renderer draws it.
