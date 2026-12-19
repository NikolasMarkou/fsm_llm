from __future__ import annotations

"""Tests for fsm_llm.agents.tools module."""

import collections.abc
import functools
import sys
import threading
import time
import typing
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel

from fsm_llm.agents.tools import normalize_tool_input, register_agent
from fsm_llm.core.codes import Status
from fsm_llm.core.names import NameCollisionError
from fsm_llm.core.results import RunResult
from fsm_llm.tools import (
    ToolCall,
    ToolDefinition,
    ToolNotFoundError,
    ToolRegistry,
    tool,
)


def _add(params):
    """Add two numbers."""
    return params["a"] + params["b"]


def _greet():
    """Greet the user."""
    return "Hello!"


def _failing_tool(params):
    """Tool that always fails."""
    raise RuntimeError("Intentional failure")


class TestToolRegistry:
    """Tests for ToolRegistry."""

    def test_register_duplicate_name_raises_unless_replace(self):
        """D-049: a taken name is refused; ``replace=True`` is the explicit act."""
        registry = ToolRegistry()
        first = ToolDefinition(name="add", description="first", execute_fn=_add)
        second = ToolDefinition(name="add", description="second", execute_fn=_add)
        registry.register(first)
        with pytest.raises(NameCollisionError, match="add"):
            registry.register(second)
        assert registry.get("add").description == "first"
        registry.register(second, replace=True)
        assert len(registry) == 1
        assert registry.get("add").description == "second"

    def test_register_without_execute_fn_raises(self):
        registry = ToolRegistry()
        tool_def = ToolDefinition(name="bad", description="No fn")
        with pytest.raises(ValueError, match="execute_fn"):
            registry.register(tool_def)

    def test_get_nonexistent_tool(self):
        registry = ToolRegistry()
        with pytest.raises(ToolNotFoundError):
            registry.get("nonexistent")

    def test_tool_names(self):
        registry = ToolRegistry()
        registry.register_function(_add, name="add", description="Add")
        assert registry.tool_names == ["add"]

    def test_execute_nonexistent_tool(self):
        registry = ToolRegistry()
        call = ToolCall(tool_name="missing", parameters={})
        result = registry.execute(call)

        assert result.success is False
        assert "not found" in result.error.lower()

    def test_execute_failing_tool(self):
        registry = ToolRegistry()
        registry.register_function(_failing_tool, name="fail", description="Fails")

        call = ToolCall(tool_name="fail", parameters={})
        result = registry.execute(call)

        assert result.success is False
        assert "Intentional failure" in result.error

    def test_to_prompt_description_empty(self):
        registry = ToolRegistry()
        assert "No tools" in registry.to_prompt_description()


class TestToolDecorator:
    """Tests for the @tool decorator."""

    def test_decorator_with_approval(self):
        @tool(description="Delete a file", requires_approval=True)
        def delete_file(path: str) -> bool:
            return True

        assert delete_file._tool_definition.requires_approval is True


class TestToolDecoratorBare:
    """Tests for bare @tool decorator with auto-schema inference."""


class TestRegisterAgent:
    """Tests for ToolRegistry.register_agent()."""

    @staticmethod
    def _agent_returning(*, answer, success=True):
        """An agent whose run returns the ``RunResult`` an ``Agent`` run returns."""

        class FakeAgent:
            def run(self, task):
                return RunResult(
                    status=Status.OK if success else Status.FAILED, answer=answer
                )

        return FakeAgent()

    def test_a_result_with_no_answer_is_an_empty_tool_result(self):
        """Plan f2de25c6 step 5.2 (R5): ``RunResult.answer`` may be ``None``. Red on the parent: the tool
        returned ``str(getattr(result, "answer", result))``, the four letters ``None``, to the model."""
        registry = ToolRegistry()
        registry.register_agent(
            self._agent_returning(answer=None), name="helper", description="d"
        )

        result = registry.execute(
            ToolCall(tool_name="helper", parameters={"task": "x"})
        )

        assert result.success is True and result.result == ""

    def test_a_result_that_is_no_run_result_fails_loudly(self):
        """The old duck type (any object with an ``answer``) found no ``success`` and counted as a success;
        a result of another type is a failed call that names the type instead."""

        class Old:
            def run(self, task):
                return SimpleNamespace(answer="x")

        registry = ToolRegistry()
        registry.register_agent(Old(), name="helper", description="d")

        result = registry.execute(
            ToolCall(tool_name="helper", parameters={"task": "x"})
        )

        assert result.success is False and "RunResult" in result.error

    def test_failed_sub_agent_is_a_failed_tool_result(self):
        """TOOL-14: a sub-agent reporting success=False must not look successful."""
        registry = ToolRegistry()
        registry.register_agent(
            self._agent_returning(answer="could not finish", success=False),
            name="helper",
            description="A helper agent",
        )

        result = registry.execute(
            ToolCall(tool_name="helper", parameters={"task": "do it"})
        )

        assert result.success is False
        assert "could not finish" in result.error
        assert "helper" in result.error

    def test_module_register_agent_propagates_failure(self):
        registry = ToolRegistry()
        register_agent(
            registry,
            self._agent_returning(answer="nope", success=False),
            name="helper",
            description="A helper agent",
        )

        result = registry.execute(
            ToolCall(tool_name="helper", parameters={"task": "x"})
        )

        assert result.success is False


@pytest.fixture
def fine_grained_gil():
    """Force the interpreter to switch threads far more often than the default.

    CPython's default switch interval is 5ms, which is LONGER than a single
    iteration pass over a few dozen tools. Without this, a reader can complete
    its whole scan inside one GIL slice, the pre-fix race never lands, and the
    concurrency tests below pass against un-fixed source — a false green under
    SC-19 (measured: 5/5 pre-fix passes for the semantic registry at the default
    interval, 0/5 with this fixture). It widens the interleaving window; it does
    not weaken any assertion.
    """
    original = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        yield
    finally:
        sys.setswitchinterval(original)


def _noop(params):
    """No-op tool."""
    return "ok"


def _make_tool(index: int) -> ToolDefinition:
    """Build a distinct, schema-carrying ToolDefinition for concurrency tests."""
    return ToolDefinition(
        name=f"tool_{index}",
        description=f"Concurrency probe tool {index}",
        parameter_schema={
            "properties": {"q": {"type": "string", "description": "query"}},
            "required": ["q"],
        },
        execute_fn=_noop,
    )


class TestToolRegistryConcurrency:
    """Registration must not race iteration (F-05, SC-9).

    Pre-fix these tests fail with
    ``RuntimeError: dictionary changed size during iteration`` raised out of
    ``to_prompt_description``/``get_json_schemas``/``to_classification_schema``,
    measured 20/20 trials. Both clauses matter: a lock that silently dropped
    registrations would satisfy "no error" while losing tools, so every test
    below also asserts the final read contains every tool that was registered.
    """

    TRIALS = 20
    TOOLS_PER_TRIAL = 40

    def _run_writer_reader(self, registry, reader_fns, n_tools, first=0):
        """Drive one writer thread against reader threads; return raised errors."""
        errors: list[BaseException] = []
        start = threading.Event()
        done = threading.Event()

        def writer():
            start.wait()
            try:
                for i in range(first, n_tools):
                    registry.register(_make_tool(i))
            except BaseException as exc:  # recorded for the assertion, not swallowed
                errors.append(exc)
            finally:
                done.set()

        def reader(fn):
            def _loop():
                start.wait()
                try:
                    while not done.is_set():
                        fn()
                    fn()
                except BaseException as exc:  # recorded for the assertion
                    errors.append(exc)

            return _loop

        threads = [threading.Thread(target=writer)]
        threads += [threading.Thread(target=reader(fn)) for fn in reader_fns]
        for t in threads:
            t.start()
        start.set()
        for t in threads:
            t.join(timeout=30)
        assert not any(t.is_alive() for t in threads), (
            "writer/reader thread did not finish within 30s — likely a deadlock "
            "introduced by the registry lock"
        )
        return errors

    def test_register_never_races_iteration(self, fine_grained_gil):
        for _ in range(self.TRIALS):
            registry = ToolRegistry()
            errors = self._run_writer_reader(
                registry,
                [
                    registry.to_prompt_description,
                    registry.get_json_schemas,
                    registry.to_classification_schema,
                    registry.list_tools,
                ],
                self.TOOLS_PER_TRIAL,
            )
            assert errors == [], f"concurrent access raised: {errors!r}"

            # Second clause of SC-9: nothing was silently dropped.
            names = {t.name for t in registry.list_tools()}
            assert names == {f"tool_{i}" for i in range(self.TOOLS_PER_TRIAL)}
            assert len(registry.get_json_schemas()) == self.TOOLS_PER_TRIAL


# 256 dims, not 3. `cosine_similarity` is pure Python, so the vector width sets
# how long a reader spends *inside* the `_embeddings` iteration. A 3-dim vector
# makes each scan so short that the pre-fix race almost never lands and the test
# passes against un-fixed source — a false green under SC-19. 256 dims keeps the
# iteration open across many bytecode switches and makes the pre-fix
# `RuntimeError` reliable.
_EMBEDDING_DIMS = 256


def _stub_embedding(text):
    """Deterministic offline embedding backend, injected as ``embed_fn``.

    Every embedding path (`register`, `retrieve`, the batched
    `rebuild_embeddings`) goes through it, so no test here reaches a provider.
    """
    seed = sum(map(ord, text))
    return [float((seed + i) % 13) + 1.0 for i in range(_EMBEDDING_DIMS)]


class TestSemanticToolRegistryConcurrency:
    """`SemanticToolRegistry._embeddings` must not race either (F-05, SC-9)."""

    TRIALS = 20
    TOOLS_PER_TRIAL = 40

    def _registry(self, monkeypatch):
        from fsm_llm.agents.semantic_tools import SemanticToolRegistry

        registry = SemanticToolRegistry(top_k=5, embed_fn=_stub_embedding)
        # Guard the stub itself. `_embed_tool` swallows every exception from
        # the backend, so a stub that fails leaves `_embeddings` permanently
        # empty — `retrieve` then short-circuits to the all-tools fallback and
        # every concurrency assertion below becomes vacuous while still going
        # red for the wrong reason.
        assert len(registry._get_embedding("probe")) == _EMBEDDING_DIMS
        return registry

    def test_register_never_races_retrieve(self, monkeypatch, fine_grained_gil):
        for _ in range(self.TRIALS):
            registry = self._registry(monkeypatch)
            # Cross FALLBACK_THRESHOLD up front so `retrieve` actually reaches the
            # `_embeddings` scan instead of short-circuiting to the full list.
            for i in range(registry.FALLBACK_THRESHOLD):
                registry.register(_make_tool(i))

            errors: list[BaseException] = []
            start = threading.Event()
            done = threading.Event()

            def writer(registry=registry, start=start, done=done, errors=errors):
                start.wait()
                try:
                    for i in range(registry.FALLBACK_THRESHOLD, self.TOOLS_PER_TRIAL):
                        registry.register(_make_tool(i))
                        # Yield so registrations interleave with the reader's scan
                        # instead of the writer finishing inside one GIL slice.
                        time.sleep(0)
                except BaseException as exc:  # recorded for the assertion
                    errors.append(exc)
                finally:
                    done.set()

            def reader(registry=registry, start=start, done=done, errors=errors):
                start.wait()
                try:
                    while not done.is_set():
                        registry.retrieve("find something")
                        registry.to_prompt_description(query="find something")
                        registry.rebuild_embeddings()
                except BaseException as exc:  # recorded for the assertion
                    errors.append(exc)

            threads = [threading.Thread(target=writer), threading.Thread(target=reader)]
            for t in threads:
                t.start()
            start.set()
            for t in threads:
                t.join(timeout=30)
            assert not any(t.is_alive() for t in threads), (
                "deadlock in semantic registry"
            )
            assert errors == [], f"concurrent access raised: {errors!r}"

            names = {t.name for t in registry.list_tools()}
            assert names == {f"tool_{i}" for i in range(self.TOOLS_PER_TRIAL)}
            assert registry.rebuild_embeddings() == self.TOOLS_PER_TRIAL
            assert registry.embedded_tool_count == self.TOOLS_PER_TRIAL


class _EmbeddingProvider:
    """A fake provider for both embedding bindings (core's and litellm's).

    Answers one ``_stub_embedding`` vector per input text in a real
    ``EmbeddingResponse``, or raises when ``fail``. ``requests`` holds the
    keyword arguments of every request.
    """

    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.requests: list[dict[str, Any]] = []

    @property
    def inputs(self) -> list[list[str]]:
        return [list(r["input"]) for r in self.requests]

    def __call__(self, **params: Any) -> Any:
        from litellm.types.utils import EmbeddingResponse

        self.requests.append(params)
        if self.fail:
            raise ConnectionError("embedding provider down")
        return EmbeddingResponse(
            model=params["model"],
            data=[
                {"object": "embedding", "index": i, "embedding": _stub_embedding(t)}
                for i, t in enumerate(params["input"])
            ],
        )


def _patch_embedding(monkeypatch, provider: _EmbeddingProvider) -> None:
    """Route core's binding and litellm's module function to ``provider``."""
    import litellm

    import fsm_llm.llm.providers.embedder

    monkeypatch.setattr(fsm_llm.llm.providers.embedder, "embedding", provider)
    monkeypatch.setattr(litellm, "embedding", provider)


class TestSemanticToolRegistryEmbedding:
    """Plan 944e2692 step 8 (D-005): the registry embeds through core's
    ``LiteLLMEmbedder`` or an injected ``embed_fn``; a rebuild is one batch."""

    def test_rebuild_of_an_empty_registry_calls_no_backend(self, monkeypatch):
        from fsm_llm.agents.semantic_tools import SemanticToolRegistry

        # The default backend already answers [] for no text without a request;
        # a custom batch backend (``_embed_texts``) must not be called at all.
        provider = _EmbeddingProvider()
        _patch_embedding(monkeypatch, provider)
        registry = SemanticToolRegistry(auto_embed=False)
        batches: list[list[str]] = []
        monkeypatch.setattr(
            registry, "_embed_texts", lambda texts: batches.append(list(texts)) or []
        )

        assert registry.rebuild_embeddings() == 0
        assert batches == []
        assert provider.inputs == []
        assert registry.embedded_tool_count == 0

    def test_failed_rebuild_degrades_to_the_full_list(self, monkeypatch):
        from fsm_llm.agents.semantic_tools import SemanticToolRegistry
        from fsm_llm.logging import logger

        provider = _EmbeddingProvider(fail=True)
        _patch_embedding(monkeypatch, provider)
        registry = SemanticToolRegistry(auto_embed=False)
        for i in range(registry.FALLBACK_THRESHOLD):
            registry.register(_make_tool(i))

        messages: list[str] = []
        logger.enable("fsm_llm")
        sink = logger.add(lambda m: messages.append(str(m)), level="WARNING")
        try:
            assert registry.rebuild_embeddings() == 0
        finally:
            logger.remove(sink)
            logger.disable("fsm_llm")

        assert registry.embedded_tool_count == 0
        assert any("Failed to embed 10 tools" in m for m in messages)
        assert len(registry.retrieve("anything")) == registry.FALLBACK_THRESHOLD


class TestNormalizeToolInput:
    """RA-01 / D-017: the typed ``any`` grammar can only carry an object as a JSON string."""

    def test_empty_json_object_string_is_empty_dict(self):
        assert normalize_tool_input("{}") == {}

    def test_empty_string_keeps_input_wrapper(self):
        assert normalize_tool_input("") == {"input": ""}

    def test_none_dict_and_int_unchanged(self):
        d = {"a": 1}
        assert normalize_tool_input(None) == {}
        assert normalize_tool_input(d) is d
        assert normalize_tool_input(42) == {"input": "42"}


class TestListToolInput:
    """DECISION plan-2026-09-24T091842-c1d5bfbc/D-011: the core ``any`` union
    allows ``array``, so a model can emit a list ``tool_input``. It must reach
    the tool as a list, not as its ``str()`` repr."""

    def test_empty_list_is_wrapped_as_is(self):
        assert normalize_tool_input([]) == {"input": []}

    @staticmethod
    def _list_tool(annotation: Any) -> tuple[Any, list]:
        seen: list = []

        def tag(tags):
            seen.append(tags)
            return f"{type(tags).__name__}:{tags}"

        tag.__annotations__ = {"tags": annotation, "return": str}
        return tool(tag), seen

    _LIST_LIKE = pytest.mark.parametrize(
        "annotation",
        [
            list[str],
            typing.List[str],  # noqa: UP006
            typing.Optional[list[str]],  # noqa: UP045
            list[int] | None,
            typing.Sequence[str],
            tuple[str, ...],
        ],
        ids=["list-str", "List-str", "Optional", "pipe-None", "Sequence", "tuple"],
    )


_AB_SCHEMA = {"properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}}


def _run_ab(fn, schema=None):
    registry = ToolRegistry()
    registry.register_function(fn, name="t", parameter_schema=schema or _AB_SCHEMA)
    return registry.execute(ToolCall(tool_name="t", parameters={"a": 2, "b": 3}))


class TestDictParamToolDetection:
    """DECISION plan-2026-09-24T091842-c1d5bfbc/D-024: a single-``params``-dict
    tool must be called with its dict also when the annotation is a ``dict[...]``
    generic or a string (``from __future__ import annotations``, as in this
    file). Keyword tools and a dict-typed parameter that the schema names keep
    their existing calling convention."""


class TestKwargsOnlyTool:
    """DECISION plan-2026-09-24T091842-c1d5bfbc/D-024 (review W5): a tool whose
    only parameter is ``**kwargs`` (a zero-argument MCP tool's ``execute``, the
    monitor's stub tools) is called with keyword arguments, not with the
    parameters dict as one positional argument."""


class TestToolArgumentBinding:
    """TOOL-01/02/03 (plan-2026-09-29T103145-06a5ec0a step 7): arguments are
    bound against the signature before the call, a tool runs at most once per
    ``execute``, and a fallback never feeds a named optional to a missing
    required parameter."""

    @staticmethod
    def _query_limit_registry(got: list, schema: bool = True) -> ToolRegistry:
        def f(query: str, limit: int = 5) -> str:
            got.append((query, limit))
            return "ok"

        registry = ToolRegistry()
        registry.register_function(
            f,
            name="f",
            description="d",
            parameter_schema=(
                {
                    "properties": {
                        "query": {"type": "string"},
                        "limit": {"type": "integer"},
                    },
                    "required": ["query"],
                }
                if schema
                else {}
            ),
        )
        return registry

    def test_body_type_error_runs_tool_once_and_fails(self):
        calls: list[str] = []

        def writer(path: str) -> str:
            calls.append(path)
            raise TypeError("body bug after side effect")

        registry = ToolRegistry()
        registry.register_function(
            writer,
            name="writer",
            description="d",
            parameter_schema={
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        )
        result = registry.execute(
            ToolCall(tool_name="writer", parameters={"path": "a"})
        )
        assert calls == ["a"]
        assert not result.success
        assert "body bug after side effect" in (result.error or "")

    def test_body_type_error_after_fallback_mapping_runs_once(self):
        calls: list[str] = []

        def writer(path: str) -> str:
            calls.append(path)
            raise TypeError("body bug")

        registry = ToolRegistry()
        registry.register_function(
            writer,
            name="writer",
            description="d",
            parameter_schema={"properties": {"path": {"type": "string"}}},
        )
        result = registry.execute(ToolCall(tool_name="writer", parameters={"p": "a"}))
        assert calls == ["a"]
        assert not result.success

    def test_async_body_type_error_runs_once(self):
        calls: list[str] = []

        async def writer(path: str, mode: str = "w") -> str:
            calls.append(path)
            raise TypeError("async body bug")

        registry = ToolRegistry()
        registry.register_function(
            writer,
            name="writer",
            description="d",
            parameter_schema={"properties": {"path": {"type": "string"}}},
        )
        result = registry.execute(
            ToolCall(tool_name="writer", parameters={"path": "a"})
        )
        assert calls == ["a"]
        assert not result.success

    def test_named_optional_is_never_mapped_to_missing_required(self):
        got: list = []
        registry = self._query_limit_registry(got)
        result = registry.execute(ToolCall(tool_name="f", parameters={"limit": 3}))
        assert got == []
        assert not result.success
        assert "query" in (result.error or "")

    @pytest.mark.parametrize("annotation", [None, dict, dict[str, Any]])
    def test_register_function_keeps_legacy_single_dict_param(self, annotation):
        seen: list = []

        def legacy(params):
            seen.append(params)
            return "ok"

        if annotation is not None:
            legacy.__annotations__ = {"params": annotation}
        registry = ToolRegistry()
        registry.register_function(legacy, name="legacy", description="d")
        assert registry.get("legacy").parameter_schema == {}
        result = registry.execute(
            ToolCall(tool_name="legacy", parameters={"input": "x"})
        )
        assert result.success, result.error
        assert seen == [{"input": "x"}]


class _RuleModel(BaseModel):
    x: int


class _Point(typing.TypedDict):
    x: int


def _real(fn, **annotations):
    """Give ``fn`` real (not string) annotations: this module uses
    ``from __future__ import annotations``, and a string ``"dict"`` takes a
    different branch of the dispatch than the object ``dict``."""
    fn.__annotations__ = annotations
    return fn


def _positional_bare(seen):
    def f(payload: dict) -> str:
        seen.append(payload)
        return "ok"

    return _real(f, payload=dict)


def _positional_default(seen):
    def f(payload: dict = None) -> str:
        seen.append(payload)
        return "ok"

    return _real(f, payload=dict)


def _positional_only(seen):
    def f(payload: dict, /) -> str:
        seen.append(payload)
        return "ok"

    return _real(f, payload=dict)


def _positional_star(seen):
    def f(*args: dict) -> str:
        seen.append(args[0])
        return "ok"

    return _real(f, args=dict)


def _signature_cases():
    """(id, function) pairs: each signature in a different shape."""

    def dict_bare(p: dict) -> str: ...

    def dict_generic(p: dict[str, Any]) -> str: ...

    def one_int_kwargs(a: int, **kw) -> str: ...

    def kwonly_dict(*, payload: dict[str, Any]) -> str: ...

    def kwonly_dict_bare(*, payload: dict) -> str: ...

    def kwonly_dict_default(*, payload: dict = None) -> str: ...

    _real(kwonly_dict_bare, payload=dict)
    _real(kwonly_dict_default, payload=dict)

    def dict_beside_int(n: int, p: dict[str, Any]) -> str: ...

    def dict_beside_unannotated(p: dict[str, Any], q) -> str: ...

    def kwonly_optional_dict(*, p: typing.Optional[dict[str, Any]] = None) -> str: ...  # noqa: UP045

    def kwonly_mapping(*, p: collections.abc.Mapping[str, Any]) -> str: ...

    def kwonly_mutable_mapping(
        *, p: collections.abc.MutableMapping[str, Any]
    ) -> str: ...

    def kwonly_typeddict(*, p: _Point) -> str: ...

    def mapping_beside_int(n: int, p: typing.Mapping[str, int]) -> str: ...

    _real(kwonly_mapping, p=collections.abc.Mapping[str, Any])
    _real(kwonly_mutable_mapping, p=collections.abc.MutableMapping[str, Any])
    _real(kwonly_typeddict, p=_Point)
    _real(mapping_beside_int, n=int, p=typing.Mapping[str, int])

    def lone_kwargs(**kwargs: Any) -> str: ...

    def lone_args(*args) -> str: ...

    def int_and_args(a: int, *args: int) -> str: ...

    def optional_and_default(a: typing.Optional[int] = None, b: str = "x") -> str: ...  # noqa: UP045

    def list_int(items: list[int]) -> str: ...

    def pydantic_model(m: _RuleModel) -> str: ...

    return [
        ("dict", dict_bare),
        ("dict-generic", dict_generic),
        ("kwonly-dict", kwonly_dict),
        ("kwonly-dict-bare", kwonly_dict_bare),
        ("kwonly-dict-default", kwonly_dict_default),
        ("dict-beside-int", dict_beside_int),
        ("dict-beside-unannotated", dict_beside_unannotated),
        ("kwonly-optional-dict", kwonly_optional_dict),
        ("kwonly-mapping", kwonly_mapping),
        ("kwonly-mutable-mapping", kwonly_mutable_mapping),
        ("kwonly-typeddict", kwonly_typeddict),
        ("mapping-beside-int", mapping_beside_int),
        ("int-and-kwargs", one_int_kwargs),
        ("lone-kwargs", lone_kwargs),
        ("lone-args", lone_args),
        ("int-and-args", int_and_args),
        ("optional-and-default", optional_and_default),
        ("list-int", list_int),
        ("pydantic-model", pydantic_model),
    ]


def _registered(fn):
    registry = ToolRegistry()
    registry.register_function(fn, name="t")
    return registry.get("t")


class TestOneSchemaRule:
    """DECISION plan-2026-11-06T093029-0068b055/D-009 (F-AB-05): ``@tool`` and
    ``register_function`` infer a tool's schema by one rule, and a function
    that takes ``**kw`` receives every key the model sends."""

    def test_the_lone_value_fallback_still_serves_a_scalar_parameter(self):
        """RED guard: a misnamed key for a str/int parameter is still remapped."""
        seen: list = []

        def fn(*, payload) -> str:
            seen.append(payload)
            return "ok"

        _real(fn, payload=str)
        registry = ToolRegistry()
        registry.register_function(fn, name="s")
        result = registry.execute(ToolCall(tool_name="s", parameters={"text": "hi"}))
        assert result.success, result.error
        assert seen == ["hi"]

    def _run_kwonly(self, fn):
        """Register ``fn`` and call it with ``payload={"x": 1}``; the schema
        must name ``payload``."""
        registry = ToolRegistry()
        registry.register_function(fn, name="kw", description="d")
        assert list(registry.get("kw").parameter_schema["properties"]) == ["payload"]
        return registry.execute(
            ToolCall(tool_name="kw", parameters={"payload": {"x": 1}})
        )

    def test_model_visible_schema_of_a_lone_dict_tool_is_empty_object(self):
        @tool
        def run(params: dict) -> str:
            return "ok"

        registry = ToolRegistry()
        registry.register(run._tool_definition)
        assert registry.get_json_schemas()[0]["function"]["parameters"] == {
            "type": "object",
            "properties": {},
        }


def _search(query: str, limit: int = 5) -> str:
    return f"{query}:{limit}"


async def _asearch(query: str) -> str:
    return f"aio {query}"


class _Obj:
    def __call__(self, query: str) -> str:
        return f"obj {query}"


class _AObj:
    async def __call__(self, query: str) -> str:
        return f"aobj {query}"


class _Meth:
    def go(self, query: str) -> str:
        return f"meth {query}"


def _posonly(query: str, /, limit: int = 5) -> str:
    return f"{query}:{limit}"


_SHAPES = [
    ("partial", functools.partial(_search, limit=2), {"query": "x"}, "x:2"),
    ("callable_object", _Obj(), {"query": "x"}, "obj x"),
    ("async_partial", functools.partial(_asearch), {"query": "x"}, "aio x"),
    ("async_callable_object", _AObj(), {"query": "x"}, "aobj x"),
    ("bound_method", _Meth().go, {"query": "x"}, "meth x"),
    ("positional_only", _posonly, {"query": "x"}, "x:5"),
    ("positional_only_both", _posonly, {"query": "x", "limit": 3}, "x:3"),
]


class TestRegisterFunctionShapes:
    def test_positional_only_missing_value_is_a_failed_call(self):
        runs: list[str] = []

        def two(query: str, /, limit: int = 5) -> str:
            runs.append(query)
            return query

        registry = ToolRegistry()
        registry.register_function(two, name="two", description="d")
        result = registry.execute(ToolCall(tool_name="two", parameters={"limit": 3}))
        assert result.success is False
        assert runs == []
