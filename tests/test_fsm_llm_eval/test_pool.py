"""Tests for fsm_llm.eval.pool: SIGTERM takes the Ctrl-C path, for the run only."""

from __future__ import annotations

import signal

import pytest

from fsm_llm.eval.pool import sigterm_as_interrupt


class TestSigtermAsInterrupt:
    """`sigterm_as_interrupt`: the handler lives for the run only."""

    def test_sigterm_raises_keyboard_interrupt_and_the_handler_is_restored(self):
        before = signal.getsignal(signal.SIGTERM)
        with sigterm_as_interrupt():
            assert signal.getsignal(signal.SIGTERM) is not before
            with pytest.raises(KeyboardInterrupt):
                signal.raise_signal(signal.SIGTERM)
        assert signal.getsignal(signal.SIGTERM) is before

    def test_the_handler_is_restored_when_the_block_raises(self):
        before = signal.getsignal(signal.SIGTERM)
        with pytest.raises(RuntimeError):
            with sigterm_as_interrupt():
                raise RuntimeError("boom")
        assert signal.getsignal(signal.SIGTERM) is before
