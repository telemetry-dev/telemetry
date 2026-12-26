"""Forked child processes for the tests."""

from __future__ import annotations

import ctypes
import os
import signal
import sys
import time
import traceback
from collections.abc import Callable

import pytest

import telemetry_dev._prompts as prompts_module


def in_fork(child: Callable[[], str], fork: Callable[[], int] | None = None) -> str:
    """Run ``child`` in a process that ``fork`` (by default ``os.fork``) makes, and return its
    result, or the repr of its exception or of an exception in a fork hook of the prompt module.
    The parent kills a child that does not end in 10 s, and the test fails."""
    # Python ignores an exception in a fork hook and only gives it to sys.unraisablehook. The
    # hooks of OpenTelemetry raise after an earlier test discards its batch processor.
    hook_errors: list[BaseException | None] = []

    def record(unraisable: sys.UnraisableHookArgs) -> None:
        frames = traceback.extract_tb(unraisable.exc_traceback)
        if any(frame.filename == prompts_module.__file__ for frame in frames):
            hook_errors.append(unraisable.exc_value)

    previous_hook = sys.unraisablehook
    parent = os.getpid()
    read_end, write_end = os.pipe()
    sys.unraisablehook = record
    try:
        pid = (fork or os.fork)()
    finally:
        sys.unraisablehook = previous_hook
    # Not pid == 0: a fork function that forks more than one time can return a pid in a child.
    if os.getpid() != parent:
        try:
            os.close(read_end)
            try:
                result = repr(hook_errors[0]) if hook_errors else child()
            except BaseException as exc:
                result = repr(exc)
            os.write(write_end, result.encode())
        finally:
            # The child must not return into pytest.
            os._exit(0)
    os.close(write_end)
    with os.fdopen(read_end, "rb") as reader:
        deadline = time.monotonic() + 10
        while os.waitpid(pid, os.WNOHANG) == (0, 0):
            if time.monotonic() > deadline:
                os.kill(pid, signal.SIGKILL)
                os.waitpid(pid, 0)
                pytest.fail("The forked process did not end in 10 s")
            time.sleep(0.01)
        result = reader.read().decode()
    assert hook_errors == []
    return result


def fork_without_hooks() -> int:
    """fork() of the C library, as C code that forks calls it: no os.register_at_fork hook runs.
    PyDLL keeps the GIL across the call, so the child has it."""
    return ctypes.PyDLL(None).fork()
