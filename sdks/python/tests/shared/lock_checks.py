"""Checks that each provider package runs on its own delta buffer and locks."""

from __future__ import annotations

import os
import signal
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager
from io import StringIO
from typing import Any

import pytest


def check_signal_handler_inside_a_write(buffer: Any, step: str, handler: str) -> None:
    # A signal handler runs on the thread it interrupts, so one that closes the stream reads
    # the buffer inside a write, and SIGINT raises KeyboardInterrupt there: here right after a
    # delta is appended, right after the waiting deltas are read to be joined onto the tail,
    # and right after text is written to the StringIO.
    reads: list[str] = []
    fired = False

    def run_handler() -> None:
        nonlocal fired
        if not fired:
            fired = True
            if handler == "interrupt":
                raise KeyboardInterrupt
            reads.append(buffer.getvalue())

    class Pending(list[str]):
        def append(self, text: str, /) -> None:
            super().append(text)
            if step == "append":
                run_handler()

        def __iter__(self) -> Iterator[str]:
            yield from super().__iter__()
            if step == "join":
                run_handler()

    class Written(StringIO):
        def write(self, text: str, /) -> int:
            count = super().write(text)
            if step == "write":
                run_handler()
            return count

    buffer._buffer = Written()
    # Distinct deltas, so that a delta written twice shows; 10 characters, so that the first
    # batch of 256 waits as the tail and the second is written to the StringIO with it.
    deltas = [f"{index:010d}" for index in range(600)]
    interrupted: list[tuple[int, str]] = []

    def write_all() -> None:
        for index, delta in enumerate(deltas):
            if index == 256:
                # Hooked once the tail holds the first batch, which a join must not lose or
                # leave for a read to write as well.
                buffer._pending = Pending()
            try:
                buffer.write(delta)
            except KeyboardInterrupt:
                interrupted.append((index, buffer.getvalue()))

    # Without a reentrant lock the read waits forever for its own thread.
    writer = threading.Thread(target=write_all, daemon=True)
    writer.start()
    writer.join(10)
    assert not writer.is_alive(), "the read inside the write waited for the lock it holds"

    text = "".join(deltas)
    assert buffer.getvalue() == text
    if handler == "interrupt":
        # The write that the exception came in had taken its delta.
        [(index, value)] = interrupted
        assert value == "".join(deltas[: index + 1])
    else:
        assert reads
        assert all(text.startswith(value) for value in reads)


def check_buffer_locked_at_a_fork(buffer: Any, read_first: bool) -> None:
    buffer.write("ab")

    def use_buffer() -> None:
        if read_first:
            buffer.getvalue()
        buffer.write("cd")
        assert buffer.getvalue() == "abcd"

    check_lock_held_at_a_fork(buffer._lock, use_buffer)


def check_lock_held_at_a_fork(
    lock: AbstractContextManager[Any], take: Callable[[], object]
) -> None:
    held, release = threading.Event(), threading.Event()

    def hold() -> None:
        with lock:
            held.set()
            release.wait()

    holder = threading.Thread(target=hold, daemon=True)
    holder.start()
    try:
        assert held.wait(10)
        pid = os.fork()
        if pid == 0:
            code = 1
            try:
                # The holder thread does not exist here, so this must not wait for it.
                take()
                code = 0
            finally:
                # The child must not return into pytest.
                os._exit(code)
    finally:
        release.set()
    holder.join(10)
    # A child that waits for the lock fails the test instead of hanging the suite.
    deadline = time.monotonic() + 10
    while (waited := os.waitpid(pid, os.WNOHANG)) == (0, 0):
        if time.monotonic() > deadline:
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
            pytest.fail("The forked process did not end in 10 s")
        time.sleep(0.01)
    assert os.waitstatus_to_exitcode(waited[1]) == 0
