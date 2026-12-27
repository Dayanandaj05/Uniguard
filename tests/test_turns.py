"""The GPU lock: one thread at a time, and nobody waits for more than one turn of the other."""
from __future__ import annotations

import threading
import time

import pytest

from src.live.turns import FairLock


def test_a_greedy_thread_cannot_keep_the_other_waiting() -> None:
    lock, stop, waits = FairLock(), threading.Event(), []

    def greedy() -> None:
        while not stop.is_set():
            with lock:
                time.sleep(0.02)

    t = threading.Thread(target=greedy)
    t.start()
    for _ in range(10):
        time.sleep(0.005)
        began = time.perf_counter()
        with lock:
            waits.append(time.perf_counter() - began)
    stop.set()
    t.join()
    assert max(waits) < 0.1


def test_only_one_thread_is_inside_and_errors_let_go() -> None:
    lock, inside, most = FairLock(), [0], [0]

    def work() -> None:
        for _ in range(200):
            with lock:
                inside[0] += 1
                most[0] = max(most[0], inside[0])
                inside[0] -= 1

    threads = [threading.Thread(target=work) for _ in range(6)]
    [t.start() for t in threads]
    [t.join(10) for t in threads]
    assert most[0] == 1 and not any(t.is_alive() for t in threads)
    with pytest.raises(ValueError):
        with lock:
            raise ValueError
    with lock:
        pass
    with pytest.raises(RuntimeError):
        lock.release()
