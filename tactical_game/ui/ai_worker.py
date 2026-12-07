"""Q9: the AI's search runs on a background thread, so the window never freezes while it thinks.

One request at a time. `request` starts a search, `poll` hands back the finished result (once),
`cancel` stops the running search at its next node, and `close` is called when the match ends or the
window closes. A result that belongs to a request that was cancelled in the meantime is thrown away.
"""
from __future__ import annotations

import threading
from typing import Callable, Optional, Tuple

from tactical_game.ai.search import choose_action
from tactical_game.domain import SearchCancelled
from tactical_game.state import GameState

# What `poll` returns: ("ok", SearchResult) or ("error", Exception)
Outcome = Tuple[str, object]


class AIWorker:
    def __init__(self, search: Callable = choose_action):
        self._search = search                      # (state, depth, cancel_event) -> SearchResult
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._cancel: Optional[threading.Event] = None
        self._ticket = 0                           # bumps on every request and every cancel
        self._outcome: Optional[Outcome] = None
        self._running = False

    @property
    def busy(self) -> bool:
        """True from `request` until `poll` has handed the result over (or `cancel`)."""
        with self._lock:
            return self._running or self._outcome is not None

    def request(self, state: GameState, depth: int):
        self.cancel()
        with self._lock:
            self._ticket += 1
            ticket = self._ticket
            self._cancel = threading.Event()
            self._outcome = None
            self._running = True
            cancel = self._cancel
        self._thread = threading.Thread(target=self._run, args=(state, depth, cancel, ticket),
                                        name="ai-search", daemon=True)
        self._thread.start()

    def _run(self, state: GameState, depth: int, cancel: threading.Event, ticket: int):
        outcome: Optional[Outcome]
        try:
            outcome = ("ok", self._search(state, depth, cancel))
        except SearchCancelled:
            outcome = None
        except Exception as err:                   # a bug in the search must not kill the window
            outcome = ("error", err)
        with self._lock:
            if ticket == self._ticket:             # still the current request
                self._outcome = outcome
                self._running = False

    def poll(self) -> Optional[Outcome]:
        with self._lock:
            out, self._outcome = self._outcome, None
            return out

    def cancel(self):
        with self._lock:
            if self._cancel is not None:
                self._cancel.set()
            self._ticket += 1                      # whatever the old thread returns is stale now
            self._outcome = None
            self._running = False

    def close(self, timeout: float = 1.0):
        self.cancel()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout)
