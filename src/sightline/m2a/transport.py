"""The CLI transport and the circuit breaker for scripted model calls.

The CLI transport (``CliCaller``: opencode or kilo) serves the verifiers and the
blind reader; the HTTP one (``local_transport.LocalVLLM``) serves the annotator.
Two guards matter in a long run:

1. every opencode call is archived, so scripted sessions stay out of the session list;
2. a rate limit stops the pool *before* another call is submitted, rather than
   turning into a blank row that looks like an annotation failure.

The 429 event in the tests was captured from a real run, not invented.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

RATE_LIMIT_STATUSES = frozenset({402, 429})
_RATE_TEXT = re.compile(r"rate limit|quota|credit|usage limit|insufficient", re.IGNORECASE)


class TransportError(RuntimeError):
    """A call failed for a reason other than rate limiting."""


class RateLimited(TransportError):
    """The provider refused the call; stop submitting more work."""

    def __init__(self, status: int | None, message: str) -> None:
        self.status = status
        self.message = message
        super().__init__(f"rate limited (HTTP {status}): {message}")


def _raise_error_event(error: dict[str, Any]) -> None:
    status = error.get("status")
    try:
        status = int(status) if status is not None else None
    except (TypeError, ValueError):
        status = None
    message = str(error.get("message") or "")
    body = json.dumps(error)
    rate_limited = (
        status in RATE_LIMIT_STATUSES
        or error.get("type") == "provider.quota"
        or bool(_RATE_TEXT.search(message) or _RATE_TEXT.search(body))
    )
    if rate_limited:
        raise RateLimited(status=status, message=message or body[:200])
    raise TransportError(message or body[:200])


def _events(stdout: str):
    for line in stdout.splitlines():
        try:
            yield json.loads(line)
        except json.JSONDecodeError:
            continue


def parse_cli_events(stdout: str, returncode: int) -> tuple[str, dict[str, Any] | None]:
    """Read the JSON event stream, raising on provider errors.

    Events are parsed before the return code is checked: a 429 arrives as both an
    ``error`` event and exit code 1, and the event carries the useful status.
    """

    events = list(_events(stdout))
    for event in events:
        if event.get("type") == "error":
            _raise_error_event(event.get("error") or {})
    texts = [e["part"]["text"] for e in events if e.get("type") == "text"]
    finishes = [e["part"].get("tokens") for e in events if e.get("type") == "step_finish"]
    tokens = finishes[-1] if finishes else None
    if returncode != 0:
        raise TransportError(f"CLI exited with code {returncode}")
    return "\n".join(texts).strip(), tokens


class CliCaller:
    """Call one model through its CLI (opencode or kilo), with an optional image.

    The program follows the model's provider: ``kilo/...`` runs through kilo, any
    other model through opencode. Only opencode has ``--archived``, which keeps the
    scripted sessions out of the session list. Every failure becomes a
    ``TransportError`` (or ``RateLimited``), so the pool's guard sees it.
    """

    def __init__(self, model: str, *, timeout: int = 300) -> None:
        self.model = model
        self.timeout = timeout
        self.program = "kilo" if model.startswith("kilo/") else "opencode"

    def args(self, image_path: Path | None, prompt: str) -> list[str]:
        archived = ["--archived"] if self.program == "opencode" else []
        image = ["--file", str(image_path)] if image_path is not None else []
        # The prompt goes before --file: kilo's --file takes every value after it,
        # so a trailing prompt was read as a second file (live call, 2026-12-07).
        head = [self.program, "run", *archived, "--format", "json", "--model", self.model]
        return head + [prompt] + image

    def __call__(self, image_path: Path | None, prompt: str) -> str:
        try:
            result = subprocess.run(
                self.args(image_path, prompt), capture_output=True, text=True, timeout=self.timeout
            )
        except (subprocess.TimeoutExpired, FileNotFoundError) as error:
            raise TransportError(f"{self.program} call failed: {error}") from error
        text, _ = parse_cli_events(result.stdout, result.returncode)
        # A 200 with no text is a failed call, not a cautious verdict. Recording it
        # as can't-tell would hide a broken transport behind a plausible answer.
        if not text:
            raise TransportError(f"{self.program} returned no text")
        return text


class RateLimitGuard:
    """A stop signal shared by every worker in a pool.

    Two trips: a confirmed provider rate limit, or a run of responses with no
    token usage. The second catches a call that failed without emitting a
    structured error event — the signature of the 433 blank rows in the killed
    run. A response with tokens resets the streak, so genuinely unparseable
    answers do not stop the corpus build.
    """

    def __init__(self, empty_limit: int = 10) -> None:
        self.empty_limit = empty_limit
        self.reason: str | None = None
        self.rate_limited = False
        self._consecutive_empty = 0
        self._lock = threading.Lock()

    @property
    def tripped(self) -> bool:
        with self._lock:
            return self.reason is not None

    def note_rate_limit(self, error: RateLimited) -> None:
        with self._lock:
            self.rate_limited = True
            if self.reason is None:
                self.reason = f"rate limited (HTTP {error.status}): {error.message}"

    def note_transport_error(self, error: TransportError) -> None:
        with self._lock:
            if self.reason is None:
                self.reason = f"transport error: {error}"

    def observe(self, row: dict[str, Any]) -> None:
        with self._lock:
            if self.reason is not None:
                return
            if row.get("tokens_in") is None and row.get("tokens_out") is None:
                self._consecutive_empty += 1
                if self._consecutive_empty >= self.empty_limit:
                    self.reason = f"{self.empty_limit} consecutive responses with no token usage"
            else:
                self._consecutive_empty = 0


def _settle(future, on_row, guard: RateLimitGuard) -> int:
    """Record one finished call; returns 1 when it produced a row."""

    try:
        row = future.result()
    except RateLimited as error:
        guard.note_rate_limit(error)
        return 0
    except TransportError as error:
        guard.note_transport_error(error)
        return 0
    on_row(row)
    guard.observe(row)
    return 1


def run_pool(
    pending: list[dict[str, Any]],
    work: Callable[[dict[str, Any]], dict[str, Any]],
    on_row: Callable[[dict[str, Any]], None],
    workers: int,
    guard: RateLimitGuard,
) -> int:
    """Run at most `workers` calls in flight and submit no more once guarded.

    Submitting all futures up front — what the killed run did — means stopping
    the result loop does not stop the calls. Here a new task is submitted only
    when an in-flight one finishes and the guard has not tripped.
    """

    remaining = iter(pending)
    completed = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:

        def submit() -> set:
            record = next(remaining, None)
            return set() if record is None else {pool.submit(work, record)}

        inflight: set = set().union(*(submit() for _ in range(workers)))
        while inflight:
            done, inflight = wait(inflight, return_when=FIRST_COMPLETED)
            completed += sum(_settle(future, on_row, guard) for future in done)
            if not guard.tripped:
                inflight |= submit()
    return completed


def _stop_reason(guard: RateLimitGuard, waits: int, max_waits: int) -> str | None:
    """Why the retry loop must stop now, or None when it should wait for the quota."""

    if not guard.rate_limited:
        return f"[retry] stopped: {guard.reason}"
    if waits >= max_waits:
        return f"[retry] stopped: {max_waits} waits exhausted"
    return None


def retry_loop(
    pending: list[dict[str, Any]],
    work: Callable[[dict[str, Any]], dict[str, Any]],
    on_row: Callable[[dict[str, Any]], None],
    workers: int,
    *,
    empty_limit: int = 10,
    wait_seconds: int = 3600,
    max_waits: int = 120,
    sleeper: Callable[[int], None] = time.sleep,
    reporter: Callable[..., None] = print,
) -> tuple[int, int]:
    """Resume after each quota window, waiting only on a confirmed rate limit.

    Returns the number of distinct rows completed and the number of waits used.
    A record whose call failed is left in ``remaining`` and retried next window;
    the rows that did complete are never re-annotated.
    """

    remaining = list(pending)
    completed = waits = 0
    while remaining:
        guard = RateLimitGuard(empty_limit=empty_limit)
        finished: set[Any] = set()

        def tracked(row: dict[str, Any], finished: set[Any] = finished) -> None:
            on_row(row)
            finished.add(row.get("id"))

        run_pool(remaining, work, tracked, workers, guard)
        completed += len(finished)
        remaining = [row for row in remaining if row.get("id") not in finished]
        if not (guard.tripped and remaining):
            break
        stop = _stop_reason(guard, waits, max_waits)
        if stop:
            reporter(stop)
            sys.stdout.flush()
            break
        waits += 1
        reporter(
            f"[retry] quota window {waits}/{max_waits}: "
            f"{completed} done, {len(remaining)} left; waiting {wait_seconds}s"
        )
        # A redirected log is block-buffered; without this the wait line would
        # stay invisible for the whole hour.
        sys.stdout.flush()
        sleeper(wait_seconds)
    return completed, waits
