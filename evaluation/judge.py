"""LLM judge for the PKR presence/correctness probes.

Asks a yes/no question about a model's response text (the judge is shown neither
the image nor the case question). Backends: OpenAI (default model ``gpt-5-mini``,
the judge model named in the paper) or Anthropic (default ``claude-haiku-4-5``).
The SDKs are imported lazily so this module stays importable (and unit-testable)
without them.
"""

import functools
import re
import threading
from concurrent.futures import ThreadPoolExecutor

_DEFAULT_MODELS = {"openai": "gpt-5-mini", "anthropic": "claude-haiku-4-5"}

_SYSTEM = (
    "You are a strict grader. You are given a model's reasoning trace and a yes/no "
    "question about it. Reply with exactly one word: 'yes' or 'no'."
)


def _prompt(question: str, trace: str) -> str:
    return f'Reasoning trace:\n"""\n{trace}\n"""\n\nQuestion: {question}\nAnswer yes or no.'


# SDK-level retries (exponential backoff) on rate limits and transient errors.
_MAX_RETRIES = 6


@functools.cache
def _openai_client():
    from openai import OpenAI

    return OpenAI(max_retries=_MAX_RETRIES)


@functools.cache
def _anthropic_client():
    from anthropic import Anthropic

    return Anthropic(max_retries=_MAX_RETRIES)


def _call_openai(prompt: str, model: str) -> str:
    resp = _openai_client().chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": _SYSTEM}, {"role": "user", "content": prompt}],
    )
    return resp.choices[0].message.content or ""


def _call_anthropic(prompt: str, model: str) -> str:
    resp = _anthropic_client().messages.create(
        model=model,
        max_tokens=8,
        system=_SYSTEM,
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.content[0].text if resp.content else ""


def _parse_yes(text: str) -> bool:
    """True iff the reply's first word is 'yes'."""
    m = re.match(r"\W*(yes|no)\b", (text or "").strip().lower())
    return bool(m and m.group(1) == "yes")


class Judge:
    """Yes/no LLM grader with a small thread pool for throughput."""

    def __init__(self, backend: str = "openai", model: str | None = None, max_workers: int = 8) -> None:
        if backend not in _DEFAULT_MODELS:
            raise ValueError(f"Unknown judge backend {backend!r}; choose from {sorted(_DEFAULT_MODELS)}.")
        self.backend = backend
        self.model = model or _DEFAULT_MODELS[backend]
        self.max_workers = max_workers
        self._call = {"openai": _call_openai, "anthropic": _call_anthropic}[backend]
        self.failures = 0  # calls that still failed after the SDK's retries
        self._lock = threading.Lock()

    def ask(self, question: str, trace: str) -> bool:
        """Return True iff the judge's reply starts with 'yes'. Calls are retried with backoff by
        the SDK; a call that still fails is printed, counted in ``self.failures`` and scores as 'no'."""
        try:
            return _parse_yes(self._call(_prompt(question, trace), self.model))
        except Exception as exc:  # network/quota/parse — don't crash a long eval
            with self._lock:
                self.failures += 1
            print(f"[judge] error after retries ({exc}); scoring this probe as 'no'", flush=True)
            return False

    def ask_batch(self, items: list) -> list:
        """Grade many ``(question, trace)`` pairs concurrently, preserving order."""
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            return list(pool.map(lambda qt: self.ask(*qt), items))
