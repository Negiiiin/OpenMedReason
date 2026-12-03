"""Memory-safe streaming readers for large JSON-array / JSONL datasets.

Kept dependency-free (stdlib only) so it is cheap to import and easy to test.
"""

import json
from collections.abc import Iterator
from pathlib import Path


def iter_json_array(f, chunk_size: int = 1 << 20) -> Iterator[dict]:
    """Yield each element of a top-level JSON array from an open text stream.

    Keeps a single growing buffer and never re-reads the stream behind data it
    has already pulled in, so it is correct regardless of element size vs.
    chunk size (a naive char-by-char + bulk-read mix silently drops records).
    """
    dec = json.JSONDecoder()
    buf = ""

    def fill() -> bool:
        """Append one chunk to buf; return False at EOF."""
        nonlocal buf
        more = f.read(chunk_size)
        if not more:
            return False
        buf += more
        return True

    def skip_ws() -> bool:
        """Drop leading whitespace; return False if EOF reached with nothing left."""
        nonlocal buf
        while True:
            buf = buf.lstrip()
            if buf:
                return True
            if not fill():
                return False

    if not skip_ws() or buf[0] != "[":
        got = buf[0] if buf else "<EOF>"
        raise ValueError(f"Expected '[' at start of JSON array, got {got!r}")
    buf = buf[1:]

    while True:
        if not skip_ws():
            raise ValueError("Unexpected EOF while parsing JSON array")
        if buf[0] == "]":
            return

        while True:
            try:
                obj, idx = dec.raw_decode(buf)
                break
            except json.JSONDecodeError:
                if not fill():
                    raise
        yield obj
        buf = buf[idx:]

        if not skip_ws():
            raise ValueError("Unexpected EOF after object")
        if buf[0] == "]":
            return
        if buf[0] == ",":
            buf = buf[1:]
            continue
        raise ValueError(f"Unexpected delimiter {buf[0]!r}")


def iter_records(path: Path, chunk_size: int = 1 << 20) -> Iterator[dict]:
    """Stream records from a ``.json`` (array) or ``.jsonl`` (one-per-line) file."""
    path = Path(path)
    if path.suffix.lower() == ".jsonl":
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    yield json.loads(line)
        return
    with path.open("r", encoding="utf-8") as f:
        yield from iter_json_array(f, chunk_size=chunk_size)
