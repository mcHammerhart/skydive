"""Local log of a Live session: what was heard, looked up, run and answered.

One JSONL file per session in `<data_dir>/live-log` (owner-only), so a failed
"open the first email" can be traced afterwards. It never leaves this Mac. It
holds transcripts, typed text and the names of screen elements, so treat it as
private; known key shapes are scrubbed. The newest KEEP files stay.
Turn it off with `live_log = false`.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from ..redact import redact

KEEP = 20


class LiveLog:
    def __init__(self, data_dir: str | Path):
        self.dir = Path(data_dir).expanduser() / "live-log"
        self.dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        # Names sort by time, also for two sessions within one second.
        ns = time.time_ns()
        day = time.strftime("%Y%m%d-%H%M%S", time.localtime(ns // 10**9))
        stem = f"{day}-{ns % 10**9:09d}"
        # A coarse clock (Windows) can give two sessions the same time: never
        # share a file, add a counter instead.
        for n in range(100):
            self.path = self.dir / (f"{stem}.jsonl" if n == 0 else f"{stem}-{n:02d}.jsonl")
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_APPEND | os.O_WRONLY, 0o600)
                break
            except FileExistsError:
                continue
        else:
            raise FileExistsError(self.path)
        self._fh = os.fdopen(fd, "a", encoding="utf-8")
        for old in sorted(self.dir.glob("*.jsonl"))[:-KEEP]:
            old.unlink(missing_ok=True)

    def write(self, rec: dict[str, Any]) -> None:
        if self._fh.closed:
            return
        line = redact(json.dumps({"time": time.strftime("%H:%M:%S"), **rec}, ensure_ascii=False, default=str))
        self._fh.write(line + "\n")
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()


def open_log(config) -> LiveLog | None:
    """A log for a new session, or None when it is off or cannot be written."""
    if not getattr(config, "live_log", False):
        return None
    try:
        return LiveLog(config.data_dir)
    except OSError as exc:
        print(f"live log unavailable: {type(exc).__name__}", flush=True)
        return None
