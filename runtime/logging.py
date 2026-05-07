from __future__ import annotations

import os
import sys
from pathlib import Path


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()

    def isatty(self):
        return any(getattr(stream, "isatty", lambda: False)() for stream in self.streams)


def setup_logging() -> None:
    log_path = os.getenv("GENAI_DES_LOG_FILE", "").strip()

    if not log_path:
        return

    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    log_file = open(log_path, "w", encoding="utf-8", buffering=1)

    stdout = sys.stdout
    stderr = sys.stderr

    sys.stdout = Tee(stdout, log_file)
    sys.stderr = Tee(stderr, log_file)