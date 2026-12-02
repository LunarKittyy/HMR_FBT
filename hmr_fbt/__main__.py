"""Entry point: python -m hmr_fbt."""
import queue
import sys

from . import CONSOLE_QUEUE


class _ConsoleStream:
    """Thread-safe stream tee that forwards stdout/stderr to the GUI console."""

    def __init__(self, orig) -> None:
        self._orig = orig
        self.encoding = getattr(orig, "encoding", "utf-8") or "utf-8"

    def write(self, data: str) -> int:
        if not data:
            return 0
        if self._orig is not None:
            try:
                self._orig.write(data)
            except Exception:
                pass
        try:
            CONSOLE_QUEUE.put_nowait(data)
        except queue.Full:
            try:
                CONSOLE_QUEUE.get_nowait()
                CONSOLE_QUEUE.put_nowait(data)
            except Exception:
                pass
        return len(data)

    def flush(self) -> None:
        if self._orig is not None:
            try:
                self._orig.flush()
            except Exception:
                pass

    def isatty(self) -> bool:
        return False



sys.stdout = _ConsoleStream(sys.stdout)
sys.stderr = _ConsoleStream(sys.stderr)

from .app import App  # noqa: E402  (after the stream redirect, before heavy imports run)

App().run()
