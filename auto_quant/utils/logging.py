"""Logging for AutoQuant.

Use a colorized :mod:`rich` handler when a real terminal is available, matching
the single-GPU interactive look even under ``torchrun`` or ``| tee``.

``torchrun`` (and pipes) make worker ``stderr`` a non-TTY, which would otherwise
disable live progress bars. When ``/dev/tty`` is available we paint rich there
instead — same in-place spinner/bar as a direct single-process run. If there is
no controlling terminal, fall back to forcing ANSI on stderr (OLMo-core /
Beaker ``FORCE_COLOR`` style).

Non-rank0 under torchrun stays plain (usually redirected to per-rank log files).

Environment overrides:
    ``AUTOQUANT_NONINTERACTIVE`` / ``NO_COLOR`` -> force plain output.
    ``AUTOQUANT_FORCE_RICH`` / ``AUTOQUANT_RICH_LOGGING`` -> force rich even
        without a TTY (ANSI on stderr).
"""

from __future__ import annotations

import logging
import os
import sys

logger = logging.getLogger("auto_quant")

_CONSOLE = None
_TTY_FILE = None  # keep /dev/tty open for the process lifetime

# Explicit color design: make the log theme (``log.time`` / ``logging.level.*`` /
# ``log.path``) explicit and add matching progress-bar styles so the quantization
# bar shares the palette.
_THEME_STYLES = {
    "log.time": "dim cyan",
    "log.path": "dim",
    "logging.level.debug": "dim green",
    "logging.level.info": "bold cyan",
    "logging.level.warning": "bold yellow",
    "logging.level.error": "bold red",
    "logging.level.critical": "bold white on red",
    # Quantization progress bar.
    "progress.description": "cyan",
    "progress.percentage": "bold green",
    "progress.elapsed": "dim",
    "progress.remaining": "dim cyan",
    "bar.complete": "green",
    "bar.finished": "bold green",
    "bar.pulse": "cyan",
}


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _stderr_is_tty() -> bool:
    isatty = getattr(sys.stderr, "isatty", None)
    return bool(isatty and isatty())


def _under_torchrun() -> bool:
    """True when launched via torchrun / torch.distributed.elastic."""
    if "TORCHELASTIC_RUN_ID" in os.environ or "LOCAL_RANK" in os.environ:
        return True
    try:
        return int(os.environ.get("WORLD_SIZE", "1")) > 1
    except ValueError:
        return False


def _process_rank() -> int:
    try:
        return int(os.environ.get("RANK", "0"))
    except ValueError:
        return 0


def _open_controlling_tty():
    """Return an open write handle to the controlling terminal, or ``None``."""
    global _TTY_FILE
    if _TTY_FILE is not None and not _TTY_FILE.closed:
        return _TTY_FILE
    try:
        _TTY_FILE = open("/dev/tty", "w", buffering=1)
    except OSError:
        _TTY_FILE = None
    return _TTY_FILE


def _want_rich() -> bool:
    """Whether to enable rich logging / progress bars.

    Preference order:
      1. ``AUTOQUANT_FORCE_RICH`` / ``AUTOQUANT_RICH_LOGGING`` -> on
      2. ``AUTOQUANT_NONINTERACTIVE`` / ``NO_COLOR`` -> off
      3. non-rank0 under torchrun -> off (avoid N duplicate UIs)
      4. stderr is a TTY, or ``/dev/tty`` is available, or torchrun rank0 -> on
    """
    if _env_flag("AUTOQUANT_FORCE_RICH") or _env_flag("AUTOQUANT_RICH_LOGGING"):
        return True
    if _env_flag("AUTOQUANT_NONINTERACTIVE") or _env_flag("NO_COLOR"):
        return False
    try:
        import rich  # noqa: F401
    except Exception:
        return False
    if _under_torchrun() and _process_rank() != 0:
        return False
    if _stderr_is_tty():
        return True
    # Piped stderr (torchrun / tee): still rich if a real terminal exists.
    if _open_controlling_tty() is not None:
        return True
    # No controlling TTY (batch): rank0 under torchrun can still emit ANSI.
    return _under_torchrun() and _process_rank() == 0


def get_console():
    """Return the shared rich ``Console``, or ``None`` when plain mode."""
    global _CONSOLE
    if _CONSOLE is not None:
        return _CONSOLE
    if not _want_rich():
        return None
    from rich.console import Console
    from rich.theme import Theme

    # Prefer a real TTY so live progress matches single-GPU interactive runs.
    # stderr is often a pipe under torchrun / tee; /dev/tty bypasses that.
    stream = sys.stderr
    force = False
    if not _stderr_is_tty():
        tty = _open_controlling_tty()
        if tty is not None:
            stream = tty
        else:
            force = True  # batch / no tty: ANSI on the pipe (Beaker-style)

    _CONSOLE = Console(
        file=stream,
        theme=Theme(_THEME_STYLES),
        force_terminal=True if force else None,
        force_interactive=True if force else None,
    )
    return _CONSOLE


def _build_handler() -> logging.Handler:
    console = get_console()
    if console is not None:
        from rich.logging import RichHandler

        handler: logging.Handler = RichHandler(
            console=console,
            show_time=True,
            show_level=True,
            show_path=True,
            markup=False,
            rich_tracebacks=True,
            tracebacks_show_locals=False,
            log_time_format="[%m-%d %H:%M:%S]",
        )
        # RichHandler renders time/level/path itself; the format is just the body.
        handler.setFormatter(logging.Formatter("%(message)s"))
        return handler

    # Plain sink (pipes / files). Format kept identical to the historical one so
    # existing log parsing / grep patterns keep working.
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s - %(levelname)s - %(name)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    return handler


def _configure() -> None:
    # Idempotent: drop any handler we previously installed so a re-import (or a
    # call to reconfigure()) never duplicates every log line.
    for h in list(logger.handlers):
        if getattr(h, "_auto_quant", False):
            logger.removeHandler(h)
    handler = _build_handler()
    handler._auto_quant = True  # type: ignore[attr-defined]
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    # Don't bubble up to the root logger (avoids duplicate lines if some library
    # calls logging.basicConfig()).
    logger.propagate = False


def reconfigure() -> None:
    """Rebuild the handler (e.g. after redirecting stderr or setting env vars)."""
    global _CONSOLE
    _CONSOLE = None
    _configure()


class _NullProgress:
    """No-op stand-in for :class:`rich.progress.Progress` on non-TTY sinks.

    Lets call sites use the same ``with get_progress_bar() as bar:`` idiom
    without spraying carriage-return control chars into log files.
    """

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def add_task(self, *_, **__):
        return 0

    def advance(self, *_, **__):
        pass

    def update(self, *_, **__):
        pass

    def start(self):
        pass

    def stop(self):
        pass


def get_progress_bar(*columns, transient: bool = False):
    """Return a configured rich ``Progress`` when rich is enabled, else a no-op.

    Example::

        with get_progress_bar() as bar:
            task = bar.add_task("quantizing layers", total=n_layers)
            for i in range(n_layers):
                ...
                bar.advance(task)
    """
    console = get_console()
    if console is None:
        return _NullProgress()
    from rich.progress import (
        BarColumn,
        MofNCompleteColumn,
        Progress,
        SpinnerColumn,
        TaskProgressColumn,
        TextColumn,
        TimeElapsedColumn,
        TimeRemainingColumn,
    )

    if not columns:
        columns = (
            SpinnerColumn(style="cyan"),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(complete_style="bar.complete", finished_style="bar.finished"),
            TaskProgressColumn(),
            MofNCompleteColumn(),
            TextColumn("[progress.elapsed]elapsed"),
            TimeElapsedColumn(),
            TextColumn("[progress.remaining]eta"),
            TimeRemainingColumn(),
        )
    return Progress(*columns, console=console, transient=transient)


def install_rich_traceback() -> None:
    """Enable rich-rendered uncaught-exception tracebacks when rich is on."""
    console = get_console()
    if console is None:
        return
    from rich.traceback import install

    install(console=console, show_locals=False)


_configure()
