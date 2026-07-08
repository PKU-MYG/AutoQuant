"""Logging for AutoQuant.

Use a colorized :mod:`rich` handler when attached to an interactive terminal,
but fall back to a plain formatter for non-interactive sinks (pipes / redirected
log files such as ``... > run.log``). This keeps interactive runs readable while
never polluting log files with ANSI escape codes. If ``rich`` is unavailable the
module degrades to plain logging.

Environment overrides:
    ``AUTOQUANT_NONINTERACTIVE`` / ``NO_COLOR`` -> force plain output.
    ``AUTOQUANT_FORCE_RICH``                    -> force rich even off-TTY.
"""

from __future__ import annotations

import logging
import os
import sys

logger = logging.getLogger("auto_quant")

_CONSOLE = None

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


def _want_rich() -> bool:
    """True only when a rich, interactive terminal is the right target.

    A ``RichHandler`` is great in a TTY, but emits ANSI escape codes that
    corrupt redirected log files. Gate on ``isatty()`` so piped runs stay
    plain-text and greppable.
    """
    # Explicit opt-in wins over the ambient NO_COLOR / non-interactive hints.
    if _env_flag("AUTOQUANT_FORCE_RICH"):
        return True
    if _env_flag("AUTOQUANT_NONINTERACTIVE") or _env_flag("NO_COLOR"):
        return False
    try:
        import rich  # noqa: F401
    except Exception:
        return False
    isatty = getattr(sys.stderr, "isatty", None)
    return bool(isatty and isatty())


def get_console():
    """Return the shared rich ``Console`` (stderr), or ``None`` when off-TTY."""
    global _CONSOLE
    if _CONSOLE is not None:
        return _CONSOLE
    if not _want_rich():
        return None
    from rich.console import Console
    from rich.theme import Theme

    _CONSOLE = Console(stderr=True, theme=Theme(_THEME_STYLES))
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
    """Return a configured rich ``Progress`` on a TTY, else a silent no-op.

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
    """Enable rich-rendered uncaught-exception tracebacks (interactive only)."""
    console = get_console()
    if console is None:
        return
    from rich.traceback import install

    install(console=console, show_locals=False)


_configure()
