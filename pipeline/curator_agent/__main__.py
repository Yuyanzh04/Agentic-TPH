"""Run :mod:`pipeline.curator_agent` as a module."""

import core_engine.config  # noqa: F401 - load project .env before network clients

from .cli import main


if __name__ == "__main__":
    raise SystemExit(main())
