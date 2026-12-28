"""Allow invoking the CLI via `python -m gaia_chromaticity ...`."""
from __future__ import annotations

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
