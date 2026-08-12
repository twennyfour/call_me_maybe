"""Entry point for ``uv run python -m src``."""

import sys

from .cli import main

sys.exit(main())
