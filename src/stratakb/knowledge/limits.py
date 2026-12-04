"""Limits a front end checks while it parses its input.

Kept apart from add_folder, which imports the database and ingestion code, so
a command line can check a value before it needs any of that.
"""

from __future__ import annotations

import math


def max_file_size_error(size_mb: float) -> str | None:
    """Why size_mb is not a usable --max-file-size, or None when it is."""
    # float() also accepts inf and nan; neither is a size
    if math.isfinite(size_mb) and size_mb > 0:
        return None
    return "must be a finite number above 0"
