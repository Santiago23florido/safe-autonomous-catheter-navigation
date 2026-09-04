"""Task definitions.

Importing this package registers every task with gymnasium, using string entry points so
that nothing heavyweight is imported until an environment is constructed.
"""

from __future__ import annotations

from .direct import catheter_nav  # noqa: F401  registers the task on import

__all__ = ["catheter_nav"]
