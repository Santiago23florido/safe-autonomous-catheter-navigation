"""Safe autonomous catheter navigation in Isaac Lab.

The package is organised in three import tiers, and the boundary between them is
load-bearing rather than stylistic:

Tier 1 (standard library only)
    :mod:`catheter_nav_lab.paths`, :mod:`catheter_nav_lab.geometry.vessel_spec`,
    :mod:`catheter_nav_lab.assets.catheter_spec`,
    :mod:`catheter_nav_lab.assets.catheter_urdf`,
    :mod:`catheter_nav_lab.safety.cost_spec`.
    Importable on any machine. This is where every physical constant and every piece of
    geometry generation lives, so that all of it is unit-testable without a GPU.

Tier 2 (``numpy`` / ``torch`` / ``trimesh``)
    :mod:`catheter_nav_lab.geometry.centerline`,
    :mod:`catheter_nav_lab.geometry.tube_mesh`,
    :mod:`catheter_nav_lab.safety.cost_terms`,
    :mod:`catheter_nav_lab.navigation.progress`.
    Tests reach these through ``pytest.importorskip``.

Tier 3 (Isaac Lab)
    :mod:`catheter_nav_lab.assets.catheter`, :mod:`catheter_nav_lab.assets.phantom`,
    and everything under :mod:`catheter_nav_lab.tasks`.
    These are imported **lazily**, through module-level ``__getattr__`` hooks and
    function-local imports, and are never touched by the test suite.

The consequence, asserted in ``tests/test_structure.py``: importing this package must not
put ``isaaclab`` or ``omni`` into :data:`sys.modules`. The full test suite therefore runs
on a laptop with no simulator installed, which is what makes the physics constants
reviewable independently of whether the simulation happens to be running.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
