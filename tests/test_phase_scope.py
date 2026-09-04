"""The Phase 1 scope boundary, enforced mechanically.

The README says Phase 1 contains no reinforcement learning: no reward shaping, no policy, no
optimiser, no Lagrange multiplier update, no checkpoints. A claim like that decays the moment
someone adds "just a small reward term to see if it trains". These tests make the claim
executable, so it fails loudly instead of quietly becoming false.

The boundary is drawn in a specific place, and it is worth being precise about it. What is
banned is the **algorithm**, not the environment. ``DirectRLEnv`` is the deliverable here;
what must not appear is anything that would optimise against it.

Standard library only.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXTENSION_ROOT = ROOT / "source" / "catheter_nav_lab"
PACKAGE_ROOT = EXTENSION_ROOT / "catheter_nav_lab"

ALGORITHM_MARKERS = (
    r"^\s*import\s+(skrl|rsl_rl|stable_baselines3|rl_games)\b",
    r"^\s*from\s+(skrl|rsl_rl|stable_baselines3|rl_games)\b",
    r"\btorch\.optim\b",
    r"\.backward\(",
    r"\bnn\.Module\b",
    r"\bPPO\b",
    r"\bActorCritic\b",
)
"""Patterns that would mean an algorithm had arrived.

Deliberately not a ban on the word "policy": the observation dict key is ``"policy"``, and
Isaac Lab's own API uses the term for the observation group. Banning it would produce a test
that has to be worked around, which is worse than no test.
"""


def source_files() -> list[Path]:
    """Return every tracked Python file under ``source/`` and ``scripts/``.

    Uses ``git ls-files`` rather than a glob, so an untracked scratch file left in the tree
    cannot fail the suite and, more importantly, cannot hide a violation either.

    Returns:
        Paths to the tracked Python sources.
    """
    result = subprocess.run(
        ["git", "ls-files", "source", "scripts"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return [ROOT / name for name in result.stdout.split() if name.endswith(".py")]


def strip_prose(text: str) -> str:
    """Remove docstrings and comments, leaving executable code.

    The prose in this project necessarily discusses reinforcement learning, Lagrangian
    methods and PPO, because it explains what Phase 2 will do and why Phase 1 stops short.
    Only the code is subject to the ban.

    Args:
        text: Python source.

    Returns:
        The source with triple-quoted strings and comment lines removed.
    """
    without_docstrings = re.sub(r'"""(?:.|\n)*?"""', "", text)
    return "\n".join(
        line for line in without_docstrings.splitlines() if not line.strip().startswith("#")
    )


@pytest.mark.parametrize("marker", ALGORITHM_MARKERS)
def test_no_learning_algorithm_is_implemented(marker: str) -> None:
    """No RL library, optimiser, backward pass or network appears in executable code.

    Phase 1 builds the environment. Optimising against it is Phase 2, and the algorithm
    should be chosen once the environment has been characterised rather than before.
    """
    offenders = [
        path.relative_to(ROOT).as_posix()
        for path in source_files()
        if re.search(marker, strip_prose(path.read_text(encoding="utf-8")), flags=re.MULTILINE)
    ]
    assert offenders == [], f"{marker!r} appears in {offenders}"


def test_the_reward_is_identically_zero() -> None:
    """``_get_rewards`` returns zeros and computes nothing.

    This is the sharpest edge of the scope boundary. The environment has a reward *signature*
    because ``DirectRLEnv`` requires one; it must not have a reward *function*.
    """
    source = (
        PACKAGE_ROOT / "tasks/direct/catheter_nav/catheter_nav_env.py"
    ).read_text(encoding="utf-8")
    body = source[source.index("def _get_rewards"):]
    body = body[: body.index("\n    def ")]
    code = strip_prose(body)

    assert "torch.zeros" in code, "the reward must be constructed as zeros"
    assert "return torch.zeros" in code
    # No arithmetic combining terms into a reward.
    assert not re.search(r"reward\s*[+*-]=", code)
    assert not re.search(r"return\s+.*\breward\b\s*[+*-]", code)


def test_the_cost_is_written_before_the_reset() -> None:
    """The cost is produced in ``_get_rewards``, not in ``_get_observations``.

    ``DirectRLEnv.step`` runs ``_get_dones``, ``_get_rewards``, ``_reset_idx``, then
    ``_get_observations``. ``_reset_idx`` teleports terminated environments back to the
    start, so computing the cost afterwards would report post-reset state for exactly the
    environments that had just violated the constraint. The reported cost would look better
    the worse things actually got, which is the most dangerous possible failure for a safety
    signal.
    """
    source = (
        PACKAGE_ROOT / "tasks/direct/catheter_nav/catheter_nav_env.py"
    ).read_text(encoding="utf-8")
    rewards_at = source.index("def _get_rewards")
    observations_at = source.index("def _get_observations")

    rewards_body = source[rewards_at : source.index("\n    def ", rewards_at)]
    observations_body = source[observations_at : source.index("\n    def ", observations_at)]

    assert 'self.extras["cost"]' in rewards_body
    assert 'self.extras["cost"]' not in observations_body


def test_the_cost_channel_uses_no_reserved_key() -> None:
    """``extras`` avoids the keys the RL wrappers claim for themselves.

    The rsl-rl wrapper injects ``time_outs`` into ``extras`` and Isaac Lab's manager-based
    env reserves ``log`` on reset. Writing either would be overwritten without warning.
    """
    source = (
        PACKAGE_ROOT / "tasks/direct/catheter_nav/catheter_nav_env.py"
    ).read_text(encoding="utf-8")
    for reserved in ('extras["time_outs"]', 'extras["observations"]'):
        assert reserved not in source, f"{reserved} is claimed by an RL wrapper"


def test_no_checkpoint_or_log_is_tracked() -> None:
    """``git ls-files`` shows no weights, no logs and no generated stage.

    A tracked checkpoint would be the clearest possible evidence that the phase boundary had
    been crossed, and binary artefacts are painful to remove from history later.
    """
    result = subprocess.run(
        ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
    )
    offenders = [
        name
        for name in result.stdout.split()
        if name.endswith((".pt", ".pth", ".onnx", ".ckpt", ".usd", ".usda", ".usdc", ".stl"))
        or name.startswith(("logs/", "outputs/", "assets/generated/"))
    ]
    assert offenders == [], f"phase 2 artefacts are tracked: {offenders}"


def test_the_lagrange_multiplier_is_declared_but_unused() -> None:
    """``lambda`` exists in the specification and is read by nothing.

    Declaring it keeps the interface complete; reading it would mean an algorithm had been
    chosen, which Phase 1 deliberately has not done.
    """
    spec = (PACKAGE_ROOT / "safety/cost_spec.py").read_text(encoding="utf-8")
    assert "LAMBDA_INIT" in spec
    assert "LAMBDA_LEARNING_RATE" in spec

    # cost_spec.py declares them, and the package __init__ files only re-export names.
    # Neither is a use. What would be a use is any other module mentioning them in code.
    users = [
        path.relative_to(ROOT).as_posix()
        for path in source_files()
        if path.name not in ("cost_spec.py", "__init__.py")
        and re.search(
            r"\bLAMBDA_(INIT|LEARNING_RATE)\b",
            strip_prose(path.read_text(encoding="utf-8")),
        )
    ]
    assert users == [], f"the Lagrange multiplier is read by {users}"


def test_the_readme_states_the_boundary() -> None:
    """The README claims Phase 1 has no reinforcement learning, and it is checked above.

    A claim in prose that nothing verifies is a claim that will eventually be wrong. This
    ties the two together, so deleting the claim or deleting the checks both show up.
    """
    # Whitespace is collapsed first: the claim is wrapped across a line break in the README,
    # and a test that forced prose not to wrap would be a test worth working around.
    readme = re.sub(r"\s+", " ", (ROOT / "README.md").read_text(encoding="utf-8").lower())
    assert "no reinforcement learning" in readme
    assert "phase 1" in readme
