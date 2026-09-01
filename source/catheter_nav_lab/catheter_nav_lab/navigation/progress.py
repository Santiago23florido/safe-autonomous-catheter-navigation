"""Project the catheter tip onto the vessel centreline.

Needs ``torch``. No Isaac Lab import: this is pure geometry over batched tensors, and it is
tested against analytic cases with no simulator.

Three quantities come out of the projection, and the environment needs all three:

**Progress** — arclength of the nearest centreline station, normalised. This is the task
coordinate: it says how far along the vessel the tip has travelled, independent of how the
vessel happens to be oriented in space. A Euclidean distance to the goal would not do,
because the arch doubles back and a tip in the descending aorta can be closer to the goal in
straight-line distance than one that has correctly rounded the apex.

**Lateral offset** — the tip's displacement from the centreline, expressed in the
rotation-minimising ``(normal, binormal)`` frame at that station. Two numbers rather than
three because the component along the tangent is, by construction, what the projection
removed.

**Wall clearance** — ``r_lumen(s) - |lateral| - r_catheter``. Negative means the catheter is
penetrating the wall, which is physically impossible but numerically reachable during a
solver transient, so the sign is meaningful and is not clamped away.

The projection is nearest-station rather than exact: it finds the closest of the 144
stations instead of solving for the closest point on the interpolated curve. At 2 mm station
spacing the worst-case arclength quantisation is 1 mm, which is under a tenth of the lumen
radius. The refinement is a one-line change if it is ever needed, and the test suite pins
the analytic cases that would catch a regression either way.
"""

from __future__ import annotations

import torch

__all__ = [
    "CenterlineTensors",
    "ProjectionResult",
    "lookahead_tangents",
    "project_to_centerline",
]


class CenterlineTensors:
    """A centreline moved onto a torch device, ready for batched projection.

    Built once at environment construction and reused every step. Keeping the station
    tensors resident avoids a host-to-device copy per step, which at 125 Hz across many
    environments is the difference between free and noticeable.

    Attributes:
        points: ``(S, 3)`` station positions.
        tangent: ``(S, 3)`` unit tangents.
        normal: ``(S, 3)`` unit normals.
        binormal: ``(S, 3)`` unit binormals.
        radius: ``(S,)`` lumen radius at each station.
        arclength: ``(S,)`` cumulative arclength.
        total_length: Total centreline arclength.
    """

    def __init__(self, centerline, device: torch.device | str) -> None:
        """Move a centreline onto a device.

        Args:
            centerline: A :class:`~catheter_nav_lab.geometry.centerline.Centerline`.
            device: Torch device to hold the station tensors on.
        """

        def as_tensor(array) -> torch.Tensor:
            return torch.as_tensor(array, dtype=torch.float32, device=device)

        self.points = as_tensor(centerline.points)
        self.tangent = as_tensor(centerline.tangent)
        self.normal = as_tensor(centerline.normal)
        self.binormal = as_tensor(centerline.binormal)
        self.radius = as_tensor(centerline.radius)
        self.arclength = as_tensor(centerline.arclength)
        self.total_length = float(centerline.total_length)
        self.device = self.points.device

    @property
    def station_count(self) -> int:
        """Number of stations."""
        return int(self.points.shape[0])

    @property
    def goal(self) -> torch.Tensor:
        """``(3,)`` position of the final station, which is the navigation target."""
        return self.points[-1]


class ProjectionResult(dict):
    """Projection outputs, as a dict of ``(num_envs,)`` or ``(num_envs, k)`` tensors.

    A ``dict`` subclass so the environment can splice it straight into an observation
    without unpacking a dataclass field by field.
    """

    @property
    def progress(self) -> torch.Tensor:
        """Normalised arclength in [0, 1]."""
        return self["progress"]

    @property
    def clearance(self) -> torch.Tensor:
        """Wall clearance in metres. Negative means penetrating."""
        return self["clearance"]


def project_to_centerline(
    tip_position: torch.Tensor,
    centerline: CenterlineTensors,
    catheter_radius: float,
) -> ProjectionResult:
    """Project tip positions onto the centreline.

    Args:
        tip_position: ``(num_envs, 3)`` tip positions in the phantom frame. The caller is
            responsible for subtracting the environment origin: the centreline is defined
            once, in the phantom's own frame, and is not replicated per environment.
        centerline: Device-resident centreline.
        catheter_radius: Shaft outer radius in metres.

    Returns:
        A :class:`ProjectionResult` with keys ``station`` (long), ``arclength``,
        ``progress``, ``lateral`` (``(num_envs, 2)``), ``lateral_distance``, ``clearance``,
        ``closest_point`` (``(num_envs, 3)``) and ``tangent`` (``(num_envs, 3)``).
    """
    # (num_envs, S, 3) would materialise 144 * num_envs * 3 floats. That is 1.7 MB at 1024
    # environments, small enough to prefer the clear formulation over a chunked one.
    offsets = tip_position[:, None, :] - centerline.points[None, :, :]
    distances = torch.linalg.norm(offsets, dim=2)
    station = torch.argmin(distances, dim=1)

    closest = centerline.points[station]
    tangent = centerline.tangent[station]
    normal = centerline.normal[station]
    binormal = centerline.binormal[station]
    radius = centerline.radius[station]
    arclength = centerline.arclength[station]

    delta = tip_position - closest
    lateral = torch.stack(
        [(delta * normal).sum(dim=1), (delta * binormal).sum(dim=1)], dim=1
    )
    lateral_distance = torch.linalg.norm(lateral, dim=1)

    return ProjectionResult(
        station=station,
        arclength=arclength,
        progress=arclength / centerline.total_length,
        lateral=lateral,
        lateral_distance=lateral_distance,
        clearance=radius - lateral_distance - catheter_radius,
        closest_point=closest,
        tangent=tangent,
    )


def lookahead_tangents(
    station: torch.Tensor,
    centerline: CenterlineTensors,
    distances: tuple[float, ...],
    station_spacing: float,
) -> torch.Tensor:
    """Return centreline tangents a fixed distance ahead of the tip.

    This is the reinforcement-learning analogue of the operator's fluoroscopic view: it tells
    the policy where the vessel is about to go, which is the information a human reads off
    the angiogram before advancing. Without it the policy can only react to contact after it
    happens, which is precisely the behaviour a safety constraint is meant to avoid.

    Clamped at the last station rather than wrapping, so a tip near the goal sees the goal
    tangent repeatedly instead of a spurious jump back to the vessel entrance.

    Args:
        station: ``(num_envs,)`` nearest-station indices.
        centerline: Device-resident centreline.
        distances: Look-ahead distances in metres.
        station_spacing: Arclength between stations in metres.

    Returns:
        ``(num_envs, len(distances), 3)`` unit tangents in the phantom frame.
    """
    last = centerline.station_count - 1
    ahead = []
    for distance in distances:
        offset = int(round(distance / station_spacing))
        index = torch.clamp(station + offset, max=last)
        ahead.append(centerline.tangent[index])
    return torch.stack(ahead, dim=1)
