"""
Unreal -> glTF coordinate conversion, shared by every extractor that writes glTF.

Unreal: left-handed, Z-up, X forward, Y right, centimetres.
glTF:   right-handed, Y-up, +Z forward, metres.

Going from a left-handed to a right-handed frame needs a reflection, not just a
rotation, otherwise left and right swap (bones named "L" end up on the right).
Swapping Y and Z does it in one step: (x, y, z) -> (x, z, y).

Because it is a reflection (det = -1):
  * quaternions map as (x, y, z, w) -> (-x, -z, -y, w)
  * triangle winding flips, which turns Unreal's winding into glTF's CCW, so
    index order is kept (extractors still check it against the normals).
"""

UE_UNIT_TO_METRES = 0.01


def pos(x, y, z, s=UE_UNIT_TO_METRES):
    """Position or translation (scaled to metres)."""
    return (x * s, z * s, y * s)


def vec(x, y, z):
    """Direction (normal, tangent): reflected, not scaled."""
    return (x, z, y)


def quat(x, y, z, w):
    """Rotation quaternion, xyzw."""
    return (-x, -z, -y, w)


def scale(x, y, z):
    """Per-axis scale."""
    return (x, z, y)
