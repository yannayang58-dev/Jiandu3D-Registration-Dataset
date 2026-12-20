"""Generate a small procedural 3DJiandu cutting illustration as XYZ PLY."""

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np


LENGTH = 230.0
WIDTH = 12.0
THICKNESS = 3.2
RADIUS = 30.0
MODES = ("transverse", "oblique", "longitudinal", "mixed")


def sample_axis(start, stop, spacing):
    intervals = max(2, math.ceil((stop - start) / spacing))
    return np.linspace(start, stop, intervals + 1)


def grid(first, second):
    a, b = np.meshgrid(first, second, indexing="ij")
    return a.ravel(), b.ravel()


def center_height(x):
    """Circular cross section with its center height at zero on the midline."""
    return np.sqrt(RADIUS**2 - x**2) - RADIUS


def surface_height(x, r):
    return center_height(x) + THICKNESS * (r - 0.5)


def intact_surface(spacing):
    xs = sample_axis(-WIDTH / 2, WIDTH / 2, spacing)
    ys = sample_axis(0.0, LENGTH, spacing)
    rs = sample_axis(0.0, THICKNESS, spacing) / THICKNESS

    x, y = grid(xs, ys)
    top = np.column_stack((x, y, surface_height(x, 1)))
    bottom = np.column_stack((x, y, surface_height(x, 0)))

    y, r = grid(ys, rs[1:-1])
    left_x = np.full_like(y, xs[0])
    right_x = np.full_like(y, xs[-1])
    left = np.column_stack((left_x, y, surface_height(left_x, r)))
    right = np.column_stack((right_x, y, surface_height(right_x, r)))

    x, r = grid(xs[1:-1], rs[1:-1])
    z = surface_height(x, r)
    front = np.column_stack((x, np.zeros_like(x), z))
    back = np.column_stack((x, np.full_like(x, LENGTH), z))
    return np.vstack((top, bottom, left, right, front, back))


@dataclass(frozen=True)
class TipChip:
    side: int
    length_fraction: float
    height: float

    def half_gap(self, x):
        inward = 0.5 - self.side * x / WIDTH
        position = np.clip((inward - 0.04) / self.length_fraction, 0.0, 1.0)
        opening = np.sin(np.pi * position) ** 0.82
        opening[(position == 0) | (position == 1)] = 0.0
        return 0.5 * self.height * opening


@dataclass(frozen=True)
class CutProfile:
    mode: str
    slope: float
    offset: float
    phase: float
    chip: TipChip | None

    @property
    def longitudinal(self):
        return self.mode == "longitudinal"

    def boundary(self, tangent, z):
        if self.longitudinal:
            r = tangent / LENGTH
            return (
                self.offset + self.slope * (tangent - LENGTH / 2)
                + 0.4 * np.sin(2 * np.pi * r + self.phase)
                + 0.06 * np.sin(2 * np.pi * (3 * r + z / THICKNESS))
            )

        r = tangent / WIDTH + 0.5
        thickness_coordinate = np.clip(
            2 * (z - center_height(tangent)) / THICKNESS, -1, 1
        )
        base = (
            self.offset + self.slope * tangent
            + 0.28 * np.sin(2 * np.pi * r + self.phase)
            + 0.08 * np.sin(2 * np.pi * (3 * r + thickness_coordinate))
        )
        if self.mode == "mixed":
            envelope = 0.35 + 0.65 * np.sin(np.pi * r)
            base += envelope * (0.65 * np.sin(2 * np.pi * r + self.phase)
                                + 1.7 * thickness_coordinate)
        return base

    def half_gap(self, tangent):
        if self.chip is not None:
            return self.chip.half_gap(tangent)
        return np.zeros_like(tangent)


def make_profile(mode, chip_enabled, rng):
    if mode == "longitudinal":
        angle = rng.uniform(-1.5, 1.5)
        offset = rng.uniform(-0.35, 0.35)
    else:
        angle = rng.uniform(-2.0, 2.0)
        if mode == "oblique":
            angle = rng.choice((-1, 1)) * rng.uniform(18.0, 32.0)
        offset = LENGTH * rng.uniform(0.42, 0.58)
    chip = None
    if chip_enabled:
        chip = TipChip(int(rng.choice((-1, 1))), rng.uniform(0.15, 0.38),
                       rng.uniform(0.65, 1.6))
    return CutProfile(mode, math.tan(math.radians(angle)), offset,
                      rng.uniform(0, 2 * np.pi), chip)


def jittered_axis(start, stop, spacing, rng):
    values = sample_axis(start, stop, spacing)
    step = values[1] - values[0]
    values[1:-1] += rng.uniform(-0.2 * step, 0.2 * step, len(values) - 2)
    return values


def sample_fracture(profile, side, spacing, rng):
    """Independently sample a side of the geometric cut boundary."""
    if profile.longitudinal:
        ys = jittered_axis(0, LENGTH, spacing, rng)
        zs = jittered_axis(surface_height(WIDTH / 2, 0), THICKNESS / 2, spacing, rng)
        y, z = grid(ys, zs)
        x = profile.boundary(y, z)
        inside = (z >= surface_height(x, 0)) & (z <= surface_height(x, 1))
        return np.column_stack((x[inside], y[inside], z[inside]))

    xs = jittered_axis(-WIDTH / 2, WIDTH / 2, spacing, rng)
    rs = jittered_axis(0, THICKNESS, spacing, rng) / THICKNESS
    x, r = grid(xs, rs)
    z = surface_height(x, r)
    y = profile.boundary(x, z) + side * profile.half_gap(x)
    return np.column_stack((x, y, z))


def cut_fragments(intact, profile, spacing, rng):
    x, y, z = intact.T
    tangent, normal = (y, x) if profile.longitudinal else (x, y)
    residual = normal - profile.boundary(tangent, z)
    half_gap = profile.half_gap(tangent)
    outside_a = intact[residual >= half_gap]
    outside_b = intact[residual < -half_gap]
    face_a = sample_fracture(profile, 1, spacing, rng)
    face_b = sample_fracture(profile, -1, spacing, rng)
    return (outside_a, face_a), (outside_b, face_b)


def write_ply(path, exterior, fracture):
    with path.open("w", encoding="ascii", newline="\n") as stream:
        stream.write(
            "ply\nformat ascii 1.0\ncomment XYZ units: millimetres\n"
            f"element vertex {len(exterior) + len(fracture)}\n"
            "property float x\nproperty float y\nproperty float z\n"
            "property uchar fracture\nend_header\n"
        )
        np.savetxt(stream, exterior, fmt="%.6f %.6f %.6f 0")
        np.savetxt(stream, fracture, fmt="%.6f %.6f %.6f 1")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, default="transverse")
    parser.add_argument("--output", type=Path, required=True, help="Directory for the ASCII PLY files")
    parser.add_argument("--spacing", type=float, default=0.6, help="Nominal point spacing in mm")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--chip", action="store_true", help="Leave a local gap in a transverse or oblique cut")
    args = parser.parse_args()
    if not math.isfinite(args.spacing) or args.spacing <= 0:
        parser.error("--spacing must be finite and positive")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    if args.chip and args.mode not in ("transverse", "oblique"):
        parser.error("--chip is available for transverse and oblique cuts")

    rng = np.random.default_rng(args.seed)
    profile = make_profile(args.mode, args.chip, rng)
    intact = intact_surface(args.spacing)
    fragments = cut_fragments(intact, profile, args.spacing, rng)
    empty = np.empty((0, 3))
    args.output.mkdir(parents=True, exist_ok=True)
    write_ply(args.output / "intact.ply", intact, empty)
    for name, (exterior, fracture) in zip(("A", "B"), fragments):
        write_ply(args.output / f"fragment_{name}.ply", exterior, fracture)
        write_ply(args.output / f"fracture_{name}.ply", empty, fracture)
        print(f"Fragment {name}: {len(exterior) + len(fracture)} points, {len(fracture)} fracture points")


if __name__ == "__main__":
    main()
