# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Render the Christmas props independently of collisions and mass properties."""

from collections import defaultdict
from itertools import pairwise

import numpy as np
import warp as wp
from pxr import Usd, UsdGeom, UsdShade

import newton
import newton.usd

from .drive import BOW, FPS, HARNESS, START, sample_snow, snow_height, trail
from .rider import in_seat_frame
from .sled import SANTA_ASSETS, load_gift, load_sled, tow_points
from .village import Village, instances, sway_trees, tree_asset, tree_placements

# In the left wrist frame, the thumb closes against the fingers around local Z.
GRIP_CENTER = wp.vec3(0.1075, -0.043, 0.0)
GRIP_RADIUS = 0.024
GRIP_TIP = 0.065
EYE_RADIUS = 0.009
REIN_RADIUS = 0.006
REIN_SAG = 0.020
LINE_SEGMENTS = 12
LINE_OVERLAP = 0.001
TOW_ROPE = (0.22, 0.055, 0.015)
RED = (0.70, 0.008, 0.017)
EMERALD = (0.012, 0.37, 0.18)
PINE = (0.012, 0.12, 0.092)
GOLD = (1.0, 0.51, 0.075)
IVORY = (1.0, 0.94, 0.79)
LIGHTS = ((1.0, 0.04, 0.025), GOLD, (0.025, 0.78, 0.43), (0.18, 0.54, 1.0), (1.0, 0.18, 0.5))
BOX, BALL, ROD, CONE = newton.GeoType.BOX, newton.GeoType.SPHERE, newton.GeoType.CYLINDER, newton.GeoType.CONE


@wp.kernel
def _place(
    pose: wp.array[wp.transform],
    particles: wp.array[wp.vec3],
    sled: int,
    owner: wp.array[int],
    local: wp.array[wp.transform],
    world: wp.array[wp.transform],
):
    i = wp.tid()
    b = owner[i]
    if b >= 0:
        world[i] = wp.transform_multiply(pose[b], local[i])
    elif b < -1:
        pin = wp.transform(particles[-2 - b], wp.transform_get_rotation(pose[sled]))
        world[i] = wp.transform_multiply(pin, local[i])
    else:
        world[i] = local[i]


def _line_anchors(has_sled_asset):
    return tow_points(BOW) if has_sled_asset else BOW.copy()


@wp.func
def _rein_eye(lane: int):
    side = 0.012 if lane == 0 else -0.012
    return GRIP_CENTER + wp.vec3(GRIP_TIP + 2.0 * EYE_RADIUS, side, 0.0)


@wp.func
def _rein_bend(a: wp.vec3, b: wp.vec3, sled: wp.transform, rear: wp.transform, lane: int):
    # Keep a single smooth span. Limit its sag where it passes over the rolled dash.
    inv = wp.transform_inverse(sled)
    p = wp.transform_point(inv, a)
    q = wp.transform_point(inv, b)
    t = wp.clamp((1.03 - p[0]) / wp.max(q[0] - p[0], 0.01), 0.0, 1.0)
    clearance = wp.lerp(p[2], q[2], t) - 0.630
    sag = wp.clamp(clearance / wp.max(4.0 * t * (1.0 - t), 0.1), -0.010, REIN_SAG)

    # Bow inboard only as the rear dog's antlers approach the line on a turn.
    inv = wp.transform_inverse(rear)
    p = wp.transform_point(inv, a)
    q = wp.transform_point(inv, b)
    t = wp.clamp((0.15 - p[0]) / wp.max(q[0] - p[0], 0.01), 0.0, 1.0)
    side = -1.0 if lane == 0 else 1.0
    inset = wp.max(0.0, 0.166 - side * wp.lerp(p[1], q[1], t))
    return wp.transform_vector(rear, wp.vec3(0.0, side * inset, 0.0)) - wp.vec3(0.0, 0.0, sag)


def rein_clearance(sled, dogs, hand, cuff):
    """Conservative clearance of both sagging reins from the gripping hand and cuff."""

    def pose(q):
        return wp.transform(wp.vec3(*q[:3]), wp.quat(*q[3:]))

    start = np.asarray([_rein_eye(0), _rein_eye(1)])
    wrist, bow = pose(hand), pose(sled)
    ends, bends = [], []
    for lane in (0, 1):
        a = wp.transform_point(wrist, _rein_eye(lane))
        b = wp.transform_point(pose(dogs[lane]), HARNESS)
        ends.append(b)
        bends.append(_rein_bend(a, b, bow, pose(dogs[2 + lane]), lane))
    end = in_seat_frame(hand, np.asarray(ends) - hand[:3])
    bend = in_seat_frame(hand, np.asarray(bends))
    t = np.linspace(0.0, 1.0, LINE_SEGMENTS + 1)[:, None, None]
    cord = (1.0 - t) * start + t * end + 4.0 * t * (1.0 - t) * bend
    # The closed G1 palm and fingers fit this wrist-local box. A segment can
    # clear the hand underneath even when it no longer projects forward.
    sleeve = in_seat_frame(hand, cuff - hand[:3])
    lo = np.stack((sleeve.min(axis=0), (-0.020, -0.110, -0.046)))
    hi = np.stack((sleeve.max(axis=0), (0.166, 0.032, 0.046)))
    a, b = cord[:-1, :, None, :], cord[1:, :, None, :]
    gap = np.maximum(lo - np.maximum(a, b), np.minimum(a, b) - hi)
    return gap.max(axis=-1).min() - REIN_RADIUS - LINE_OVERLAP


@wp.kernel
def _lines(
    poses: wp.array[wp.transform],
    dogs: wp.array[int],
    sled: int,
    wrist: int,
    anchors: wp.array[wp.vec3],
    tow_points: wp.array[wp.vec3],
    rest: wp.array[float],
    segments: int,
    xf: wp.array[wp.transform],
    scales: wp.array[wp.vec3],
):
    i, j = wp.tid()
    if i < 4:
        # The four load-bearing traces still use their physical anchor distances.
        a = wp.transform_point(poses[dogs[i]], HARNESS)
        d = wp.length(a - wp.transform_point(poses[sled], anchors[i]))
        b = wp.transform_point(poses[sled], tow_points[i])
        radius = float(0.009)
        sag = wp.sqrt(wp.max(0.0, 0.375 * d * (rest[i] - d)))
        bend = wp.vec3(0.0, 0.0, -sag)
    else:
        # Each rein shares the lead dog's existing tow anchor.
        lane = i - 4
        a = wp.transform_point(poses[wrist], _rein_eye(lane))
        b = wp.transform_point(poses[dogs[lane]], HARNESS)
        radius = REIN_RADIUS
        bend = _rein_bend(a, b, poses[sled], poses[dogs[2 + lane]], lane)
    t0 = float(j) / float(segments)
    t1 = float(j + 1) / float(segments)
    p = wp.lerp(a, b, t0) + 4.0 * t0 * (1.0 - t0) * bend
    q = wp.lerp(a, b, t1) + 4.0 * t1 * (1.0 - t1) * bend
    idx = i * segments + j
    xf[idx] = wp.transform((p + q) * 0.5, wp.quat_between_vectors(wp.vec3(0.0, 0.0, 1.0), wp.normalize(q - p)))
    scales[idx] = wp.vec3(radius, radius, 0.5 * wp.length(q - p) + LINE_OVERLAP)


@wp.kernel
def _ruts(
    poses: wp.array[wp.transform],
    sled: int,
    sample: int,
    profile: wp.array[float],
    points: wp.array[wp.vec3],
):
    i = wp.tid()
    # Extend both strips from the back of the sliding runners. The unwritten
    # part stays folded at the last sample, including when the viewer replays.
    if i // 4 >= sample:
        y = -0.375 if i % 4 < 2 else 0.375
        y += -0.034 if i % 2 == 0 else 0.034
        p = wp.transform_point(poses[sled], wp.vec3(-0.79, y, 0.0))
        points[i] = wp.vec3(p[0], p[1], sample_snow(profile, p[0]) + 0.001)


@wp.kernel
def _pile_snow(edges: wp.array[wp.vec3], ridges: wp.array[wp.vec3]):
    # Push loose snow outwards from both edges of each runner. Vary the
    # ridge by position so repeated samples stay coincident at rest.
    i = wp.tid()
    p = edges[i]
    outward = wp.normalize(p - edges[i ^ 1])
    phase = 45.0 * p[0] + 9.0 * p[1]
    variation = 0.65 * wp.sin(1.18 * phase) + 0.35 * wp.sin(0.47 * phase)
    up = wp.vec3(0.0, 0.0, 1.0)
    crest = 0.013 + 0.004 * variation
    ridges[4 * i] = p
    ridges[4 * i + 1] = p + outward * 0.008 + up * crest
    ridges[4 * i + 2] = p + outward * 0.017 + up * (0.8 * crest)
    ridges[4 * i + 3] = p + outward * (0.041 + 0.006 * variation) - up * 0.002


@wp.kernel
def _snow(seeds: wp.array[wp.vec3], time: float, profile: wp.array[float], points: wp.array[wp.vec3]):
    i = wp.tid()
    p = seeds[i]
    z = p[2] - time * (0.34 + 0.14 * wp.sin(float(i)))
    points[i] = wp.vec3(
        p[0] + 0.13 * wp.sin(time + p[0]),
        p[1] + 0.19 * wp.cos(1.2 * time + p[2]),
        sample_snow(profile, p[0]) + z - 4.0 * wp.floor(z / 4.0),
    )


@wp.kernel
def _powder(
    poses: wp.array[wp.transform],
    twists: wp.array[wp.spatial_vector],
    sled: int,
    time: float,
    points: wp.array[wp.vec3],
    sizes: wp.array[float],
):
    # Short ballistic arcs in the wake of the runners. Suppress the plume at a standstill.
    i = wp.tid()
    rng = wp.rand_init(87, i)
    side = 1.0 if i % 2 == 0 else -1.0
    speed = wp.length(wp.spatial_top(twists[sled]))
    amount = wp.clamp((speed - 0.2) / 1.5, 0.0, 1.0)
    lifetime = wp.randf(rng, 0.18, 0.45)
    cycle = time / lifetime + wp.randf(rng)
    phase = cycle - wp.floor(cycle)
    age = lifetime * phase
    x = -0.78 - age * speed * wp.randf(rng, 0.72, 1.35)
    y = side * (0.375 + age * wp.randf(rng, -0.25, 0.85))
    z = 0.015 + 4.905 * age * (lifetime - age) * amount
    p = wp.transform_point(poses[sled], wp.vec3(x, y, z))
    points[i] = p if amount > 0.0 else wp.vec3(0.0, 0.0, -1.0)
    sizes[i] = wp.randf(rng, 0.006, 0.026) * amount * (1.0 - 0.75 * phase) + 0.001


@wp.kernel
def _snowball_puffs(
    poses: wp.array[wp.transform],
    twists: wp.array[wp.spatial_vector],
    first: int,
    time: float,
    speeds: wp.array[float],
    impacts: wp.array[wp.vec4],
    points: wp.array[wp.vec3],
    sizes: wp.array[float],
):
    i = wp.tid()
    speed = wp.length(wp.spatial_top(twists[first + i]))
    # A sudden loss of speed throws a dusting of snow off the surface.
    if time <= 1.0 / float(FPS):
        impacts[i] = wp.vec4(0.0, 0.0, 0.0, -1.0)
    elif speeds[i] - speed > 1.25:
        p = wp.transform_get_translation(poses[first + i])
        impacts[i] = wp.vec4(p[0], p[1], p[2], time)
    speeds[i] = speed
    hit = impacts[i]
    age = time - hit[3]
    count = points.shape[0] // speeds.shape[0]
    for k in range(count):
        j = i * count + k
        rng = wp.rand_init(482, j)
        life = wp.randf(rng, 0.15, 0.31)
        if age >= 0.0 and age < life:
            angle = wp.randf(rng, 0.0, 2.0 * wp.pi)
            r = 0.065 + age * wp.randf(rng, 0.4, 1.4)
            z = age * (wp.randf(rng, -0.65, 1.75) - 4.905 * age)
            points[j] = wp.vec3(hit[0] + r * wp.cos(angle), hit[1] + r * wp.sin(angle), hit[2] + z)
            sizes[j] = wp.randf(rng, 0.009, 0.021) * (1.0 - age / life)
        else:
            points[j] = wp.vec3(0.0, 0.0, -1.0)
            sizes[j] = 0.001


@wp.kernel
def _confetti(
    poses: wp.array[wp.transform],
    sled: int,
    time: float,
    transforms: wp.array[wp.transform],
):
    # Paper tossed from both back corners on the final four accents, with linear air drag.
    i = wp.tid()
    rng = wp.rand_init(913, i)
    side = 1.0 if i % 2 == 0 else -1.0
    t = time - 21.6 - 0.8 * float((i // 2) % 4) - wp.randf(rng, 0.0, 0.12)
    if t < 0.0 or t > 2.3:
        transforms[i] = wp.transform(wp.vec3(0.0, 0.0, -1.0), wp.quat_identity())
        return
    drag = wp.randf(rng, 2.2, 3.1)
    travel = (1.0 - wp.exp(-drag * t)) / drag
    x = -0.55 + wp.randf(rng, -3.3, 3.5) * travel
    y = side * (0.42 + wp.randf(rng, -0.75, 4.5) * travel)
    z = 0.57 + wp.randf(rng, 5.0, 9.8) * travel + (travel - t) * 9.81 / drag
    spin = wp.randf(rng, 0.0, 6.28) + wp.randf(rng, 8.0, 19.0) * t
    q = wp.quat_rpy(spin, 0.4 * spin, 1.35 * spin)
    p = wp.transform_point(poses[sled], wp.vec3(x, y + 0.05 * wp.sin(spin), z))
    transforms[i] = wp.transform(p, q)


class Decorations:
    def __init__(self, viewer, sim):
        self.viewer, self.sim = viewer, sim
        self.props = defaultdict(list)
        self.deer = self._load_deer()
        self.artwork = []
        points = _line_anchors(sim.show_sled_asset)
        if sim.show_sled_asset:
            parts = load_sled()
            self.artwork.append(("sled", sim.sled, parts["sled"]))
            for kind, pendants in (("lantern", sim.lanterns), ("ribbon", sim.ribbons)):
                for side, body in pendants.items():
                    name = f"{kind}_{side}"
                    self.artwork.append((name, body, parts[name]))
            for (side, end), body in sim.bells.items():
                name = f"bell_{side}_{end}"
                self.artwork.append((name, body, parts[name]))
        else:
            self._sleigh(sim.sled)
        self._lashings(points)
        self._rein_handle(sim.rider.bodies["left_wrist_yaw_link"])
        self.tow_points = wp.array(points, dtype=wp.vec3)
        self._gifts()
        for i, dog in enumerate(sim.dogs):
            self._reindeer(dog, i == 0)
        if not sim.costume.imported:
            self._santa(sim.costume)
        self.trees = self._trees()
        if not self.trees:
            self._forest()
        self.village = Village(self)
        if isinstance(viewer, newton.viewer.ViewerGL):
            viewer.renderer.sky_upper = (0.048, 0.097, 0.241)
            viewer.renderer.sky_lower = (0.47, 0.54, 0.78)
        self.batches = []
        for kind, items in self.props.items():
            owner, xf, scale, color = zip(*items, strict=True)
            self.batches.append(
                (
                    kind,
                    wp.array(owner, dtype=int),
                    wp.array(xf, dtype=wp.transform),
                    wp.array(scale, dtype=wp.vec3),
                    wp.array(color, dtype=wp.vec3),
                    wp.empty(len(items), dtype=wp.transform),
                )
            )
        self.props.clear()
        self.ready = False
        self.segments = LINE_SEGMENTS
        colors = [TOW_ROPE] * 4 + [(0.32, 0.018, 0.009)] * 2
        self.line_count = len(colors)
        self.line_xf = wp.empty(self.line_count * self.segments, dtype=wp.transform)
        self.line_scale = wp.empty(self.line_count * self.segments, dtype=wp.vec3)
        self.line_colors = wp.array(np.repeat(colors, self.segments, axis=0), dtype=wp.vec3)
        self._cloth_materials(sim)
        # One pair of track sections every two simulation frames.
        sections = 11 * FPS
        self.ruts = wp.empty(4 * (sections + 1), dtype=wp.vec3)
        self.record_runners(0)
        self.rut_normals = wp.full(len(self.ruts), wp.vec3(0.0, 0.0, 1.0), dtype=wp.vec3)
        quads = 2 * np.arange(2 * sections)[:, None] + np.array([0, 4, 5, 0, 5, 1])
        self.rut_faces = wp.array(quads.ravel(), dtype=int)
        self.ridges = wp.empty(4 * len(self.ruts), dtype=wp.vec3)
        # Four edges per section. Reverse the inner winding on the negative Y sides.
        start = 4 * np.arange(4 * sections)[:, None] + np.arange(3)
        faces = start[:, :, None] + np.array([0, 16, 17, 0, 17, 1])
        faces[::2] = faces[::2, :, ::-1]
        self.ridge_faces = wp.array(faces.ravel(), dtype=int)
        rng = np.random.default_rng(57)
        self.seeds = wp.array(rng.uniform((-6, -6, 0), (42, 12, 4), (2940, 3)), dtype=wp.vec3)
        self.flakes = wp.empty_like(self.seeds)
        self.snow_color = wp.full(len(self.seeds), wp.vec3(0.96, 0.99, 1.0), dtype=wp.vec3)
        self.sizes = wp.array(rng.uniform(0.003, 0.010, len(self.seeds)), dtype=float)
        self.powder = wp.empty(220, dtype=wp.vec3)
        self.powder_size = wp.empty(len(self.powder), dtype=float)
        self.powder_color = wp.full(len(self.powder), wp.vec3(0.98, 0.99, 1.0), dtype=wp.vec3)
        self.ball_speeds = wp.zeros(sim.snowballs.body_count, dtype=float)
        self.impacts = wp.full(sim.snowballs.body_count, wp.vec4(0.0, 0.0, 0.0, -1.0), dtype=wp.vec4)
        self.puffs = wp.empty(3 * sim.snowballs.body_count, dtype=wp.vec3)
        self.puff_size = wp.empty(len(self.puffs), dtype=float)
        self.paper = wp.empty(600, dtype=wp.transform)
        self.paper_scale = wp.array(
            rng.uniform((0.007, 0.002, 0.012), (0.013, 0.003, 0.026), (len(self.paper), 3)), dtype=wp.vec3
        )
        self.paper_color = wp.array(rng.choice(LIGHTS, size=len(self.paper)), dtype=wp.vec3)

    def _add(self, kind, owner, pos, radii, color, rot=None):
        xf = wp.transform(wp.vec3(*pos), wp.quat_identity() if rot is None else rot)
        scale = (radii,) * 3 if np.isscalar(radii) else radii
        self.props[kind].append((owner, xf, scale, color))

    def _rod(self, owner, a, b, r, color):
        a, b = np.array(a), np.array(b)
        length = np.linalg.norm(b - a)
        rot = wp.quat_between_vectors(wp.vec3(0.0, 0.0, 1.0), wp.vec3(*((b - a) / length)))
        self._add(ROD, owner, 0.5 * (a + b), (r, r, 0.5 * length), color, rot)

    def _rein_handle(self, wrist):
        # Keep all fittings in the existing wrist batch, with no extra bodies.
        x, y, _ = GRIP_CENTER
        leather = (0.23, 0.076, 0.032)
        self._add(ROD, wrist, (x, y, 0.0), (GRIP_RADIUS, GRIP_RADIUS, 0.048), leather)
        for side in (-1, 1):
            self._add(ROD, wrist, (x, y, side * 0.050), (0.027, 0.027, 0.006), GOLD)
            self._add(ROD, wrist, (x, y, side * 0.050), (0.0275, 0.0275, 0.002), RED)
        self._add(BALL, wrist, (x, y, 0.056), (0.020, 0.020, 0.005), RED)
        self._add(BALL, wrist, (x, y, 0.060), (0.008, 0.008, 0.003), GOLD)

        # A 24 mm tongue projects through the 31 mm gap between the two fingers.
        root = 0.016
        length = GRIP_TIP - root - 0.005  # Bury the leather end inside the brass cap.
        self._add(BOX, wrist, (x + root + length / 2, y, 0.0), (length / 2, 0.016, 0.012), leather)
        self._add(BOX, wrist, (x + GRIP_TIP - 0.005, y, 0.0), (0.005, 0.019, 0.013), GOLD)
        self._add(BOX, wrist, (x + GRIP_TIP - 0.005, y, 0.0), (0.002, 0.0195, 0.0135), RED)

        # Both eyes sit on the front face, with the reins leaving their outer edges.
        angles = np.linspace(0.0, 2.0 * np.pi, 21)
        ring = EYE_RADIUS * np.column_stack((np.cos(angles) - 1.0, np.zeros_like(angles), np.sin(angles)))
        for lane in (0, 1):
            eye = np.asarray(_rein_eye(lane))
            for a, b in pairwise(eye + ring):
                self._rod(wrist, a, b, 0.0025, GOLD)
                self._add(BALL, wrist, a, 0.0025, GOLD)
            self._add(BALL, wrist, eye, 0.007, GOLD)

    def _lashings(self, ends):
        # Wind three turns around the crossbar. Only the visible ends of the
        # traces move, leaving the controller's anchors and rest lengths intact.
        sled = self.sim.sled
        fitted = self.sim.show_sled_asset
        angles = np.linspace(0.0, 6.0 * np.pi, 61)
        x = (0.022 if fitted else 0.032) * np.cos(angles)
        z = 0.016 * np.sin(angles) - 0.20 * x if fitted else 0.032 * np.sin(angles)
        for i, end in enumerate(ends):
            side = np.sign(end[1])
            if i >= 2:
                # Clear the scrolls at either end of the fitted bar.
                end[1] -= side * 0.055
            turns = end + np.column_stack((x, side * np.linspace(-0.024, 0.024, len(x)), z))
            for a, b in pairwise(turns):
                self._rod(sled, a, b, 0.0085, TOW_ROPE)
                self._add(BALL, sled, a, 0.0085, TOW_ROPE)
            # Gather both tails under a red whipping with brass end bands.
            neck = end + np.array([x[0] + 0.016, 0.0, 0.0])
            for tip in turns[[0, -1]]:
                self._rod(sled, tip, neck, 0.0085, TOW_ROPE)
                self._add(BALL, sled, tip, 0.0085, TOW_ROPE)
            direction = np.array([1.0, side * (0.15 if i < 2 else 0.40), 0.0])
            self._rod(sled, neck, neck + 0.035 * direction, 0.012, RED)
            for offset in (0.0, 0.028):
                p = neck + offset * direction
                self._rod(sled, p, p + 0.007 * direction, 0.013, GOLD)
            end[:] = neck + 0.031 * direction

    def _sleigh(self, b):
        for sign in (-1, 1):
            y = 0.375 * sign
            for x in (-0.55, 0.48):
                self._add(BOX, b, (x, y, 0.093), (0.060, 0.027, 0.041), GOLD)
            curl = [(0.81 + 0.184 * np.sin(a), y, 0.031 + 0.142 * (1 - np.cos(a))) for a in np.linspace(0, 3.56, 18)]
            for a, c in pairwise(curl):
                self._rod(b, a, c, 0.028, GOLD)
                self._add(BALL, b, a, 0.028, GOLD)
            self._add(BALL, b, curl[-1], 0.048, GOLD)
            self._add(BOX, b, (-0.408, 0.429 * sign, 0.395), (0.451, 0.026, 0.014), GOLD)
            self._add(BOX, b, (-0.002, 0.435 * sign, 0.158), (0.87, 0.019, 0.012), GOLD)
            self._rod(b, (0.038, 0.43 * sign, 0.396), (0.87, 0.43 * sign, 0.35), 0.025, RED)
            self._rod(b, (0.78, 0.43 * sign, 0.18), (0.84, 0.43 * sign, 0.35), 0.024, GOLD)
            self._add(BALL, b, (0.86, 0.43 * sign, 0.35), 0.042, GOLD)
            self._add(BOX, b, (0.171, 0.301 * sign, 0.47), (0.181, 0.014, 0.034), GOLD)
        self._rod(b, (0.86, -0.43, 0.35), (0.86, 0.43, 0.35), 0.024, GOLD)
        self._rod(b, (-0.84, -0.44, 0.51), (-0.84, 0.44, 0.51), 0.018, GOLD)

    def _gifts(self):
        sim = self.sim
        for i, (body, dims) in enumerate(sim.presents):
            if body in sim.gift_paths:
                parts = load_gift(sim.gift_paths[body], dims)
                self.artwork.append((f"gift_{i}", body, parts))

        for (body, (l, w, h)), ribbon in zip(sim.presents[-3:], (GOLD, IVORY, RED), strict=True):
            if body in sim.gift_paths:
                continue
            self._add(BOX, body, (0, 0, 0), (l / 2 + 0.002, 0.014, h / 2 + 0.002), ribbon)
            self._add(BOX, body, (0, 0, 0), (0.014, w / 2 + 0.002, h / 2 + 0.003), ribbon)
            self._add(BALL, body, (0, 0, h / 2 + 0.015), 0.016, ribbon)
            for sign in (-1, 1):
                rot = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), -0.48 * sign)
                self._add(BALL, body, (0.036 * sign, 0, h / 2 + 0.028), (0.040, 0.022, 0.016), ribbon, rot)

    def _load_deer(self):
        path = SANTA_ASSETS / "deer/deer.usd"
        if not path.is_file():
            return []
        stage = Usd.Stage.Open(str(path))
        # The decoration was exported in the standing Go2 frame with its base 32.5 cm above ground.
        count = len(self.sim.dogs)
        mount = wp.transform(wp.vec3(0.0, 0.0, -0.325), wp.quat_identity())
        self.head_local = wp.full(count, mount, dtype=wp.transform)
        self.head_world = wp.empty(count, dtype=wp.transform)
        self.head_white = wp.full(count, wp.vec3(1.0), dtype=wp.vec3)
        parts = []
        # GL takes one roughness per instance. Use the means of the supplied maps, all nonmetallic.
        for name, roughness in (("Antlers", 0.47), ("Ear_L", 0.55), ("Ear_R", 0.55), ("Nose", 0.20)):
            prim = stage.GetPrimAtPath(f"/World/deer/visual/{name}")
            mesh = newton.usd.get_mesh(
                prim, load_uvs=True, load_normals=True, compute_inertia=False, load_visual_materials=False
            )
            material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
            surface = material.ComputeSurfaceSource()[0]
            diffuse = surface.GetInput("diffuseColor").GetConnectedSource()[0]
            mesh.texture = diffuse.GetInput("file").Get().resolvedPath
            params = wp.full(count, wp.vec4(roughness, 0.0, 0.0, 1.0), dtype=wp.vec4)
            parts.append((name, mesh, params))
        return parts

    def _simple_head(self, b, leader):
        self._add(BALL, b, (0.346, 0.0, -0.012), 0.043 if leader else 0.033, (1.0, 0.005, 0.008))
        self._add(BALL, b, (0.365, -0.014, 0.008), 0.007, IVORY)
        for side in (-1, 1):
            ear = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), -side * 1.05)
            self._add(BALL, b, (0.221, side * 0.088, 0.062), (0.029, 0.025, 0.063), (0.29, 0.081, 0.025), ear)
            self._add(BALL, b, (0.235, side * 0.094, 0.064), (0.019, 0.012, 0.046), (0.88, 0.4, 0.22), ear)
            points = [
                (0.224, 0.045, 0.052),
                (0.204, 0.081, 0.136),
                (0.165, 0.105, 0.193),
                (0.137, 0.145, 0.257),
                (0.25, 0.118, 0.187),
                (0.219, 0.112, 0.255),
                (0.09, 0.113, 0.217),
            ]
            p = [(x, y * side, z) for x, y, z in points]
            for a, c, r in ((0, 1, 0.016), (1, 2, 0.014), (2, 3, 0.012), (1, 4, 0.011), (2, 5, 0.010), (2, 6, 0.011)):
                self._rod(b, p[a], p[c], r, (0.45, 0.18, 0.037))
                self._add(BALL, b, p[c], r, (0.45, 0.18, 0.037))

    def _reindeer(self, b, leader):
        if not self.deer:
            self._simple_head(b, leader)
        for side in (-1, 1):
            self._add(BALL, b, (0.293, 0.048 * side, 0.021), 0.015, (0.012, 0.008, 0.011))
            self._add(BALL, b, (0.301, 0.055 * side, 0.028), 0.005, IVORY)

        # Follow the shoulder shell in the Go2 base frame. The two stays run
        # over the back and meet exactly where the tow force is applied.
        shoulder = 0.100
        strap = (
            (0.0, 0.083),
            (0.052, 0.089),
            (0.068, 0.072),
            (0.086, 0.054),
            (0.102, 0.032),
            (0.105, 0.017),
            (0.105, -0.043),
        )
        for side in (-1, 1):
            for (y, z), (yn, zn) in pairwise(strap):
                center = (shoulder, side * (y + yn) / 2, (z + zn) / 2)
                length = np.hypot(yn - y, zn - z)
                angle = side * np.arctan2(zn - z, yn - y)
                rot = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), float(angle))
                self._add(BOX, b, center, (0.018, length / 2 + 0.002, 0.006), RED, rot)
            stud = (shoulder, side * 0.049, 0.099)
            self._rod(b, tuple(HARNESS), stud, 0.011, RED)
            self._add(BALL, b, stud, 0.014, GOLD)
            self._add(BALL, b, (shoulder, side * 0.111, -0.012), (0.015, 0.008, 0.015), GOLD)
        self._add(BOX, b, (-0.100, 0.0, 0.065), (0.027, 0.031, 0.007), RED)
        self._add(BALL, b, tuple(HARNESS), 0.020, GOLD)

    def _santa(self, costume):
        for p in costume.brim:
            self._add(BALL, -2 - int(p), (0, 0, 0), 0.023, IVORY)
        self._add(BALL, -2 - int(costume.cap[-1, 0]), (0, 0, 0), 0.044, IVORY)
        for j in (6, 8, 10):
            self._add(BALL, -2 - int(costume.coat[j, 0]), (0, 0, 0), 0.013, GOLD)
        buckle = -2 - int(costume.coat[3, 0])
        self._add(BOX, buckle, (0.003, 0.0, 0.015), (0.012, 0.040, 0.027), GOLD)
        self._add(BOX, buckle, (0.012, 0.0, 0.015), (0.004, 0.028, 0.015), (0.061, 0.022, 0.018))

    def _trees(self):
        path = tree_asset()
        if path is None:
            return []
        stage = Usd.Stage.Open(str(path))
        placements = list(tree_placements())
        self.tree_rest, self.tree_sizes = instances(placements)
        self.tree_poses = wp.empty_like(self.tree_rest)
        parts = []
        # Instance a single wind pose in the interactive viewer.
        for prim in stage.GetPrimAtPath("/World/Christmas_tree01/visual").GetChildren():
            if not prim.IsA(UsdGeom.Mesh):
                continue
            mesh = newton.usd.get_mesh(
                prim, load_uvs=True, load_normals=True, compute_inertia=False, load_visual_materials=False
            )
            material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
            shader = material.ComputeSurfaceSource()[0]
            base = shader.GetInput("diffuseColor")
            if base.HasConnectedSource():
                mesh.texture = base.GetConnectedSource()[0].GetInput("file").Get().resolvedPath
            color = wp.vec3(1.0) if mesh.texture else wp.vec3(*base.Get())
            roughness = shader.GetInput("roughness").Get() or 0.55
            metallic = shader.GetInput("metallic").Get() or 0.0
            params = wp.vec4(roughness, metallic, 0.0, float(mesh.texture is not None))
            colors = wp.full(len(placements), color, dtype=wp.vec3)
            parts.append((prim.GetName(), mesh, colors, wp.full(len(placements), params, dtype=wp.vec4)))
        return parts

    def _forest(self):
        rng = np.random.default_rng(79)
        for x, y, heading in zip(*trail(np.arange(-16.0, 53.0, 1.7)), strict=True):
            for side in (-1.0, 1.0):
                offset = side * rng.uniform(4.2, 8.0) if side > 0 else -rng.uniform(7.5, 13.0)
                px, py = x - offset * np.sin(heading), y + offset * np.cos(heading)
                base = snow_height(px, py)
                h = rng.uniform(1.65, 3.85)
                self._add(ROD, -1, (px, py, base + h * 0.13), (0.047 * h, 0.047 * h, h * 0.14), (0.19, 0.07, 0.026))
                for i in range(3):
                    z = base + (0.38 + i * 0.18) * h
                    r = (0.23 - 0.036 * i) * h
                    self._add(CONE, -1, (px, py, z), (r, r, 0.25 * h), PINE)
                    self._add(CONE, -1, (px, py, z + 0.059 * h), (0.86 * r, 0.86 * r, 0.204 * h), (0.72, 0.84, 0.92))
                    if side > 0:
                        for a in np.arange(6) * np.pi / 3 + i * 0.57:
                            p = (px + 0.91 * r * np.cos(a), py + 0.91 * r * np.sin(a), z - 0.193 * h)
                            self._add(BALL, -1, p, 0.013 * h, GOLD if rng.random() < 0.56 else RED)
                self._add(BALL, -1, (px, py, base + 1.003 * h), 0.029 * h, GOLD)
                self._add(BALL, -1, (px + 0.2, py, base - 0.46), (1.45, 1.1, 0.68), (0.73, 0.82, 0.9))

    def _cloth_materials(self, sim):
        # Imported pieces have their own materials. Assign colors only to
        # the procedural strips, using the first ring of each triangle.
        cloth, sack = sim.costume, sim.sack
        if cloth.imported and sack.textured:
            self.panels = []
            return
        faces = sim.model.tri_indices.numpy().reshape(-1, 3)
        if cloth.imported:
            faces = faces[faces.min(axis=1) >= sack.rings[0, 0]]
        elif sack.textured:
            faces = faces[faces.min(axis=1) < sack.rings[0, 0]]
        first = faces.min(axis=1)
        labels = np.zeros(len(faces), dtype=int)
        if not cloth.imported:
            for a, b in [
                (cloth.cap[0, 0], cloth.cap[1, 0]),
                (cloth.coat[0, 0], cloth.coat[1, 0]),
                (cloth.coat[-3, 0], cloth.coat[-2, 0]),
                *((s[-3, 0], s[-1, 0]) for s in cloth.sleeves),
            ]:
                labels[(first >= a) & (first < b)] = 1
            labels[(first >= cloth.coat[3, 0]) & (first < cloth.coat[4, 0])] = 2
            # The facing tucked into the scarf matches the outside of the wrap.
            labels[(first >= cloth.coat[-2, 0]) & (first < cloth.coat[-1, 0])] = 5
            labels[(first >= cloth.collar[0, 0]) & (first < sack.rings[0, 0])] = 5
            labels[(first >= cloth.collar[1, 0]) & (first < cloth.collar[2, 0])] = 1
            scarf = cloth.scarf
            for row in (-8, -5, -4):
                labels[(first >= scarf[row, 0]) & (first < scarf[row + 1, 0])] = 1
            labels[(first >= scarf[-7, 0]) & (first < scarf[-6, 0])] = 4
        labels[first >= sack.rings[0, 0]] = 3
        labels[(first >= sack.neck[0]) & (first < sack.rings[-3, 0])] = 4
        labels[first >= sack.rings[-2, 0]] = 1
        colors = (RED, IVORY, (0.028, 0.015, 0.018), (0.51, 0.008, 0.041), GOLD, EMERALD)
        self.panels = [(wp.array(faces[labels == i].ravel(), dtype=int), colors[i]) for i in np.unique(labels)]

    def record_runners(self, frame):
        # Sample during simulation so skipped draws cannot leave gaps on hills.
        sample = max(0, frame - int(START * FPS)) // 2
        if sample * 4 < len(self.ruts):
            wp.launch(
                _ruts,
                dim=len(self.ruts),
                inputs=[self.sim.state_0.body_q, self.sim.sled, sample, self.sim.team.profile],
                outputs=[self.ruts],
            )

    def _draw_asset(self, name, mesh, source, poses, scales, colors, materials):
        if not self.ready:
            self.viewer.log_geo(mesh, newton.GeoType.MESH, (1.0, 1.0, 1.0), 0.0, True, geo_src=source, hidden=True)
        elif isinstance(self.viewer, newton.viewer.ViewerGL):
            # GL keeps the instance appearance buffers. Only the poses change,
            # so avoid reading each part's colors and materials back from CUDA.
            colors = materials = None
        self.viewer.log_instances(name, mesh, poses, scales, colors, materials)

    def draw(self, time):
        sim, viewer = self.sim, self.viewer
        state = sim.state_0
        if self.trees:
            wp.launch(sway_trees, dim=len(self.tree_poses), inputs=[self.tree_rest, time], outputs=[self.tree_poses])
        for name, source, colors, params in self.trees:
            mesh = f"/christmas/geometry/tree/{name}"
            self._draw_asset(f"/christmas/trees/{name}", mesh, source, self.tree_poses, self.tree_sizes, colors, params)
        for name, body, parts in self.artwork:
            pose = state.body_q[body : body + 1]
            for i, (source, color, material) in enumerate(parts):
                mesh = f"/christmas/geometry/{name}/{i}"
                self._draw_asset(f"/christmas/props/{name}/{i}", mesh, source, pose, None, color, material)
        if self.deer:
            wp.launch(
                _place,
                dim=len(sim.dogs),
                inputs=[state.body_q, state.particle_q, sim.sled, sim.team.dogs, self.head_local],
                outputs=[self.head_world],
            )
            for name, source, material in self.deer:
                mesh = f"/christmas/geometry/deer/{name}"
                self._draw_asset(
                    f"/christmas/props/deer/{name}", mesh, source, self.head_world, None, self.head_white, material
                )
        for kind, owner, local, scale, color, world in self.batches:
            mesh = f"/christmas/geometry/{kind.name}"
            if not self.ready:
                viewer.log_geo(mesh, kind, (1.0, 1.0, 1.0) if kind == BOX else (1.0, 1.0), 0.0, True, hidden=True)
            wp.launch(
                _place, dim=len(owner), inputs=[state.body_q, state.particle_q, sim.sled, owner, local], outputs=[world]
            )
            viewer.log_instances(f"/christmas/props/{kind.name}", mesh, world, scale, color, None)
        self.village.draw(viewer, time, self.ready)
        sim.tracks.draw(viewer, self.ready)
        viewer.log_mesh(
            "/christmas/tracks",
            self.ruts,
            self.rut_faces,
            normals=self.rut_normals,
            color=(0.23, 0.36, 0.51),
            dynamic=True,
        )
        wp.launch(_pile_snow, dim=len(self.ruts), inputs=[self.ruts], outputs=[self.ridges])
        viewer.log_mesh(
            "/christmas/runner_ridges",
            self.ridges,
            self.ridge_faces,
            color=(0.91, 0.96, 1.0),
            dynamic=True,
        )
        self.ready = True
        wp.launch(
            _lines,
            dim=(self.line_count, self.segments),
            inputs=[
                state.body_q,
                sim.team.dogs,
                sim.sled,
                sim.rider.bodies["left_wrist_yaw_link"],
                sim.team.anchors,
                self.tow_points,
                sim.team.rest,
                self.segments,
            ],
            outputs=[self.line_xf, self.line_scale],
        )
        viewer.log_instances(
            "/christmas/reins", "/christmas/geometry/CYLINDER", self.line_xf, self.line_scale, self.line_colors, None
        )
        if sim.costume.imported:
            sim.costume.draw_trim(viewer, state)
        for i, (triangles, color) in enumerate(self.panels):
            viewer.log_mesh(
                f"/christmas/cloth_{i}",
                state.particle_q,
                triangles,
                color=color,
                backface_culling=False,
                roughness=0.91,
                dynamic=True,
            )
        wp.launch(_snow, dim=len(self.seeds), inputs=[self.seeds, time, sim.team.profile], outputs=[self.flakes])
        viewer.log_points("/christmas/snow", self.flakes, self.sizes, self.snow_color)
        wp.launch(
            _powder,
            dim=len(self.powder),
            inputs=[state.body_q, state.body_qd, sim.sled, time],
            outputs=[self.powder, self.powder_size],
        )
        viewer.log_points("/christmas/spray", self.powder, self.powder_size, self.powder_color)
        wp.launch(
            _snowball_puffs,
            dim=sim.snowballs.body_count,
            inputs=[state.body_q, state.body_qd, sim.snowballs.first, time],
            outputs=[self.ball_speeds, self.impacts, self.puffs, self.puff_size],
        )
        viewer.log_points("/christmas/impact", self.puffs, self.puff_size, self.snow_color[: len(self.puffs)])
        wp.launch(_confetti, dim=len(self.paper), inputs=[state.body_q, sim.sled, time], outputs=[self.paper])
        viewer.log_instances(
            "/christmas/confetti", "/christmas/geometry/BOX", self.paper, self.paper_scale, self.paper_color, None
        )
