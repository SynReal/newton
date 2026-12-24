# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Snow-covered firs, timber chalets and lights along the Christmas trail."""

from itertools import pairwise

import numpy as np
import warp as wp

import newton

from .drive import snow_height, trail
from .sled import SANTA_ASSETS

BOX, BALL, ROD = newton.GeoType.BOX, newton.GeoType.SPHERE, newton.GeoType.CYLINDER
SNOW = (0.83, 0.91, 1.0)
CEDAR = (0.30, 0.135, 0.074)
BRASS = (0.98, 0.63, 0.21)
SCARLET = (0.67, 0.033, 0.051)
PINE = (0.043, 0.19, 0.16)
BULBS = ((1.0, 0.64, 0.20), (1.0, 0.13, 0.07), (1.0, 0.86, 0.46), (0.05, 0.78, 0.57))


def tree_asset():
    # Folder downloads sometimes append a copy number to the directory.
    return next(iter(sorted(SANTA_ASSETS.glob("Christmas_tree01*/Christmas_tree01.usd"))), None)


def _bank(distance, offset):
    x, y, heading = trail(distance)
    x -= np.sin(heading) * offset
    y += np.cos(heading) * offset
    return np.array([x, y, snow_height(x, y)]), heading


def tree_placements():
    # Open up views of the village between groups of decorated trees.
    rng = np.random.default_rng(79)
    for distance in (-11, -7, -4, 1, 3.3, 7.8, 12.7, 14.9, 18.4, 21.2, 24, 26.4, 30.2, 32.8, 36.6, 41, 47):
        size = 4.1 if distance == 30.2 else rng.uniform(2.0, 3.55)
        pos, _ = _bank(distance, rng.uniform(4.35, 5.9))
        pos[2] -= 0.075 * size
        yield pos, rng.uniform(-np.pi, np.pi), size
    for distance in (-9, -2.8, 5, 9, 11.1, 17.3, 25, 27.8, 34.3, 37.6, 45):
        pos, _ = _bank(distance, -rng.uniform(8.8, 11.0))
        size = rng.uniform(2.4, 4.05)
        pos[2] -= 0.082 * size
        yield pos, rng.uniform(-np.pi, np.pi), size


def _boughs(snow):
    # Stagger the tips and sag each shelf of snow toward its outer edge.
    rings = []
    count = 52
    a = np.arange(count) * (2.0 * np.pi / count)
    radial = np.stack((np.cos(a), np.sin(a)), axis=1)
    profiles = (
        ((0.04, 0.02), (0.89, -0.012), (0.96, 0.014), (0.88, 0.047), (0.37, 0.171), (0.06, 0.31))
        if snow
        else ((0.01, -0.034), (1.0, -0.051), (1.0, -0.023), (0.54, 0.082), (0.018, 0.245))
    )
    for layer in range(7):
        t = layer / 6.0
        z = 0.15 + 0.67 * t
        radius = 0.208 - 0.126 * t
        lobe = np.cos(13.0 * a + 3.22 * layer) + 0.41 * np.sin(7.0 * a + 1.41 * layer)
        for r, h in profiles:
            radius_xy = radius * r * (1.0 + 0.17 * lobe)
            heights = z + (h - 0.019 * r * lobe) * (1.0 - 0.42 * t)
            rings.append(np.column_stack((radial * radius_xy[:, None], heights)))
    row = np.arange(count * len(rings)).reshape(-1, len(profiles), count)
    a = row[:, :-1]
    b = np.roll(a, -1, axis=2)
    indices = np.stack((a, b, a + count, a + count, b, b + count), axis=-1)
    return newton.Mesh(np.vstack(rings), indices.ravel(), compute_inertia=False)


def mountain_range():
    # Irregular ridges recede behind the trees around the entire bend.
    theta = np.arange(480) * (2.0 * np.pi / 480)
    rings = []
    for r, z, amplitude, phase in ((28, -3, 0, 0), (41, 5, 3, 0.3), (48, 1, 1, 0.2), (60, 9, 5, 1.9), (74, -3, 2, 0)):
        ridge = np.cos(13 * theta + phase) * 0.47 + np.sin(7 * theta) * 0.51
        ridge += 0.24 * np.sin(23 * theta + phase) + 0.14 * np.cos(57 * theta + phase)
        radius = r + 2.3 * np.sin(9 * theta + phase)
        rings.append(np.column_stack((15 + np.cos(theta) * radius, 2 + np.sin(theta) * radius, z + amplitude * ridge)))
    step = len(theta)
    a = np.arange(step * (len(rings) - 1)).reshape(-1, step)
    b = np.roll(a, -1, axis=1)
    faces = np.stack((a, a + step, b, a + step, b + step, b), axis=-1)
    return newton.Mesh(np.vstack(rings), faces.ravel(), compute_inertia=False)


def _rotation(axis, angle):
    return wp.quat_from_axis_angle(wp.vec3(*axis), float(angle))


@wp.kernel
def sway_trees(rest: wp.array[wp.transform], time: float, result: wp.array[wp.transform]):
    i = wp.tid()
    p = wp.transform_get_translation(rest[i])
    angle = 0.020 * wp.sin(1.53 * time + 0.59 * p[0]) + 0.014 * wp.sin(2.36 * time + p[1])
    q = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), angle)
    result[i] = wp.transform(p, q * wp.transform_get_rotation(rest[i]))


@wp.kernel
def _light_wave(time: float, tint: wp.array[wp.vec3], result: wp.array[wp.vec3]):
    i = wp.tid()
    pulse = wp.cos(4.0 * time - 0.52 * float(i))
    result[i] = tint[i] * (0.86 + 0.46 * pulse)


@wp.kernel
def _wave(
    time: float,
    shoulders: wp.array[wp.transform],
    parts: wp.array[wp.transform],
    poses: wp.array[wp.transform],
):
    i = wp.tid()
    figure = i // (parts.shape[0] // shoulders.shape[0])
    phase = float(figure) * 2.03
    # Alternate quick waves and pauses. The stick and mitten share one pivot.
    active = 0.5 + 0.5 * wp.sin(1.25 * time + phase)
    angle = 0.92 - 0.27 * active + 0.39 * active * wp.sin((4.9 + phase * 0.14) * time + phase)
    rotation = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), angle)
    arm = wp.transform_multiply(shoulders[figure], wp.transform(wp.vec3(0.0), rotation))
    poses[i] = wp.transform_multiply(arm, parts[i])


@wp.kernel
def _chimneys(
    time: float,
    vents: wp.array[wp.vec3],
    poses: wp.array[wp.transform],
    scale: wp.array[wp.vec3],
    alpha: wp.array[float],
):
    i = wp.tid()
    house = i // 10
    t = 0.23 * time + float(i) * 0.1 + float(house) * 0.29
    u = t - wp.floor(t)
    p = vents[house]
    drift = 0.12 * wp.sin(2.5 * time - u * 8.0 + p[0])
    p += wp.vec3(-1.55 * u * u + drift * u, 0.39 * u + drift * u, 1.65 * u)
    poses[i] = wp.transform(p, wp.quat_identity())
    scale[i] = wp.vec3(1.17, 1.0, 0.86) * (0.095 + 0.33 * u)
    alpha[i] = 0.31 * (1.0 - u) * wp.min(1.0, u * 9.0)


class Village:
    def __init__(self, decor):
        self.bulbs = []
        vents = []
        rng = np.random.default_rng(4125)
        for i, distance in enumerate((-11, -6, 0, 5.6, 10, 16.6, 22.4, 28.4, 34.7, 40.5, 46, 52, 57)):
            origin, yaw = _bank(distance, rng.uniform(8.6, 11.4))
            vents.append(self._chalet(decor, origin, yaw + rng.uniform(-0.4, 0.4), rng.uniform(0.77, 1.05), i))
        for i, distance in enumerate((-8, 2, 14, 24, 31, 41)):
            origin, yaw = _bank(distance, -rng.uniform(13.2, 16.0))
            vents.append(
                self._chalet(decor, origin, yaw + np.pi + rng.uniform(-0.43, 0.35), rng.uniform(0.82, 1.13), i)
            )
        self._lamps(decor)
        self._snowmen(decor)
        self.vents = wp.array(vents, dtype=wp.vec3)
        self.smoke = wp.empty(10 * len(vents), dtype=wp.transform)
        self.smoke_size = wp.empty(len(self.smoke), dtype=wp.vec3)
        self.opacity = wp.empty(len(self.smoke), dtype=float)
        self.smoke_color = wp.full(len(self.smoke), wp.vec3(0.68, 0.73, 0.86), dtype=wp.vec3)
        self.lights = wp.array(
            [wp.transform(wp.vec3(*p), wp.quat_identity()) for p, _, _ in self.bulbs], dtype=wp.transform
        )
        self.sizes = wp.array([wp.vec3(r) for _, r, _ in self.bulbs], dtype=wp.vec3)
        self.tints = wp.array([color for _, _, color in self.bulbs], dtype=wp.vec3)
        self.colors = wp.empty_like(self.tints)
        self.ridges = mountain_range()
        self.grove = []
        for side in (-1, 1):
            for depth in (14, 20, 27):
                for distance in np.arange(-27, 62, 2.2):
                    offset = side * (depth + rng.uniform(-1.3, 1.5) + (4 if side < 0 else 0))
                    pos, _ = _bank(distance + rng.uniform(-0.62, 0.62), offset)
                    pos[2] -= 0.27
                    self.grove.append((pos, rng.uniform(-np.pi, np.pi), rng.uniform(2.9, 7.6)))
        for distance in (-17, -21, 53, 57):
            for y in np.arange(-13, 13, 2.45):
                pos, _ = _bank(distance + rng.uniform(-1.6, 1.6), y)
                pos[2] -= 0.28
                self.grove.append((pos, rng.uniform(-np.pi, np.pi), rng.uniform(3, 7)))
        self.grove_poses, self.grove_scale = instances(self.grove)
        self.branches = [(_boughs(False), PINE), (_boughs(True), (0.65, 0.77, 0.89))]

    def _snowmen(self, decor):
        coal = (0.062, 0.064, 0.107)
        shoulders, parts, sizes, colors = [], [], [], []
        figures = (
            (-8.3, 0.94, 0.58, PINE),
            (5.04, 0.87, -0.07, SCARLET),
            (16.92, 1.03, 0.31, BRASS),
            (28.86, 0.98, 0.24, SCARLET),
        )
        for i, (distance, size, turn, tint) in enumerate(figures):
            pos, yaw = _bank(distance, 3.97)
            rot = _rotation((0, 0, 1), yaw + turn)

            def point(x, y, z, pos=pos, rot=rot, size=size):
                return pos + np.asarray(wp.quat_rotate(rot, wp.vec3(x, y, z))) * size

            def ball(x, y, z, scale, color, point=point, size=size, rot=rot):
                decor._add(BALL, -1, point(x, y, z), np.broadcast_to(scale, 3) * size, color, rot)

            for z, r in ((0.29, 0.41), (0.731, 0.305), (1.129, 0.242)):
                ball(0, 0, z, r, SNOW)
            for z in (0.626, 0.75, 0.854):
                ball(0, -np.sqrt(0.305**2 - (z - 0.731) ** 2), z, 0.03, coal)
            for sign in (-1, 1):
                ball(0.085 * sign, -0.225, 1.168, 0.023, coal)
                ball(0.136 * sign, -0.197, 1.106, (0.039, 0.012, 0.022), (0.96, 0.45, 0.35))
            for x in np.linspace(-0.092, 0.092, 5):
                z = 1.027 + 3.5 * x * x
                ball(x, -np.sqrt(0.242**2 - x * x - (z - 1.129) ** 2), z, 0.013, coal)
            ball(0, -0.292, 1.117, (0.037, 0.103, 0.037), (1.0, 0.39, 0.024))
            ball(0, 0, 0.941, (0.277, 0.282, 0.076), tint)
            ball(-0.15, -0.238, 0.805, (0.061, 0.05, 0.189), tint)
            if i % 2:
                for z, r, h, c in (
                    (1.301, 0.28, 0.022, coal),
                    (1.406, 0.179, 0.117, coal),
                    (1.355, 0.183, 0.027, tint),
                ):
                    decor._add(ROD, -1, point(0, 0, z), np.array((r, r, h)) * size, c)
                ball(0, 0, 1.527, (0.175, 0.175, 0.031), SNOW)
            else:
                ball(0, 0, 1.294, (0.22, 0.22, 0.177), tint)
                ball(0, 0, 1.286, (0.251, 0.251, 0.063), SNOW)
                ball(0, 0, 1.496, 0.071, SNOW)
            decor._rod(-1, point(-0.189, 0, 0.78), point(-0.556, 0, 0.71), 0.022 * size, CEDAR)
            ball(-0.581, 0, 0.7, (0.108, 0.061, 0.089), tint)
            ball(-0.502, 0, 0.716, (0.036, 0.071, 0.089), SNOW)
            shoulders.append(wp.transform(wp.vec3(*point(0.23, 0, 0.802)), rot))
            for x, z, axes, color in (
                (0, 0.164, (0.024, 0.024, 0.222), CEDAR),
                (0, 0.367, (0.085, 0.067, 0.042), SNOW),
                (0, 0.453, (0.081, 0.057, 0.104), tint),
                (-0.075, 0.44, (0.037, 0.038, 0.061), tint),
            ):
                parts.append(wp.transform(wp.vec3(x, 0.0, z) * size, wp.quat_identity()))
                sizes.append(np.array(axes) * size)
                colors.append(color)
        self.shoulders = wp.array(shoulders, dtype=wp.transform)
        self.parts = wp.array(parts, dtype=wp.transform)
        self.arms = wp.empty_like(self.parts)
        self.arm_sizes = wp.array(sizes, dtype=wp.vec3)
        self.arm_colors = wp.array(colors, dtype=wp.vec3)

    def _chalet(self, decor, origin, yaw, size, i):
        fascia = (0.95, 0.80, 0.58)
        wall = ((0.56, 0.12, 0.09), (0.23, 0.37, 0.43), (0.34, 0.19, 0.12), (0.12, 0.29, 0.23))[i % 4]
        loft = (0.52, 0.0, 0.24, 0.0, 0.71)[i % 5]
        shutters = (PINE, SCARLET, fascia)[i % 3]
        rot = _rotation((0, 0, 1), yaw)
        basis = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])

        def point(x, y, z):
            return origin + basis @ np.array((x, y, z)) * size

        def box(x, y, z, hx, hy, hz, tint, angle=0.0):
            q = rot * _rotation((0, 1, 0), angle)
            decor._add(BOX, -1, point(x, y, z), (hx * size, hy * size, hz * size), tint, q)

        box(0, 0, 0.68 + loft / 2, 1.51, 1.16, 1.29 + loft / 2, wall)
        box(0, 0, 0.0, 1.57, 1.2, 0.18, CEDAR)
        box(0, 0, 1.892 + loft, 1.07, 1.15, 1.07, wall, np.pi / 4)
        box(0, -1.17, 1.88, 1.55, 0.062, 0.067, CEDAR)
        if loft:
            box(0, -1.17, 1.88 + loft, 1.55, 0.062, 0.056, CEDAR)
            for x in np.linspace(-1.35, 1.35, 9):
                box(x, -1.17, 1.88 + loft / 2, 0.036, 0.049, loft / 2, CEDAR)
        box(0, -1.18, 0.63, 0.309, 0.054, 0.68, CEDAR)
        box(0, -1.25, 1.06, 0.19, 0.018, 0.14, (1.0, 0.654, 0.26))
        box(0, -1.43, 0.065, 0.46, 0.29, 0.108, SNOW)
        decor._add(BALL, -1, point(0.205, -1.26, 0.685), 0.04 * size, BRASS)
        if i % 3 != 2:
            # Painted porch, snowy canopy and side posts.
            span = 1.56 if i % 3 == 0 else 0.49
            box(0, -1.44, 1.627, span, 0.39, 0.084, shutters)
            box(0, -1.44, 1.742, span + 0.032, 0.42, 0.055, SNOW)
            for sign in (-1, 1):
                box(sign * (span - 0.076), -1.687, 0.711, 0.051, 0.052, 0.864, fascia)
            for j, x in enumerate(np.linspace(-span + 0.07, span - 0.07, round(10 * span))):
                self.bulbs.append((point(x, -1.83, 1.565), 0.046 * size, BULBS[(i + j) % 4]))
        for sign in (-1, 1):
            angle = sign * np.pi / 4
            box(sign * 0.894, 0, 2.53 + loft, 1.305, 1.47, 0.101, CEDAR, angle)
            box(sign * 0.967, 0, 2.66 + loft, 1.35, 1.49, 0.112, SNOW, angle)
            box(sign * 0.887, -1.478, 2.535 + loft, 1.31, 0.052, 0.087, fascia, angle)
            box(sign * 1.46, -1.18, 0.93 + loft / 2, 0.073, 0.052, 0.99 + loft / 2, CEDAR)
            for dx in (-0.402, 0.402):
                box(sign * (0.935 + dx), -1.201, 1.008, 0.069, 0.052, 0.396, shutters)
            for x in np.linspace(0.092, 1.76, 12):
                self.bulbs.append(
                    (point(sign * x, -1.55, 3.25 + loft - x), 0.047 * size, BULBS[(i + round(6 * x)) % 4])
                )
            for y in (-0.59, 0.59):
                box(sign * 1.522, y, 1.029, 0.03, 0.29, 0.367, (1.0, 0.715, 0.325))
                box(sign * 1.564, y, 1.029, 0.02, 0.026, 0.38, CEDAR)
                box(sign * 1.564, y, 1.029, 0.02, 0.302, 0.027, CEDAR)
                box(sign * 1.58, y, 0.636, 0.098, 0.371, 0.048, SNOW)
        for x, z, w, h in (
            (-0.935, 1.008, 0.311, 0.406),
            (0.935, 1.008, 0.311, 0.406),
            (0, 2.409 + loft, 0.269, 0.312),
        ):
            box(x, -1.17, z, w + 0.068, 0.049, h + 0.058, CEDAR)
            box(x, -1.23, z, w, 0.025, h, (1.0, 0.716, 0.324))
            box(x, -1.264, z, 0.026, 0.016, h, CEDAR)
            box(x, -1.264, z, w, 0.016, 0.023, CEDAR)
            box(x, -1.261, z - h - 0.038, w + 0.105, 0.112, 0.053, SNOW)
        x = 1.04 if i % 2 else -1.04
        box(x, 0.31, 2.872 + loft, 0.19, 0.193, 0.76, (0.395, 0.158, 0.12))
        box(x, 0.31, 3.608 + loft, 0.239, 0.245, 0.071, SNOW)
        return point(x, 0.31, 3.681 + loft)

    def _lamps(self, decor):
        last = None
        for distance in np.arange(-6.0, 46.0, 3.06):
            pos, _ = _bank(distance, 2.82)
            for j in range(9):
                decor._add(
                    ROD,
                    -1,
                    pos + np.array([0, 0, 0.045 + j * 0.09]),
                    (0.044, 0.044, 0.046),
                    SCARLET if j % 2 == 0 else SNOW,
                )
            decor._add(BALL, -1, pos - (0, 0, 0.064), (0.29, 0.24, 0.169), SNOW)
            for z in (0.728, 0.83):
                decor._add(ROD, -1, pos + np.array([0, 0, z]), (0.071, 0.071, 0.025), BRASS)
            top = pos + np.array([0, 0, 0.786])
            self.bulbs.append((top + np.array([0, 0, 0.154]), 0.107, (1.0, 0.72, 0.3)))
            if last is not None:
                strand = []
                for j, u in enumerate(np.linspace(0, 1, 17)):
                    p = last * (1.0 - u) + top * u - (0, 0, 1.18 * u * (1.0 - u))
                    strand.append(p)
                    if 0 < j < 16:
                        self.bulbs.append((p - (0, 0, 0.049), 0.033, BULBS[j % 4]))
                for a, b in pairwise(strand):
                    decor._rod(-1, a, b, 0.011, PINE)
            last = top

    def draw(self, viewer, time, ready):
        if not ready:
            for name, source, tint in (("spruce", *self.branches[0]), ("snow", *self.branches[1])):
                mesh = f"/christmas/geometry/{name}"
                viewer.log_geo(mesh, newton.GeoType.MESH, (1.0, 1.0, 1.0), 0.0, True, geo_src=source, hidden=True)
                colors = wp.full(len(self.grove), wp.vec3(*tint), dtype=wp.vec3)
                viewer.log_instances(f"/christmas/hills/{name}", mesh, self.grove_poses, self.grove_scale, colors, None)
            viewer.log_mesh(
                "/christmas/hills/ridge",
                wp.array(self.ridges.vertices, dtype=wp.vec3),
                wp.array(self.ridges.indices, dtype=int),
                color=(0.56, 0.67, 0.82),
            )
        wp.launch(_light_wave, dim=len(self.lights), inputs=[time, self.tints], outputs=[self.colors])
        wp.launch(_wave, dim=len(self.parts), inputs=[time, self.shoulders, self.parts], outputs=[self.arms])
        viewer.log_instances(
            "/christmas/greeters", "/christmas/geometry/SPHERE", self.arms, self.arm_sizes, self.arm_colors, None
        )
        viewer.log_instances(
            "/christmas/lights", "/christmas/geometry/SPHERE", self.lights, self.sizes, self.colors, None
        )
        wp.launch(
            _chimneys,
            dim=len(self.smoke),
            inputs=[time, self.vents],
            outputs=[self.smoke, self.smoke_size, self.opacity],
        )
        viewer.log_instances(
            "/christmas/chimneys",
            "/christmas/geometry/SPHERE",
            self.smoke,
            self.smoke_size,
            self.smoke_color,
            None,
            opacities=self.opacity,
        )


def instances(placements):
    poses = [wp.transform(wp.vec3(*p), _rotation((0, 0, 1), yaw)) for p, yaw, _ in placements]
    scales = [wp.vec3(size) for _, _, size in placements]
    return wp.array(poses, dtype=wp.transform), wp.array(scales, dtype=wp.vec3)
