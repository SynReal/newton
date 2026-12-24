# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Sewn cloth for the hat, coat, scarf and drawstring gift sack."""

import numpy as np
import warp as wp

from newton.solvers import style3d

from .drive import FPS, SUBSTEPS
from .rider import HIP
from .sled import SANTA_ASSETS

CAP_BRIM_Z = 0.418  # Just below the widest section of the sensor housing.
CAP_BRIM_RADIUS = 0.074
SACK_X = -0.412
SACK_TEXTURE = SANTA_ASSETS / "bag_textures" / "SnowflakeVelvet.png"


@wp.kernel
def _attach_sack_base(
    poses: wp.array[wp.transform],
    bodies: wp.array[int],
    particles: wp.array[int],
    local: wp.array[wp.vec3],
    com: wp.array[wp.vec3],
    twist: wp.array[wp.spatial_vector],
    x: wp.array[wp.vec3],
    v: wp.array[wp.vec3],
    f: wp.array[wp.vec3],
    forces: wp.array[wp.spatial_vector],
):
    i = wp.tid()
    b = bodies[i]
    p = particles[i]
    target = wp.transform_point(poses[b], local[i])
    # Evaluate the body velocity and the reaction at the same point as the
    # particle force so that damping does not create a net angular impulse.
    r = x[p] - wp.transform_point(poses[b], com[b])
    speed = wp.spatial_top(twist[b]) + wp.cross(wp.spatial_bottom(twist[b]), r)
    force = 34.0 * (target - x[p]) + 0.26 * (speed - v[p])
    f[p] += force
    wp.atomic_add(forces, b, wp.spatial_vector(-force, wp.cross(r, -force)))


@wp.kernel
def _scarf_wind(
    tick: wp.array[int],
    pose: wp.array[wp.transform],
    twist: wp.array[wp.spatial_vector],
    sled: int,
    faces: wp.array2d[int],
    x: wp.array[wp.vec3],
    v: wp.array[wp.vec3],
    f: wp.array[wp.vec3],
):
    i = wp.tid()
    a, b, c = faces[i, 0], faces[i, 1], faces[i, 2]
    # Gusts travel from the shoulders towards the tip in the sleigh's wake.
    center = (x[a] + x[b] + x[c]) / 3.0
    along = wp.transform_point(wp.transform_inverse(pose[sled]), center)[0]
    t = float(tick[0]) / float(FPS * SUBSTEPS) + along / 3.0
    speed = wp.length(wp.spatial_top(twist[sled]))
    gust = wp.sin(11.0 * t) + 0.42 * wp.sin(18.3 * t)
    # The particle velocity below already contains the sleigh's motion.
    # Only add a light headwind and the gusts in the wake.
    wind = wp.vec3(-0.18, -0.22 - 0.14 * speed + 0.26 * wp.sin(7.2 * t), 0.10 * gust + speed * (0.50 + 0.46 * gust))
    air = wp.transform_vector(pose[sled], wind) - (v[a] + v[b] + v[c]) / 3.0

    # Two-sided pressure and drag on each deformed triangle, shared equally
    # between its vertices. The area vector has twice the triangle's area.
    area = wp.cross(x[b] - x[a], x[c] - x[a])
    n = wp.normalize(area)
    vn = wp.dot(air, n)
    # Pressure already accounts for the normal flow. Only the smaller
    # tangential drag should pull along the yarn and through the fold.
    tangent = air - vn * n
    force = (0.5 * 1.225 / 6.0) * wp.length(area) * (wp.abs(vn) * vn * n + 0.14 * wp.length(tangent) * tangent)
    wp.atomic_add(f, a, force)
    wp.atomic_add(f, b, force)
    wp.atomic_add(f, c, force)


def _panels(vertices, triangles):
    # Flatten each triangle isometrically. Taking global XY as UV collapses the vertical seams.
    a, b, c = vertices[triangles].transpose(1, 0, 2)
    length = np.linalg.norm(b - a, axis=1)
    u = ((b - a) * (c - a)).sum(axis=1) / length
    v = np.linalg.norm(np.cross(b - a, c - a), axis=1) / length
    flat = np.zeros((len(triangles), 3, 2))
    flat[:, 1, 0] = length
    flat[:, 2, 0] = u
    flat[:, 2, 1] = v
    return flat.reshape(-1, 2)


def _tube_faces(rings):
    a = rings[:-1]
    b = np.roll(a, -1, axis=1)
    c = rings[1:]
    d = np.roll(c, -1, axis=1)
    return np.stack((a, b, c, b, d, c), axis=2).reshape(-1, 3)


def _tube(scene, rows, *, stretch, bend, close_base=False):
    vertices = np.asarray(rows).reshape(-1, 3)
    count = len(rows[0])
    rings = np.arange(len(vertices)).reshape(-1, count)
    triangles = _tube_faces(rings).tolist()
    if close_base:
        center = len(vertices)
        vertices = np.vstack((vertices, vertices[:count].mean(axis=0)))
        triangles.extend((center, (j + 1) % count, j) for j in range(count))
    first = scene.particle_count
    _fabric(scene, vertices, triangles, stretch=stretch, bend=bend)
    return first + rings


def _fabric(scene, vertices, triangles, *, stretch, bend, density=0.33):
    style3d.add_cloth_mesh(
        scene,
        pos=(0.0, 0.0, 0.0),
        rot=wp.quat_identity(),
        vel=(0.0, 0.0, 0.0),
        vertices=vertices,
        indices=triangles,
        panel_verts=_panels(vertices, triangles),
        panel_indices=np.arange(3 * len(triangles)),
        density=density,
        particle_radius=0.007,
        tri_aniso_ke=wp.vec3(stretch, stretch, 0.45 * stretch),
        edge_aniso_ke=wp.vec3(bend, bend, bend),
    )


def _scarf(scene):
    # A rolled neck wrap that dips under G1's chin and rises at the back.
    angle = np.arange(32) * 2 * np.pi / 32
    c, s = np.cos(angle), np.sin(angle)
    rows = []
    for u, radius in enumerate((0.121, 0.126, 0.124, 0.119, 0.123, 0.109, 0.083)):
        x = 0.012 + radius * np.sign(c) * np.abs(c) ** 0.76
        y = (radius + 0.018) * np.sign(s) * np.abs(s) ** 0.76
        z = 0.334 + 0.010 * u - (0.010 + 0.0019 * u) * c + 0.005 * np.sin(2 * angle + 0.44 * u)
        rows.append(np.array(HIP) + np.stack((x, y, z), axis=1))
    wrap = np.asarray(rows).reshape(-1, 3)
    collar = np.arange(len(wrap)).reshape(len(rows), -1)

    # Lay the loose end over the right shoulder, opposite the pompom.
    start = np.array(HIP) + np.array([-0.081, -0.102, 0.380])
    back = np.array([-1.0, -1.0, 0.0]) / np.sqrt(2.0)
    up = np.array([0.0, 0.0, 1.0])
    width = np.linspace(-0.5, 0.5, 8)
    rows = []
    radius = 0.166
    for distance in np.linspace(0.0, 0.486, 28):
        a = min(distance / radius, 1.22)
        axis = np.cos(a) * back - np.sin(a) * up
        center = start + radius * (np.sin(a) * back + (np.cos(a) - 1.0) * up) + (distance - radius * a) * axis
        span = np.sin(a) * back + np.cos(a) * up
        rows.append(center + (0.066 + 0.029 * min(1.0, distance / 0.09)) * np.outer(width, span))

    vertices = np.asarray(rows).reshape(-1, 3)
    grid = len(wrap) + np.arange(len(vertices)).reshape(len(rows), len(width))
    # Sew the tail to the upper edge of the wrap along a short strip of knit.
    grid = np.vstack((collar[-1, 17:25], grid))
    triangles = []
    for i in range(len(grid) - 1):
        # Four separately moving tabs at the fringed end.
        step = 2 if i >= len(grid) - 3 else 1
        for j in range(0, len(width) - 1, step):
            a, b = grid[i, j : j + 2]
            c, d = grid[i + 1, j : j + 2]
            triangles.extend(((a, b, c), (b, d, c)))
    first = scene.particle_count
    joined = np.vstack((_tube_faces(collar), triangles))
    _fabric(scene, np.vstack((wrap, vertices)), joined, stretch=270.0, bend=0.000055, density=0.135)
    return first + collar, first + grid, wp.array(np.asarray(triangles) + first, dtype=int)


def _cap(scene, torso_pose):
    angles = np.arange(16) * 2 * np.pi / 16
    rows = []
    # Bend the last half back over the shoulder, leaving a clear line of sight.
    start = np.asarray(wp.transform_point(torso_pose, wp.vec3(0.004, 0.0, CAP_BRIM_Z)))
    right = np.array([0.43589, -0.9, 0.0])
    across = np.array([0.9, 0.43589, 0.0])
    up = np.array([0.0, 0.0, 1.0])
    for t in np.linspace(0.0, 1.0, 16):
        a = 2.07 * t
        center = start + 0.166 * ((np.cos(a) - 1) * right + np.sin(a) * up)
        radius = CAP_BRIM_RADIUS * (1 - t * t) + 0.006
        radial = np.cos(a) * right + np.sin(a) * up
        rows.append(center + radius * (np.outer(np.cos(angles), radial) + np.outer(np.sin(angles), across)))
    rings = _tube(scene, rows, stretch=220.0, bend=0.000135)
    for p in rings[-1]:
        scene.particle_mass[p] += 0.014 / len(rings[-1])
        scene.particle_radius[p] = 0.036
    return rings


def _coat():
    rows = []
    a = np.arange(24) * 2 * np.pi / 24
    # Rounded cross sections leave room for the torso box and the hip joint motors.
    c, s = np.cos(a), np.sin(a)
    for z, rx, ry in [
        (-0.061, 0.125, 0.187),
        (-0.03, 0.121, 0.18),
        (0.0, 0.114, 0.162),
        (0.03, 0.11, 0.148),
        (0.06, 0.105, 0.141),
        (0.10, 0.104, 0.14),
        (0.14, 0.102, 0.14),
        (0.18, 0.104, 0.145),
        (0.22, 0.107, 0.15),
        (0.26, 0.108, 0.165),
        (0.3, 0.108, 0.175),
        (0.328, 0.096, 0.166),
        (0.348, 0.088, 0.125),
        (0.356, 0.082, 0.095),
    ]:
        x = 0.012 + np.sign(c) * np.abs(c) ** 0.66 * rx
        y = np.sign(s) * np.abs(s) ** 0.66 * ry
        rows.append(np.array(HIP) + np.stack((x, y, z + np.zeros_like(x)), axis=1))
    return np.asarray(rows)


def _sleeve(shoulder, elbow, wrist):
    a = np.arange(12) * 2 * np.pi / 12
    start = shoulder + 0.20 * (elbow - shoulder)
    # Leave enough fabric to cover the wrist with both arms overhead.
    end = wrist + 0.10 * (wrist - elbow)
    rows = []
    for t in np.linspace(0.0, 2.0, 17):
        center = elbow + (t - 1.0) * (elbow - start if t <= 1 else end - elbow)
        mix = np.clip((t - 0.62) / 0.78, 0.0, 1.0)
        axis = (1.0 - mix) * (elbow - start) + mix * (end - elbow)
        axis /= np.linalg.norm(axis)
        m = np.cross(axis, [0.0, 1.0, 0.0])
        m /= np.linalg.norm(m)
        n = np.cross(axis, m)
        radius = np.interp(t, [0.0, 0.3, 1.0, 1.55, 2.0], [0.054, 0.075, 0.066, 0.06, 0.055])
        rows.append(center + radius * (np.outer(np.cos(a), m) + np.outer(np.sin(a), n)))
    return np.asarray(rows)


def _jacket(scene, rider):
    # Cut armholes and join the sleeve panels into the jacket mesh.
    points = _coat().reshape(-1, 3)
    coat = np.arange(len(points)).reshape(-1, 24)
    trunk = _tube_faces(coat).reshape(len(coat) - 1, 24, 2, 3)
    keep = np.ones(trunk.shape[:2], dtype=bool)
    sleeves, faces = [], []
    for side, column in (("left", 5), ("right", 17)):
        keep[7:11, column : column + 2] = False
        hole = coat[7:12, column : column + 3]
        rim = np.concatenate((hole[0, :-1], hole[:-1, -1], hole[-1, :0:-1], hole[:0:-1, 0]))
        links = [rider.bodies[f"{side}_{name}_link"] for name in ("shoulder_roll", "elbow", "wrist_yaw")]
        sleeve = _sleeve(*(np.asarray(rider.rest[body])[:3] for body in links)).reshape(-1, 3)
        grid = len(points) + np.arange(len(sleeve)).reshape(-1, len(rim))
        points = np.vstack((points, sleeve))
        # Align the circumferential ordering without twisting the fabric.
        seams = [np.roll(rim, i) for i in range(len(rim))]
        seam = min(seams, key=lambda ids: np.linalg.norm(points[ids] - points[grid[0]]))
        faces.append(_tube_faces(np.vstack((seam, grid))))
        sleeves.append(grid)
    triangles = np.vstack((trunk[keep].reshape(-1, 3), *faces))
    used, ids = np.unique(triangles, return_inverse=True)
    first = scene.particle_count
    _fabric(scene, points[used], ids.reshape(-1, 3), stretch=320.0, bend=0.00014)
    particle = np.full(len(points), -1, dtype=int)
    particle[used] = first + np.arange(len(used))
    return particle[coat], [particle[s] for s in sleeves]


class Costume:
    imported = False

    def __init__(self, scene, rider):
        poses = rider.rest
        torso = rider.bodies["torso_link"]
        self.cap = _cap(scene, poses[torso])
        self.coat, self.sleeves = _jacket(scene, rider)
        self.collar, self.scarf, self.scarf_faces = _scarf(scene)
        self.brim, self.tip = self.cap[0], self.cap[-1]
        self.brim_height = CAP_BRIM_Z
        self.cuffs = [s[-1] for s in self.sleeves]
        self.knot, self.tail = self.scarf[0], self.scarf[-1]
        self.collar_ids = self.collar.ravel()

    def apply_wind(self, state, tick, sled):
        wp.launch(
            _scarf_wind,
            dim=len(self.scarf_faces),
            inputs=[tick, state.body_q, state.body_qd, sled, self.scarf_faces, state.particle_q, state.particle_qd],
            outputs=[state.particle_f],
        )


class Sack:
    """A cloth sack attached to the sleigh only at its base."""

    def __init__(self, scene, sled, *, visuals=False):
        angles = np.arange(48) * (2 * np.pi / 48)
        # Each ring specifies radius, height and the depth of the gathers.
        rings = [
            (0.062, 0.199, 0.0),
            (0.127, 0.199, 0.0),
            (0.191, 0.199, 0.0),
            (0.256, 0.199, 0.0),
            (0.318, 0.199, 0.0),
            (0.348, 0.225, 0.003),
            (0.364, 0.275, 0.006),
            (0.378, 0.325, 0.008),
            (0.389, 0.375, 0.009),
            (0.391, 0.425, 0.011),
            (0.385, 0.475, 0.012),
            (0.368, 0.522, 0.015),
            (0.342, 0.565, 0.019),
            (0.309, 0.608, 0.019),
            (0.287, 0.643, 0.010),
            (0.272, 0.675, 0.006),
            (0.273, 0.699, 0.006),
            (0.287, 0.726, 0.022),
            (0.298, 0.752, 0.032),
        ]
        rows = []
        for radius, z, depth in rings:
            fold = np.cos(9 * angles + 3 * z) + 0.38 * np.sin(5 * angles - 4 * z)
            r = radius + depth * fold
            h = z + depth * 0.55 * np.sin(5 * angles)
            rows.append(np.column_stack((SACK_X + r * np.cos(angles), r * np.sin(angles), h)))
        first_face = scene.tri_count
        self.rings = _tube(scene, rows, stretch=620.0, bend=0.0014, close_base=True)
        self.textured = visuals and SACK_TEXTURE.is_file()
        if self.textured:
            # Mirror the print around the two halves of the sack. Use the
            # rest heights so the gold band follows the gathers as they fold.
            height = np.asarray(rings)[:, 1]
            u = np.abs(angles / np.pi - 1.0)
            v = (height - height[0]) / (height[-1] - height[0])
            # Fold the print back at the gold band's center so the flared
            # rim picks up the same red snowflake velvet as the sack body.
            v[-3:] = (0.89, 0.82, 0.70)
            uv = np.stack(np.meshgrid(u, v), axis=-1).reshape(-1, 2)
            uv = np.vstack((uv, (0.5, 0.0)))  # Center of the closed base.
            first = self.rings[0, 0]
            scene.add_deformable_visual_mesh(
                np.asarray(scene.particle_q[first:]),
                np.asarray(scene.tri_indices[first_face:]).ravel() - first,
                kind="particle",
                parent=np.arange(first, scene.particle_count),
                uvs=0.005 + 0.99 * uv,
                texture=SACK_TEXTURE,
                label="GiftSack",
            )
        # The widely spaced vertices around the belly need more clearance
        # than those at the gathered neck to keep folds off the box corners.
        for row, radius in ((self.rings[6:13], 0.031), (self.rings[13:16], 0.027), (self.rings[16:], 0.020)):
            for p in row.ravel():
                scene.particle_radius[p] = radius
        self.neck = self.rings[-4]
        base = self.rings[4, ::6]
        inv = wp.transform_inverse(scene.body_q[sled])
        offsets = [wp.transform_point(inv, wp.vec3(*scene.particle_q[p])) for p in base]
        for p in base:
            scene.particle_mass[p] = max(scene.particle_mass[p], 0.0015)
        self.particles = wp.array(base, dtype=int)
        self.bodies = wp.full(len(base), sled, dtype=int)
        self.offsets = wp.array(offsets, dtype=wp.vec3)

    def attach(self, state, com):
        wp.launch(
            _attach_sack_base,
            dim=len(self.particles),
            inputs=[
                state.body_q,
                self.bodies,
                self.particles,
                self.offsets,
                com,
                state.body_qd,
                state.particle_q,
                state.particle_qd,
            ],
            outputs=[state.particle_f, state.body_f],
        )
