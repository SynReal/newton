# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Track Go2 footprints independently of the viewer frame rate."""

import numpy as np
import warp as wp

import newton

from .drive import sample_snow


@wp.kernel
def _landings(
    poses: wp.array[wp.transform],
    twists: wp.array[wp.spatial_vector],
    com: wp.array[wp.vec3],
    owners: wp.array[int],
    dogs: wp.array[int],
    shapes: wp.array[int],
    snow: int,
    contact_count: wp.array[int],
    shape0: wp.array[int],
    shape1: wp.array[int],
    point0: wp.array[wp.vec3],
    point1: wp.array[wp.vec3],
    profile: wp.array[float],
    touching: wp.array[int],
    counts: wp.array[int],
    prints: wp.array[wp.transform],
    sizes: wp.array[wp.vec3],
):
    # One writer per foot. A long stance leaves a single mark.
    i = wp.tid()
    shape = shapes[i]
    hit = int(-1)
    for j in range(wp.min(contact_count[0], shape0.shape[0])):
        if (shape0[j] == snow and shape1[j] == shape) or (shape1[j] == snow and shape0[j] == shape):
            hit = j
            break
    down = touching[i]
    touching[i] = int(hit >= 0)
    if hit < 0 or down != 0:
        return

    # The heightfield is static. Its side of the contact is in world space.
    p = point0[hit] if shape0[hit] == snow else point1[hit]
    body = owners[shape]
    r = p - wp.transform_point(poses[body], com[body])
    v = wp.spatial_top(twists[body]) + wp.cross(wp.spatial_bottom(twists[body]), r)

    capacity = prints.shape[0] // counts.shape[0]
    start = i * capacity
    n = counts[i]
    if n > 0:
        previous = wp.transform_get_translation(prints[start + (n - 1) % capacity])
        if wp.length(p - previous) < 0.033:
            return

    forward = wp.transform_vector(poses[dogs[i // 4]], wp.vec3(1.0, 0.0, 0.0))
    up = wp.vec3(0.0, 0.0, 1.0)
    heading = wp.quat_from_axis_angle(up, wp.atan2(forward[1], forward[0]))
    # Edge contacts can point sideways at a heightfield cell boundary.
    # Fit the whole pad to the trail grade across its length.
    dz = sample_snow(profile, p[0] - 0.04) - sample_snow(profile, p[0] + 0.04)
    slope = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), wp.atan2(dz, 0.08))
    slot = start + n % capacity
    prints[slot] = wp.transform(p, slope * heading)

    # Faster landings displace more powder at the rim.
    pressure = wp.clamp(-wp.dot(v, wp.quat_rotate(slope, up)) / 1.5, 0.0, 1.0)
    sizes[slot] = wp.vec3(0.89 + 0.20 * pressure, 0.91 + 0.15 * pressure, 0.74 + 0.53 * pressure)
    counts[i] = n + 1


def _impression():
    # A compacted pad with a scalloped ridge of loose snow. The shaded
    # floor sits just above the heightfield to avoid coplanar surfaces.
    angles = np.arange(16) * (2.0 * np.pi / 16)
    x, y = np.cos(angles), np.sin(angles)
    outline = np.column_stack((0.043 * x, 0.035 * y * (1.0 + 0.12 * x)))
    outline[0, 0] *= 0.78
    vertices = [(0.0, 0.0, 0.0014)]
    faces, texels = [], [0]
    rng = np.random.default_rng(612)
    for k, (radius, height) in enumerate(((0.48, 0.0015), (0.65, 0.0018), (0.83, 0.0061), (1.0, -0.0006))):
        ring = outline * (radius + rng.uniform(-0.045, 0.045, (len(x), 1)))
        start = len(vertices)
        for j, (px, py) in enumerate(ring):
            a, b = start + j, start + (j + 1) % len(x)
            z = height * (1.0 + 0.31 * np.sin(5 * angles[j])) if k == 2 else height
            vertices.append((px, py, z))
            texels.append(k + 1)
            if k == 0:
                faces.append((0, a, b))
            else:
                faces.extend(((a - len(x), a, b), (a - len(x), b, b - len(x))))
    colors = np.array(
        [[(105, 128, 154), (97, 119, 143), (79, 102, 127), (184, 203, 222), (156, 184, 208)]], dtype=np.uint8
    )
    uvs = np.column_stack(((np.asarray(texels) + 0.5) / colors.shape[1], np.full(len(vertices), 0.5)))
    return newton.Mesh(np.array(vertices), np.asarray(faces).ravel(), uvs=uvs, texture=colors, compute_inertia=False)


class SnowTracks:
    def __init__(self, model, snow):
        self.snow = snow
        self.com = model.body_com
        self.owners = model.shape_body
        toes = [i for i, name in enumerate(model.shape_label) if "_foot/collisions/" in name]
        self.shapes = wp.array(toes, dtype=int)
        self.touching = wp.zeros(len(self.shapes), dtype=int)
        self.counts = wp.zeros(len(toes), dtype=int)
        # The descent takes about 80 strides. Leave room for the taps at rest.
        self.poses = wp.empty(128 * len(toes), dtype=wp.transform)
        self.sizes = wp.empty(len(self.poses), dtype=wp.vec3)

    def reset(self):
        self.touching.zero_()
        self.counts.zero_()
        self.sizes.fill_(wp.vec3(1.0))
        self.poses.fill_(wp.transform(wp.vec3(0.0, 0.0, -2.0), wp.quat_identity()))

    def record(self, state, team, contacts):
        wp.launch(
            _landings,
            dim=len(self.shapes),
            inputs=[
                state.body_q,
                state.body_qd,
                self.com,
                self.owners,
                team.dogs,
                self.shapes,
                self.snow,
                contacts.rigid_contact_count,
                contacts.rigid_contact_shape0,
                contacts.rigid_contact_shape1,
                contacts.rigid_contact_point0,
                contacts.rigid_contact_point1,
                team.profile,
            ],
            outputs=[self.touching, self.counts, self.poses, self.sizes],
        )

    def draw(self, viewer, ready):
        mesh = "/christmas/geometry/hoof"
        if not ready:
            viewer.log_geo(mesh, newton.GeoType.MESH, (1.0, 1.0, 1.0), 0.0, True, geo_src=_impression(), hidden=True)
            self.colors = wp.full(len(self.poses), wp.vec3(1.0), dtype=wp.vec3)
            self.materials = wp.full(len(self.poses), wp.vec4(0.96, 0.0, 0.0, 1.0), dtype=wp.vec4)
        viewer.log_instances("/christmas/footprints", mesh, self.poses, self.sizes, self.colors, self.materials)
