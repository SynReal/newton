# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Mouse-aimed throws from a fixed pool of free rigid bodies."""

import numpy as np
import warp as wp
from scipy.spatial import ConvexHull, HalfspaceIntersection

import newton

from .drive import FPS, SUBSTEPS, snow_height

PARTS = 8


def _sphere_points(count):
    """Evenly spaced directions on a Fibonacci sphere."""
    i = np.arange(count)
    z = (2 * i + 1) / count - 1
    angle = i * np.pi * (3.0 - np.sqrt(5.0))
    r = np.sqrt(1.0 - z**2)
    return np.column_stack((r * np.cos(angle), r * np.sin(angle), z))


def _fracture(shell, slot):
    """Clip a solid snowball into complementary, irregular Voronoi cells."""
    rng = np.random.default_rng(1225 + slot)
    sites = _sphere_points(PARTS) + rng.normal(0.0, 0.5, (PARTS, 3))
    sites *= rng.uniform(0.29, 0.88, (PARTS, 1)) / np.linalg.norm(sites, axis=1, keepdims=True)
    for i, site in enumerate(sites):
        # Keep the side of each perpendicular bisector nearest this site.
        others = np.delete(sites, i, axis=0)
        planes = np.column_stack((2.0 * (others - site), site @ site - np.sum(others**2, axis=1)))
        cell = HalfspaceIntersection(np.vstack((shell.equations, planes)), site)
        hull = ConvexHull(cell.intersections)
        triangles = hull.points[hull.simplices]
        normals = hull.equations[:, :3]
        a, b, c = triangles.transpose(1, 0, 2)
        flip = np.sum(np.cross(b - a, c - a) * normals, axis=1) < 0.0
        triangles[flip] = triangles[flip, ::-1]

        # Cut planes intersect the 0.88-radius seed region. Only the outer
        # facets are close to unit distance and need smooth radial normals.
        shading = np.repeat(normals[:, None, :], 3, axis=1)
        outside = hull.equations[:, 3] < -0.95
        surface = triangles[outside]
        shading[outside] = surface / np.linalg.norm(surface, axis=2, keepdims=True)
        yield newton.Mesh(triangles.reshape(-1, 3), np.arange(triangles.size // 3), normals=shading)


@wp.kernel
def _launch(
    first: int,
    slot: int,
    center: wp.vec3,
    velocity: wp.vec3,
    offsets: wp.array[wp.vec3],
    released: wp.array[int],
    poses: wp.array[wp.transform],
    twists: wp.array[wp.spatial_vector],
):
    i = wp.tid()
    part = slot * PARTS + i
    body = first + part
    poses[body] = wp.transform(center + offsets[part], wp.quat_identity())
    twists[body] = wp.spatial_vector(velocity, wp.vec3(0.0))
    if i == 0:
        released[slot] = 1


@wp.kernel
def _prepare_snow(
    first: int,
    released: wp.array[int],
    gravity: wp.array[wp.vec3],
    bodies: wp.array[int],
    flags: wp.array[int],
    mass: wp.array[float],
    radius: float,
    gaps: wp.array[float],
    velocities: wp.array[wp.spatial_vector],
    forces: wp.array[wp.spatial_vector],
):
    shape = wp.tid()
    body = bodies[shape]
    if body < first or body >= first + PARTS * released.shape[0]:
        return
    # Each piece has one convex collider and one visual mesh.
    if (flags[shape] & newton.ShapeFlags.COLLIDE_SHAPES) == 0:
        return
    if released[(body - first) // PARTS] == 0:
        # Keep the reserve at rest. Even tiny residual spin can turn two
        # matching fracture faces into each other during a long ride.
        velocities[body] = wp.spatial_vector(wp.vec3(0.0), wp.vec3(0.0))
        forces[body] += wp.spatial_vector(-mass[body] * gravity[0], wp.vec3(0.0))
        gaps[shape] = 0.0
        return

    dt = 1.0 / float(FPS * SUBSTEPS)
    v = wp.spatial_top(velocities[body])
    omega = wp.spatial_bottom(velocities[body])
    spin = wp.length(omega)
    # Only tumbling fragments expose their broken faces to drag. Apply
    # quadratic damping without letting a hard hit reverse the spin.
    if spin > 0.01:
        tumble = wp.min(1.0, spin * 0.04)
        v = v / (1.0 + dt * 1.8 * tumble * wp.length(v))
        omega = omega / (1.0 + dt * spin)
        velocities[body] = wp.spatial_vector(v, omega)

    # Search a substep ahead only for moving snow. Changing the detector
    # for the whole scene would also change the dogs' stance contacts.
    gaps[shape] = wp.min(radius, dt * (wp.length(v) + radius * wp.length(omega)))


class Snowballs:
    MAX_COUNT = 6
    RADIUS = 0.074
    SPEED = 9.5

    def __init__(self, scene, sled, count=MAX_COUNT):
        self.count = count
        self.sled = sled
        self.first = scene.body_count
        self.next_ball = 0
        self.aim = (0.5, 0.5)
        self.body_count = count * PARTS
        self.released = wp.zeros(count, dtype=int)
        shell = ConvexHull(_sphere_points(420))
        # Slightly inset each contact hull about its own centroid to avoid
        # generating impulses between matching faces during free flight.
        radius = self.RADIUS * 0.975
        mass = 68.0 * (4.0 * np.pi / 3.0) * self.RADIUS**3
        density = mass / (shell.volume * radius**3)
        # Loose snow compresses on impact, especially when several fragments
        # hit a light bell in the same substep.
        cfg = scene.ShapeConfig(density=density, mu=0.58, ke=1400.0, kd=6.0, kf=1.0e3, gap=0.0, is_visible=False)
        visual = scene.ShapeConfig(density=0.0, has_shape_collision=False, has_particle_collision=False)
        # Overlap the visual shells slightly to cover subpixel gaps at shared edges.
        outer = self.RADIUS + 0.0003
        offsets = []
        for slot in range(count):
            center = wp.vec3(-6.0, 0.23 * (slot - 0.5 * (count - 1)), self.RADIUS + 0.003)
            for i, mesh in enumerate(_fracture(shell, slot)):
                offset = mesh.com * self.RADIUS
                offsets.append(offset)
                pose = wp.transform(center + offset, wp.quat_identity())
                body = scene.add_body(xform=pose, label=f"snowball_{slot}_part_{i}")
                scene.add_shape_convex_hull(
                    body,
                    xform=wp.transform(-mesh.com * radius, wp.quat_identity()),
                    mesh=mesh,
                    scale=wp.vec3(radius),
                    cfg=cfg,
                )
                scene.add_shape_mesh(
                    body,
                    xform=wp.transform(-mesh.com * outer, wp.quat_identity()),
                    mesh=mesh,
                    scale=wp.vec3(outer),
                    cfg=visual,
                    color=(0.91, 0.97, 1.0),
                )
        self.offsets = wp.array(offsets, dtype=wp.vec3)

    def reset(self):
        self.next_ball = 0
        self.released.zero_()

    def prepare(self, model, state):
        wp.launch(
            _prepare_snow,
            dim=model.shape_count,
            inputs=[
                self.first,
                self.released,
                model.gravity,
                model.shape_body,
                model.shape_flags,
                model.body_mass,
                self.RADIUS,
            ],
            outputs=[model.shape_gap, state.body_qd, state.body_f],
        )

    def aim_at_cursor(self, viewer, ui):
        io = ui.get_io()
        workspace = getattr(getattr(viewer, "gui", None), "workspace", None)
        x, y, width, height = workspace.rect if workspace else (0, 0, io.display_size.x, io.display_size.y)
        u = (io.mouse_pos.x - x) / max(1, width)
        v = 1.0 - (io.mouse_pos.y - y) / max(1, height)
        self.aim = (u, v) if 0 <= u <= 1 and 0 <= v <= 1 else (0.5, 0.5)

    def throw(self, state, camera):
        u, v = self.aim
        eye, direction = camera.get_world_ray(float(u * camera.width), float(v * camera.height))
        eye = np.asarray(eye)
        direction = np.asarray(direction)
        # Estimate depth along the cursor ray from the closest part of the team.
        # Inherit the sleigh's forward motion so a throw from a tracking shot
        # can reach a moving target. Each piece tumbles independently on impact.
        delta = state.body_q[: self.first].numpy()[:, :3] - eye
        depth = delta @ direction
        miss = np.linalg.norm(delta - depth[:, None] * direction, axis=1)
        hits = depth[(depth > 0.55) & (miss < 0.25)]
        distance = np.clip(hits.min(), 0.9, 8.0) if len(hits) else 4.0
        start = eye + 0.48 * direction - 0.155 * np.asarray(camera.get_up())
        start[2] = max(start[2], snow_height(start[0], start[1]) + self.RADIUS + 0.01)
        duration = (distance - 0.48) / self.SPEED
        velocity = (eye + distance * direction - start) / duration
        velocity[2] += 0.5 * 9.81 * duration
        velocity += state.body_qd[self.sled : self.sled + 1].numpy()[0, :3]

        wp.launch(
            _launch,
            dim=PARTS,
            inputs=[self.first, self.next_ball, wp.vec3(*start), wp.vec3(*velocity), self.offsets],
            outputs=[self.released, state.body_q, state.body_qd],
        )
        self.next_ball = (self.next_ball + 1) % self.count
