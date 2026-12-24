# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Seated Unitree G1. Gesture references and feedback are expressed in seat coordinates."""

import numpy as np
import warp as wp

import newton

from .drive import FPS, SUBSTEPS

# Leave room for the trouser bib, coat and belt between G1 and the backrest.
HIP = (0.185, 0.0, 0.68)
REST_START = 25
REST_PERIOD = 20
# Fitted in Style3D. Waist bias and balance gains, motion lead, arm and leg offsets.
WEIGHTS = (
    -0.055105634,
    1.2747263,
    -0.0075774286,
    0.56739706,
    0.024465993,
    0.3172198,
    0.058555752,
    -0.041901626,
    0.4539928,
    -0.022677002,
    0.011037928,
    -0.01046173,
)


def in_seat_frame(sled, vectors):
    """Rotate world vectors into the moving sleigh frame for scoring and validation."""
    q = sled[..., 3:6]
    t = 2.0 * np.cross(q, vectors)
    return vectors - sled[..., 6:7] * t + np.cross(q, t)


def _cloth_hulls(rider, visuals):
    # The rigid shapes support the rider on the seat. Fit a separate convex
    # surface to each moving piece of the shell for cloth contact only.
    # Leave room for the straight edges between particles to span curved housings.
    cfg = rider.ShapeConfig(density=0.0, has_shape_collision=False, is_visible=False, margin=0.005)
    for i in range(rider.shape_count):
        rider.shape_flags[i] &= ~int(newton.ShapeFlags.COLLIDE_PARTICLES)
        if not rider.shape_flags[i] & newton.ShapeFlags.VISIBLE:
            continue
        if not visuals:
            rider.shape_flags[i] &= ~int(newton.ShapeFlags.VISIBLE)
        source = rider.shape_source[i]
        # The default vertex budget cuts into the curved chest and pelvis.
        vertices = source.vertices * rider.shape_scale[i]
        mesh = newton.Mesh(vertices, source.indices, compute_inertia=False, maxhullvert=0)
        rider.add_shape_convex_hull(
            body=rider.shape_body[i],
            xform=rider.shape_transform[i],
            mesh=mesh.compute_convex_hull(),
            cfg=cfg,
            label=f"{rider.shape_label[i]}_cloth",
        )


def build_rider(path, visuals, *, dress=False):
    rider = newton.ModelBuilder()
    rider.default_shape_cfg.ke = 1.0e5
    rider.default_shape_cfg.kd = 500.0
    rider.default_shape_cfg.kf = 1.0e4
    rider.rigid_gap = 0.0
    rider.add_usd(
        str(path / "usd_structured/g1_29dof_with_hand_rev_1_0.usda"),
        collapse_fixed_joints=True,
        enable_self_collisions=False,
        hide_collision_shapes=True,
        skip_mesh_approximation=True,
        load_sites=False,
        load_visual_shapes=visuals or dress,
        ignore_paths=[".*/Physics/.*_joint$"],
    )
    # Keep the rigid contacts used by the seated controller.
    rider.approximate_meshes("bounding_box")
    if dress:
        _cloth_hulls(rider, visuals)
    rider.joint_q[:7] = [*HIP, 0.0, 0.0, 0.0, 1.0]
    angles = {
        "hip_pitch": -1.5,
        "knee": 1.42,
        "ankle_pitch": 0.08,
        "shoulder_pitch": -0.45,
        "shoulder_roll": 0.28,
        "elbow": 0.34,
        "hand_index_0": -0.85,
        "hand_index_1": -1.1,
        "hand_middle_0": -0.85,
        "hand_middle_1": -1.1,
        "hand_thumb_0": 0.55,
        "hand_thumb_2": 0.6,
    }
    coords = {}
    for i, label in enumerate(rider.joint_label):
        if rider.joint_type[i] != newton.JointType.REVOLUTE:
            continue
        name = label.split("/")[-1].removesuffix("_joint")
        key = name.removeprefix("left_").removeprefix("right_")
        coord = rider.joint_q_start[i]
        coords[name] = coord
        dof = rider.joint_qd_start[i]
        if key.startswith(("hip_", "ankle_", "knee", "waist_")):
            kp, kd, arm = 460.0, 14.0, 0.04
        elif key.startswith("hand_"):
            kp, kd, arm = 4.0, 0.12, 0.001
        else:
            kp, kd, arm = 105.0, 5.0, 0.01
        rider.joint_target_mode[dof] = int(newton.JointTargetMode.POSITION)
        rider.joint_target_ke[dof] = kp
        rider.joint_target_kd[dof] = kd
        rider.joint_armature[dof] = arm
        sign = -1 if name.startswith("right_") and (key == "shoulder_roll" or key.startswith("hand_")) else 1
        rider.joint_q[coord] = rider.joint_target_q[coord] = sign * angles.get(key, 0.0)
    return rider, coords


def _blend(t, start, end, duration):
    u = np.clip(np.minimum(t - start, end - t) / duration, 0.0, 1.0)
    return u * u * (3 - 2 * u)


def gestures(home, coords):
    """Play the ride once, then repeat a seamless sequence of small seated movements."""
    t = np.arange((REST_START + REST_PERIOD) * FPS + 1) / FPS
    ref = np.tile(home, (len(t), 1))
    wave = _blend(t, 0.16, 2.55, 0.54) + _blend(t, 10.25, 14.6, 0.65)
    start = _blend(t, 2.5, 3.75, 0.45)
    # Let the sleeves settle between the cheer and the first look around.
    cheer = _blend(t, 21.0, 23.7, 1.05)
    trot = _blend(t, 3.6, 20.0, 1.0)
    beat = 2 * np.pi * (t - 0.4) / 0.8
    phase = np.sin(beat)
    bounce = np.cos(beat)
    # The G1's head is fixed to the torso. Turn from the waist to check on the
    # team, then settle back, with the hands following slightly behind the chest.
    rest = t - REST_START
    cycle = (2.0 * np.pi / REST_PERIOD) * rest
    breath = np.sin(5 * cycle + 0.28 * np.sin(2 * cycle) + 0.4)
    sway = np.sin(3 * cycle - 0.3)
    near = _blend(rest, 0.4, 3.8, 1.15) + 0.58 * _blend(rest, 11.4, 14.0, 0.9)
    far = _blend(rest, 4.6, 8.3, 1.35) + 0.51 * _blend(rest, 15.1, 18.8, 1.4)
    glance = far - near
    nod = _blend(rest, 1.2, 2.5, 0.6) + 0.7 * _blend(rest, 6.0, 7.6, 0.7)
    reins = _blend(rest, 4.9, 7.3, 0.92) + 0.6 * _blend(rest, 13.6, 15.6, 0.85)
    ref[:, coords["waist_yaw"]] = -0.36 * wave + 0.08 * trot * np.sin(0.5 * beat) + 0.18 * glance + 0.016 * sway
    ref[:, coords["waist_roll"]] = 0.04 * (trot + cheer) * np.sin(0.5 * beat) - 0.024 * glance + 0.013 * sway
    ref[:, coords["waist_pitch"]] = 0.13 * start - 0.09 * cheer + 0.025 * trot * bounce - 0.023 * breath + 0.063 * nod
    for side, sign in (("left", 1), ("right", -1)):
        hello = wave if side == "right" else 0.0
        # The left hand keeps both reins ahead of the cuff while the free hand cheers.
        salute = cheer if side == "right" else 0.0
        ref[:, coords[f"{side}_shoulder_pitch"]] -= 0.48 * start + 0.50 * hello + (1.46 + 0.14 * bounce) * salute
        ref[:, coords[f"{side}_shoulder_roll"]] += sign * (
            (0.55 + 0.17 * phase) * hello + (0.38 + 0.12 * phase) * salute
        )
        ref[:, coords[f"{side}_shoulder_yaw"]] = sign * ((0.86 - 0.15 * phase) * hello + 0.35 * salute)
        ref[:, coords[f"{side}_elbow"]] += (
            -0.45 * start - 0.98 * hello + 0.2 * salute - 0.10 * bounce * trot * (1.0 - hello)
        )
        ref[:, coords[f"{side}_wrist_roll"]] = sign * (0.8 * hello + 0.5 * salute)
        ref[:, coords[f"{side}_wrist_yaw"]] = sign * 0.40 * phase * hello
        lift = reins + 0.8 * cheer if side == "left" else 0.25 * near
        ref[:, coords[f"{side}_shoulder_pitch"]] -= 0.022 * breath + 0.105 * lift
        ref[:, coords[f"{side}_shoulder_roll"]] += sign * (0.014 * breath + 0.025 * lift)
        ref[:, coords[f"{side}_elbow"]] -= 0.027 * np.sin(5 * cycle - 0.15) + 0.09 * lift
        ref[:, coords[f"{side}_wrist_roll"]] += sign * (0.034 * sway + 0.10 * lift)
        for finger in ("index_0", "index_1", "middle_0", "middle_1", "thumb_0", "thumb_2"):
            ref[:, coords[f"{side}_hand_{finger}"]] *= 1.0 - hello - salute
    return ref


@wp.kernel
def _follow(
    tick: wp.array[int],
    pose: wp.array2d[wp.transform],
    twist: wp.array2d[wp.spatial_vector],
    sled: int,
    pelvis: int,
    first: int,
    coords: wp.array[int],
    reference: wp.array2d[float],
    w: wp.array2d[float],
    targets: wp.array2d[float],
):
    k = wp.tid()
    t = tick[0] // SUBSTEPS
    if t >= REST_START * FPS:
        t = REST_START * FPS + (t - REST_START * FPS) % (REST_PERIOD * FPS)
    inv = wp.quat_inverse(wp.transform_get_rotation(pose[k, sled]))
    up = wp.quat_rotate(inv, wp.quat_rotate(wp.transform_get_rotation(pose[k, pelvis]), wp.vec3(0.0, 0.0, 1.0)))
    omega = wp.quat_rotate(inv, wp.spatial_bottom(twist[k, pelvis]) - wp.spatial_bottom(twist[k, sled]))
    delta = wp.quat_rotate(inv, wp.spatial_top(twist[k, pelvis]) - wp.spatial_top(twist[k, sled]))
    pitch = w[k, 0] - w[k, 1] * up[0] - w[k, 2] * omega[1] - w[k, 5] * delta[0]
    roll = w[k, 3] * up[1] - w[k, 4] * omega[0]
    for j in range(7, reference.shape[1]):
        v = (reference[t + 1, j] - reference[t, j]) * float(FPS)
        targets[k, first + j] = reference[t, j] + w[k, 6] * v
    targets[k, first + coords[0]] += pitch
    targets[k, first + coords[1]] += roll
    for i in range(2):
        base = 2 + 4 * i
        targets[k, first + coords[base]] += w[k, 7] + w[k, 8] * up[0]
        targets[k, first + coords[base + 1]] += w[k, 9]
        targets[k, first + coords[base + 2]] += w[k, 10]
        targets[k, first + coords[base + 3]] += w[k, 11]


class Rider:
    def __init__(self, scene, path, sled, visuals, worlds, dress):
        rider, self.coords = build_rider(path, visuals, dress=dress)
        self.sled = sled
        self.pelvis = scene.body_count
        self.first = len(scene.joint_q)
        self.bodies = {label.split("/")[-1]: self.pelvis + i for i, label in enumerate(rider.body_label)}
        scene.add_builder(rider, label_prefix="santa")
        if dress:
            model = rider.finalize()
            rest = model.state()
            newton.eval_fk(model, model.joint_q, model.joint_qd, rest)
            self.rest = dict(enumerate(rest.body_q.list(), self.pelvis))
        self.reference = wp.array(gestures(rider.joint_q, self.coords), dtype=float)
        names = ["waist_pitch", "waist_roll"]
        for side in ("left", "right"):
            names.extend(f"{side}_{key}" for key in ("shoulder_pitch", "elbow", "hip_pitch", "knee"))
        self.indices = wp.array([self.coords[name] for name in names], dtype=int)
        self.weights = wp.array(np.tile(WEIGHTS, (worlds, 1)), dtype=float)

    def control(self, state, tick, targets):
        n = self.weights.shape[0]
        wp.launch(
            _follow,
            dim=n,
            inputs=[
                tick,
                state.body_q.reshape((n, -1)),
                state.body_qd.reshape((n, -1)),
                self.sled,
                self.pelvis,
                self.first,
                self.indices,
                self.reference,
                self.weights,
            ],
            outputs=[targets],
        )
