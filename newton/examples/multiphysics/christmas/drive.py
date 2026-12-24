# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""A load-aware controller shared by the four Go2s, and the tow lines they pull."""

from itertools import pairwise

import numpy as np
import warp as wp

FPS = 50
SUBSTEPS = 4
STAGGER = 0.239  # Fraction of a stride between successive dogs.
START = 0.4
STOP = 21.2

# The snow trail has level staging and stopping areas.
SNOW_EXTENT = 64.0
SNOW_STEP = 0.5
SNOW_X = np.arange(-SNOW_EXTENT, SNOW_EXTENT + SNOW_STEP, SNOW_STEP)


def _downhill(x):
    # Ease into and out of a 7% descent with level tangents at both ends.
    run = np.clip(x - 4.0, 0.0, 19.0)
    enter = np.clip(run, 0.0, 3.0)
    leave = np.clip(run - 16.0, 0.0, 3.0)
    drop = enter**2 / 6.0 + np.maximum(run - 3.0, 0.0) - leave**2 / 6.0
    return 0.07 * (16.0 - drop)


SNOW_Z = _downhill(SNOW_X)


@wp.func
def sample_snow(profile: wp.array[float], x: float):
    u = wp.clamp((x + SNOW_EXTENT) / SNOW_STEP, 0.0, float(profile.shape[0] - 1))
    i = wp.min(int(u), profile.shape[0] - 2)
    return wp.lerp(profile[i], profile[i + 1], u - float(i))


# Lead dogs pull toward the inside of the bow. The wheel dogs use the outside eyes.
FORMATION = np.array([(3.45, 0.37), (3.45, -0.37), (2.05, 0.55), (2.05, -0.55)])
# Rear eye of the dorsal harness, just above the back edge of the Go2 shell.
HARNESS = wp.vec3(-0.128, 0.0, 0.082)
BOW = np.array([(0.86, y, 0.35) for y in (0.036, -0.036, 0.43, -0.43)])
# Speed and steering gains, fore-aft bias, velocity and load corrections,
# stance height, toe clearance, attitude and angular velocity feedback (0-14).
# Gallop cadence, stance fraction, hind phase, lead and reach (15-19),
# leg extension harmonics, landing damping, height feedback and lift timing (20-25).
WEIGHTS = (
    1.1468713,
    5.0081882,
    0.062116195,
    2.4764545,
    0.17209518,
    4.124787,
    0.36090946,
    -0.017552769,
    0.038248286,
    0.00073864,
    0.043623235,
    0.30058277,
    0.101983935,
    0.07447138,
    0.0061532594,
    3.8585312,
    0.5454944,
    0.6308803,
    0.042209297,
    0.019758036,
    -0.026405154,
    0.0016185405,
    0.011780237,
    0.029573403,
    0.45140067,
    -0.236183,
)


def course(time):
    """Integrate a piecewise linear speed schedule over the hill and the runout."""
    # Accelerate downhill, shorten the stride as the grade eases, then stop on the flat.
    schedule = ((START, 0.0), (3.2, 1.60), (6.0, 1.80), (11.0, 1.80), (15.0, 1.60), (16.6, 1.60), (STOP, 0.0))
    t = np.asarray(time)
    distance = speed = acceleration = 0.0
    for (start, v0), (end, v1) in pairwise(schedule):
        dt = np.clip(t - start, 0.0, end - start)
        a = (v1 - v0) / (end - start)
        distance = distance + dt * (v0 + 0.5 * a * dt)
        speed = speed + a * dt
        acceleration = acceleration + a * ((t >= start) & (t < end))
    return distance, speed, acceleration


def trail(s):
    """Two opposite circular bends joined by a short straight."""
    radius = 18.0
    first = np.clip(s - 6.0, 0.0, 7.5) / radius
    middle = np.clip(s - 13.5, 0.0, 3.0)
    heading = first - np.clip(s - 16.5, 0.0, 7.5) / radius
    x = np.minimum(s, 6.0) + radius * (2 * np.sin(first) - np.sin(heading))
    y = radius * (1 - 2 * np.cos(first) + np.cos(heading))
    return x + middle * np.cos(first) + np.maximum(s - 24.0, 0.0), y + middle * np.sin(first), heading


_CENTER_X, _CENTER_Y, _ = trail(SNOW_X)


def snow_height(x, y=None):
    """Height along the sled track, with rolling banks outside the cleared lane."""
    z = np.interp(x, SNOW_X, SNOW_Z)
    if y is None:
        return z
    offset = y - np.interp(x, _CENTER_X, _CENTER_Y)
    u = np.clip((np.abs(offset) - 3.0) / 6.0, 0.0, 1.0)
    bank = 1.15 + 0.65 * np.cos(0.42 * x + 0.33 * y) + 0.37 * np.sin(0.8 * y - 0.21 * x)
    return z + u**2 * (3.0 - 2.0 * u) * bank


def gallop_beats(grounded):
    """Classify forefoot catch, hindfoot push and suspension from actual paw contact."""
    fore, hind = grounded[..., :2], grounded[..., 2:]
    catch = fore.all(axis=-1) & ~hind.any(axis=-1)
    push = hind.all(axis=-1) & ~fore.any(axis=-1)
    return np.stack((catch, push, ~grounded.any(axis=-1)), axis=-1)


def targets():
    s, _, _ = course(np.arange(25 * FPS + 1) / FPS)
    x, y = FORMATION.T
    px, py, heading = trail(s[:, None] + x)
    positions = np.stack((px - y * np.sin(heading), py + y * np.cos(heading), heading), axis=-1)
    rates = np.gradient(positions, 1.0 / FPS, axis=0)
    return np.concatenate((positions, rates), axis=2).astype(np.float32)


@wp.func
def _velocity(twist: wp.spatial_vector, offset: wp.vec3):
    return wp.spatial_top(twist) + wp.cross(wp.spatial_bottom(twist), offset)


@wp.kernel
def _tow(
    pose: wp.array2d[wp.transform],
    twist: wp.array2d[wp.spatial_vector],
    com: wp.array2d[wp.vec3],
    dogs: wp.array[int],
    sled: int,
    anchors: wp.array[wp.vec3],
    rest: wp.array[float],
    profile: wp.array[float],
    loads: wp.array2d[float],
    forces: wp.array2d[wp.spatial_vector],
):
    w, i = wp.tid()
    dog = dogs[i]
    a = wp.transform_point(pose[w, dog], HARNESS)
    b = wp.transform_point(pose[w, sled], anchors[i])
    ra = a - wp.transform_point(pose[w, dog], com[w, dog])
    rb = b - wp.transform_point(pose[w, sled], com[w, sled])
    axis = wp.normalize(a - b)
    extension = wp.length(a - b) - rest[i]
    speed = wp.dot(_velocity(twist[w, dog], ra) - _velocity(twist[w, sled], rb), axis)
    # A slack line can neither push the sled nor damp its motion.
    tension = wp.max(0.0, 230.0 * extension + 20.0 * speed) if extension > 0.0 else 0.0
    loads[w, i] = tension
    f = tension * axis
    wp.atomic_add(forces, w, dog, wp.spatial_vector(-f, wp.cross(ra, -f)))
    wp.atomic_add(forces, w, sled, wp.spatial_vector(f, wp.cross(rb, f)))

    # Edge grip resists side slip. The snow displaced by each end of the runners
    # also adds quadratic drag, keeping the sled from overrunning the dogs downhill.
    if i < 2:
        at = wp.transform_point(pose[w, sled], wp.vec3(0.6 if i == 0 else -0.6, 0.0, 0.0))
        # The ends can clear the snow slightly as the runner crosses the crest.
        if at[2] < sample_snow(profile, at[0]) + 0.018:
            r = at - wp.transform_point(pose[w, sled], com[w, sled])
            lateral = wp.transform_vector(pose[w, sled], wp.vec3(0.0, 1.0, 0.0))
            forward = wp.transform_vector(pose[w, sled], wp.vec3(1.0, 0.0, 0.0))
            velocity = _velocity(twist[w, sled], r)
            slip = wp.dot(lateral, velocity)
            along = wp.dot(forward, velocity)
            drag = -wp.clamp(74.0 * slip, -35.0, 35.0) * lateral
            drag -= 7.50 * wp.abs(along) * along * forward
            wp.atomic_add(forces, w, sled, wp.spatial_vector(drag, wp.cross(r, drag)))


@wp.func
def _leg_angles(x: float, y: float, h: float, side: float):
    # Go2 hip offset and equal thigh/shank lengths in metres. The collision
    # sphere is 2 mm behind the end of the calf, hence the small ankle offset.
    lateral = 0.0955 * side
    down = wp.sqrt(wp.max(h * h + y * y - lateral * lateral, 0.01))
    hip = wp.atan2(y, h) - wp.atan2(lateral, down)
    cosine = (x * x + down * down) / (2.0 * 0.213 * 0.213) - 1.0
    knee = -wp.acos(wp.clamp(cosine, -0.91, 0.645))
    thigh = -wp.atan2(x, down) - 0.5 * knee
    return wp.vec3(hip, thigh, knee - 0.0094)


@wp.func
def _pulse(t: float, center: float, width: float):
    u = (t - center) / width
    f = wp.max(0.0, 1.0 - u * u)
    return f * f


@wp.func
def _rest_step(t: float, dog: int, side: float, front: float):
    # Two double taps, two single taps, on different feet and clocks.
    first = 1.25
    if dog == 1:
        first = 5.15
    elif dog == 2:
        first = 4.05
    elif dog == 3:
        first = 1.93
    index = float(dog)
    period = 6.2 + 0.58 * index
    event = t - first
    event -= period * wp.floor(event / period + 0.5)
    paw = 1.0 if dog == 0 or dog == 3 else -1.0
    tap = _pulse(event, 0.0, 0.175)
    if dog == 0 or dog == 2:
        tap += 0.74 * _pulse(event, 0.38, 0.15)

    # Shift weight onto the other three feet before picking a paw up.
    brace = _pulse(event, 0.1, 0.82)
    phase = 1.7 * index + (2.6 + 0.28 * index) * t
    look = 0.045 * wp.sin(0.54 * phase) + 0.035 * paw * _pulse(event, 1.45, 0.92)
    nod = 0.017 * _pulse(event, -1.5, 0.62) + 0.009 * brace
    x = 0.022 + 0.029 * brace + 0.16 * side * look
    y = 0.048 * paw * brace - 0.1934 * front * look
    h = 0.0035 * wp.sin(phase) - front * nod + 0.003 * side * wp.sin(0.8 * phase)
    if front > 0.0 and side == paw:
        h -= 0.065 * tap
        x += 0.015 * tap
    u = wp.clamp(t / 0.68, 0.0, 1.0)
    return wp.vec3(x, y, h) * (u * u * (3.0 - 2.0 * u))


@wp.kernel
def _gallop(
    tick: wp.array[int],
    path: wp.array3d[float],
    weights: wp.array2d[float],
    dogs: wp.array[int],
    loads: wp.array2d[float],
    poses: wp.array2d[wp.transform],
    twists: wp.array2d[wp.spatial_vector],
    profile: wp.array[float],
    targets: wp.array2d[float],
):
    w, i, leg = wp.tid()
    dog = dogs[i]
    pos = wp.transform_get_translation(poses[w, dog])
    rot = wp.transform_get_rotation(poses[w, dog])
    v = wp.quat_rotate_inv(rot, wp.spatial_top(twists[w, dog]))
    omega = wp.quat_rotate_inv(rot, wp.spatial_bottom(twists[w, dog]))
    up = wp.quat_rotate_inv(rot, wp.vec3(0.0, 0.0, 1.0))

    # Track the curved formation in the trunk frame, including the different
    # velocities of the inside and outside legs in each bend.
    t = wp.min(tick[0] // SUBSTEPS, path.shape[0] - 1)
    dt = float(tick[0] % SUBSTEPS) / float(FPS * SUBSTEPS)
    velocity = wp.vec3(path[t, i, 3], path[t, i, 4], 0.0)
    delta = wp.vec3(path[t, i, 0] - pos[0], path[t, i, 1] - pos[1], 0.0) + dt * velocity
    error = wp.quat_rotate_inv(rot, delta)
    desired = wp.quat_rotate_inv(rot, velocity)
    forward = wp.quat_rotate(rot, wp.vec3(1.0, 0.0, 0.0))
    angle = path[t, i, 2] + dt * path[t, i, 5] - wp.atan2(forward[1], forward[0])
    yaw = wp.atan2(wp.sin(angle), wp.cos(angle))
    vx = weights[w, 0] * desired[0] + weights[w, 1] * error[0] + weights[w, 2] * (desired[0] - v[0])
    vy = desired[1] + weights[w, 3] * error[1] + weights[w, 4] * (desired[1] - v[1])
    turn = weights[w, 5] * yaw + path[t, i, 5] + weights[w, 6] * error[1]
    turn = wp.clamp(turn, -1.0, 1.0)

    side = 1.0 if leg == 0 or leg == 2 else -1.0
    front = 1.0 if leg < 2 else -1.0
    time = float(tick[0]) / float(FPS * SUBSTEPS)
    moving = wp.clamp(desired[0] / 0.45, 0.0, 1.0)
    # Finish the transition before the full downhill pull loads the hind legs.
    gallop = wp.clamp((desired[0] - 0.82) / (1.26 - 0.82), 0.0, 1.0)
    gallop = gallop * gallop * (3.0 - 2.0 * gallop)

    # Blend the diagonal trot into a gallop without restarting the stride.
    # Each pair closes up but retains a leading hoof. Mirror the lead across
    # the team and stagger the four takeoffs to keep tension on the traces.
    cadence = weights[w, 15]
    stance = wp.lerp(0.60, weights[w, 16], gallop)
    phase = time * cadence + float(i) * STAGGER
    cycle = 2.0 * wp.pi * (phase - wp.floor(phase))
    lead = side if i == 0 or i == 3 else -side
    phase += 0.5 * lead * wp.lerp(0.5, weights[w, 18], gallop)
    if front < 0.0:
        phase += wp.lerp(0.5, weights[w, 17], gallop)

    # Cubic recovery matches toe speed on both sides of stance. Shift the
    # peak of the flexion within swing while keeping both endpoints fixed.
    phase -= wp.floor(phase + 0.5 * stance)
    swing = wp.clamp((phase - 0.5 * stance) / (1.0 - stance), 0.0, 1.0)
    stride = (swing * swing * (3.0 - 2.0 * swing) - phase) * moving / cadence
    lift = wp.sin(wp.pi * (swing + weights[w, 25] * swing * (1.0 - swing)))

    # Adjust the stance for drawbar load, velocity error, pitch and roll.
    # Only joint targets are actuated. The solver supplies every foot reaction.
    x = weights[w, 7] + stride * (wp.clamp(vx, -0.45, 3.0) - 0.16 * side * turn)
    x += weights[w, 8] * (v[0] - desired[0]) - weights[w, 9] * wp.min(loads[w, i], 35.0)
    y = 0.121 * side + stride * (wp.clamp(vy, -0.45, 0.45) + 0.1934 * front * turn)
    y += weights[w, 10] * (v[1] - desired[1])
    clearance = weights[w, 12] - 0.032 * (1.0 - gallop)
    h = weights[w, 11] - clearance * lift * lift * moving
    h -= weights[w, 13] * (front * up[0] + side * up[1])
    h += weights[w, 14] * (front * omega[1] - side * omega[0])

    # Push off on the hind legs, reach forward, then yield at the shoulders.
    # Adapt leg length to the snow below the trunk and damp the landing.
    x += gallop * front * weights[w, 19]
    extension = (weights[w, 20] + front * weights[w, 22]) * wp.cos(cycle) + weights[w, 21] * wp.sin(cycle)
    vz = wp.spatial_top(twists[w, dog])[2]
    height = pos[2] - sample_snow(profile, pos[0])
    extension -= weights[w, 23] * wp.clamp(vz, -1.5, 1.5)
    extension += weights[w, 24] * wp.clamp(height - 0.32, -0.10, 0.10)
    h += gallop * extension
    rest_time = time - STOP
    if rest_time > 0.0:
        offset = _rest_step(rest_time, i, side, front)
        x += offset[0]
        y += offset[1]
        h += offset[2]
    angles = _leg_angles(x, y, h, side)
    for j in range(3):
        targets[w, 19 * i + 7 + 3 * leg + j] = angles[j]


class Team:
    def __init__(self, dogs, sled, model, worlds):
        self.worlds = worlds
        self.sled = sled
        self.dogs = wp.array(dogs, dtype=int)
        self.profile = wp.array(SNOW_Z, dtype=float)
        self.anchors = wp.array(BOW, dtype=wp.vec3)
        xyz = np.column_stack((FORMATION, np.full(4, 0.325)))
        self.rest = wp.array(np.linalg.norm(xyz + np.array(HARNESS) - BOW, axis=1) + 0.015, dtype=float)
        self.com = model.body_com.reshape((worlds, -1))
        self.loads = wp.zeros((worlds, 4), dtype=float)
        self.path = wp.array(targets(), dtype=float)
        self.weights = wp.array(np.tile(WEIGHTS, (worlds, 1)), dtype=float)

    def pull(self, state):
        n = self.worlds
        wp.launch(
            _tow,
            dim=(n, 4),
            inputs=[
                state.body_q.reshape((n, -1)),
                state.body_qd.reshape((n, -1)),
                self.com,
                self.dogs,
                self.sled,
                self.anchors,
                self.rest,
                self.profile,
            ],
            outputs=[self.loads, state.body_f.reshape((n, -1))],
        )

    def control(self, state, tick, targets):
        n = self.worlds
        wp.launch(
            _gallop,
            dim=(n, 4, 4),
            inputs=[
                tick,
                self.path,
                self.weights,
                self.dogs,
                self.loads,
                state.body_q.reshape((n, -1)),
                state.body_qd.reshape((n, -1)),
                self.profile,
            ],
            outputs=[targets],
        )
