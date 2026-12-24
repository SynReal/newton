# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Optimize the sleigh feedback policies with mirrored policy search on Newton rollouts.

Run with uv run -m newton.examples.multiphysics.christmas.train team --worlds 24 --generations 18 --seed 1224 --output team.npz
or uv run -m newton.examples.multiphysics.christmas.train rider --worlds 14 --generations 24 --seed 609 --output rider.npz
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import warp as wp

import newton.utils

from . import drive
from .rider import in_seat_frame
from .scene import Simulation

logger = logging.getLogger(__name__)


def gallop_cost(sim, body, height, frames):
    """Reward repeatable leaps with real foot support and a short suspension."""
    down = sim.foot_clearance(body) < 0.005
    # Count consecutive airborne frames per paw so a missed landing during
    # acceleration or braking cannot be hidden by a good cruising rhythm.
    t = np.arange(len(frames))[:, None, None, None]
    last = np.maximum.accumulate(np.where(down, t, -1), axis=0)
    longest = np.max(t - last, axis=(0, 2, 3)) / drive.FPS
    missed = np.maximum(longest - 0.22, 0.0) ** 2

    cruising = (frames > 3 * drive.FPS) & (frames <= 17 * drive.FPS)
    frames, down, height = frames[cruising], down[cruising], height[cruising]
    duty = np.mean(down, axis=0)
    stance = np.mean((duty - [0.44, 0.44, 0.48, 0.48]) ** 2, axis=(1, 2))

    # Reward the handover from the hind pair to the fore pair. A diagonal
    # trot can have the right duty factor but never show either of these beats.
    beats = drive.gallop_beats(down).mean(axis=0)
    timing = np.mean((beats - [0.17, 0.24, 0.16]) ** 2, axis=(1, 2))

    # One smooth rise of the trunk per stride, measured above the local slope.
    cadence = sim.team.weights.numpy()[:, 15]
    phase = frames[:, None, None] / drive.FPS * cadence[None, :, None] + drive.STAGGER * np.arange(4)
    target = 0.33 - 0.022 * np.sin(2 * np.pi * phase)
    bounce = np.mean((height - target) ** 2, axis=(0, 2))
    return 110 * stance + 160 * timing + 280 * missed + 5500 * bounce


def team_cost(sim, data, frames):
    body, load, _ = data
    dog = body[:, :, sim.dogs]
    target = drive.targets()[frames, None, :, :]
    offset = dog[:, :, :, :2] - target[:, :, :, :2]
    yaw = 2 * np.arctan2(dog[..., 5], dog[..., 6]) - target[..., 2]
    yaw = np.arctan2(np.sin(yaw), np.cos(yaw))
    cross_track = np.mean(np.sum(offset**2, axis=-1) + 0.3 * yaw**2, axis=(0, 2))
    clearance = dog[..., 2] - drive.snow_height(dog[..., 0])
    fall = np.any((clearance < 0.24) | (clearance > 0.55), axis=(0, 2))
    # Share the average drawbar force, while allowing unloading within a stride.
    imbalance = np.var(np.mean(load, axis=0), axis=1)
    shock = np.mean(np.maximum(load - 28.0, 0.0) ** 2, axis=(0, 2))
    sled = body[:, :, sim.sled]
    x, y, _ = drive.trail(drive.course(frames / drive.FPS)[0])
    progress = np.mean((sled[..., 0] - x[:, None]) ** 2 + (sled[..., 1] - y[:, None]) ** 2, axis=0)
    moving = frames <= drive.STOP * drive.FPS
    gait = gallop_cost(sim, body[moving], clearance[moving], frames[moving])
    return 420 * cross_track + 16 * progress + 0.07 * imbalance + 0.035 * shock + gait + 1e3 * fall


def rider_cost(sim, data, frames):
    body, _, joints = data
    driver = sim.rider
    seat = body[:, :, sim.sled]
    hip = body[:, :, driver.pelvis]
    d = in_seat_frame(seat, hip[..., :3] - seat[..., :3])
    slip = np.sum((d - [0.154, 0.0, 0.652]) ** 2, axis=2)
    torso = body[:, :, driver.bodies["torso_link"]]
    x, y, z, w = np.moveaxis(torso[..., 3:], -1, 0)
    up = np.stack((2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)), axis=2)
    lean = in_seat_frame(seat, up)[..., 0]
    ref = driver.reference.numpy()[frames]
    lean_error = lean - ref[:, None, driver.coords["waist_pitch"]]
    actuators = driver.indices.numpy()
    error = joints[:, :, driver.first + actuators] - ref[:, None, actuators]
    error = np.arctan2(np.sin(error), np.cos(error))
    tracking = np.mean(error**2, axis=2)
    return np.mean(420 * slip + 130 * lean_error**2 + 300 * tracking, axis=0)


def evaluate(sim, weights, parameters, start, steps, objective):
    sim.reset()
    sim.tick.fill_(start * drive.SUBSTEPS)
    parameters.assign(np.asarray(weights, dtype=np.float32))
    # Keep enough samples per stride to detect a limb that never bears weight.
    states, loads, joints = [], [], []
    sample = 5 if sim.rider is not None else 1
    for _ in range(steps // sample):
        for _ in range(sample):
            sim.step()
        states.append(sim.state_0.body_q.numpy().reshape(sim.worlds, -1, 7).copy())
        loads.append(sim.team.loads.numpy().copy())
        if sim.rider is not None:
            joints.append(sim.state_0.joint_q.numpy().reshape(sim.worlds, -1).copy())
    data = np.stack(states), np.stack(loads), np.stack(joints) if joints else None
    frames = np.arange(1, len(states) + 1) * sample + start
    return np.nan_to_num(objective(sim, data, frames), nan=1e6, posinf=1e6)


def train(args):
    rng = np.random.default_rng(args.seed)
    sim = Simulation(
        root=args.asset_root, worlds=args.worlds, rider=args.policy == "rider", cargo=args.policy == "rider"
    )
    args.output.parent.mkdir(exist_ok=True, parents=True)
    # Pair the initial value and search deviation in drive.WEIGHTS order.
    center, std = np.array(
        [
            (1.21, 0.015),  # feedforward speed
            (4.781753, 0.24),  # longitudinal tracking
            (0.07520011, 0.025),  # speed feedback
            (2.4230747, 0.15),  # lateral tracking
            (0.19156194, 0.02),  # lateral speed feedback
            (3.8311598, 0.24),  # heading feedback
            (0.40969726, 0.06),  # steer toward the formation
            (-0.02, 0.0032),  # foot position at rest
            (0.035403762, 0.0025),  # fore-aft speed correction
            (0.0007428676, 0.000065),  # tow load correction
            (0.045964163, 0.003),  # lateral velocity correction
            (0.30098078, 0.0018),  # stance height
            (0.095, 0.003),  # swing clearance
            (0.08, 0.006),  # attitude feedback
            (0.0068, 0.00042),  # angular damping
            (3.81, 0.039),  # cadence (strides/s)
            (0.55, 0.005),  # stance fraction
            (0.631, 0.006),  # hind leg phase advance
            (0.044, 0.003),  # left-right lead
            (0.012, 0.003),  # reach
            (-0.028, 0.0014),  # leg extension cosine
            (0.0, 0.0012),  # leg extension sine
            (0.012, 0.0012),  # fore-hind extension difference
            (0.027, 0.0014),  # vertical damping
            (0.452, 0.022),  # trunk height feedback
            (-0.22, 0.041),  # lift timing
        ]
    ).T
    objective = team_cost
    parameters = sim.team.weights
    if args.policy == "rider":
        objective = rider_cost
        parameters = sim.rider.weights
        center = np.array([0.0, 0.8, 0.08, 0.9, 0.08, 0.0, 0.05, 0.02, 0.02, 0.02, 0.0, 0.0])
        std = np.array([0.035, 0.35, 0.05, 0.35, 0.05, 0.18, 0.025, 0.055, 0.25, 0.03, 0.025, 0.022])
    if args.start:
        with np.load(args.start) as checkpoint:
            center = checkpoint["center"]
        if center.shape != std.shape or not np.isfinite(center).all():
            raise ValueError(f"Invalid {args.policy} parameter vector in {args.start}")
        std *= 0.3
    count = args.worlds // 2 - 1
    original = center.copy()
    for generation in range(args.generations):
        noise = rng.standard_normal((count, len(center)))
        noise = np.vstack((noise, -noise))
        scale = 1.0 - 0.8 * generation / args.generations
        trial = np.vstack((center, original, center + std * scale * noise))
        # Extend the early launch exercises to cover the turn and finally deceleration.
        start = 0
        steps = min(1100, 550 + 125 * (generation // 3))
        if args.policy == "rider":
            start, steps = (0, 265) if generation < 18 else (0, 520)
        if args.start:
            start, steps = 0, 1250
        costs = evaluate(sim, trial, parameters, start, steps, objective)
        best = np.argsort(costs)
        elite = best[: max(3, args.worlds // 4)]
        delta = np.average(trial[elite] - center, axis=0, weights=np.arange(len(elite), 0, -1))
        center = center + 0.75 * delta
        logger.info(
            "gen %02d frames %d init %.4f mean policy %.4f best %.4f weights %s",
            generation,
            steps,
            costs[1],
            costs[0],
            costs[best[0]],
            np.round(center, 5),
        )
        np.savez(args.output, center=center, original=original, generation=generation, trial=trial, costs=costs)

    trial = np.vstack((np.tile(center, (args.worlds // 2, 1)), np.tile(original, (args.worlds // 2, 1))))
    costs = evaluate(sim, trial, parameters, 0, 1250, objective)
    fitted, baseline = np.split(costs, 2)
    logger.info(
        "Full route mean loss %.4f vs %.4f initially, worst %.4f vs %.4f",
        np.mean(fitted),
        np.mean(baseline),
        np.max(fitted),
        np.max(baseline),
    )
    np.savez(args.output, center=center, original=original, validation=costs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("policy", choices=("team", "rider"))
    parser.add_argument("--asset-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", type=Path, help="Start a narrower search around a previous checkpoint.")
    parser.add_argument("--seed", type=int, default=244)
    parser.add_argument("--generations", type=int, default=30)
    parser.add_argument("--worlds", type=int, default=16)
    args = parser.parse_args()
    if args.worlds < 6 or args.worlds % 2 or args.generations < 1:
        parser.error("Choose an even number of worlds >= 6 and at least one generation.")
    newton.utils.setup_console_logging(rich=False)
    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    train(args)
