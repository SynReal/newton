# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Example Christmas sleigh

Four antlered Unitree Go2s pull a sleigh from a hilltop to a flat clearing through a snowy S-bend.
A shared policy blends their starting trot into a staggered reindeer gallop. A second policy balances the seated G1.
Style3D advances the robots, sleigh, parcels, cloth sack, coat, cap and scarf together.
The team leaves tracks in the snow as the lanterns and bells swing behind the sleigh.
Aim with the mouse and press B to throw a snowball made of eight irregular, free rigid pieces.
C toggles the camera and P replays the ride.

Success criteria:
- All four Go2s push off, briefly go airborne and land on their front feet during the run.
- They pull the sleigh downhill and stop on the flat.
- The seated G1 cheers with its right hand and keeps both reins clear of its left sleeve.
- The free cloth belt stays around the waist as G1 moves.
- All sixteen feet leave impressions on the snow.
- The sack stays attached at its base and the parcels move freely inside it.
- The scarf streams and flutters behind the rider, then hangs down at rest.
- Both lanterns keep swinging. The four bells stay on their own rings and swing independently.
- After the stop the dogs tap individual paws and the rider continues moving.
- The snowballs stay assembled in reserve and their unequal fragments have the same total mass per ball.

Runs:
- `python -m newton.examples christmas_sleigh`
"""

from pathlib import Path

import numpy as np
import warp as wp

import newton
import newton.examples
from newton.examples.multiphysics.christmas.decor import Decorations, rein_clearance
from newton.examples.multiphysics.christmas.drive import FPS, STOP, course, gallop_beats, snow_height, trail
from newton.examples.multiphysics.christmas.rider import in_seat_frame
from newton.examples.multiphysics.christmas.scene import Simulation
from newton.examples.multiphysics.christmas.sled import BELL_PIVOTS, LANTERN_PIVOTS, RIBBON_PIVOTS
from newton.examples.multiphysics.christmas.snowballs import Snowballs


def _camera(viewer, pos, t, *, show_pendants):
    # Time, focus along the convoy, focus height, range, bearing and elevation.
    if show_pendants:
        # Follow the near hook for two swings, then lift to the rider.
        tracking = [
            (7.9, 1.58, 0.50, 4.72, -111, 12),
            (9.0, -0.45, 0.31, 1.77, -129, 4),
            (10.55, -0.69, 0.29, 1.61, -115, 6),
            (11.55, -0.04, 1.01, 1.46, -91, 10),
            (12.45, 0.23, 0.91, 2.10, -41, 6),
        ]
    else:
        tracking = [
            (8.1, 1.58, 0.50, 4.72, -111, 12),
            (9.35, -0.04, 1.01, 1.46, -108, 11),
            (10.35, 0.04, 1.01, 1.35, -74, 7),
            (11.9, 0.23, 0.91, 2.10, -41, 6),
        ]
    shots = [
        (0.0, 1.90, 0.45, 4.35, -43, 17),
        (1.6, 0.22, 0.91, 1.9, -35, 8),
        (2.1, 0.26, 0.87, 2.05, -40, 9),
        (3.8, 1.73, 0.50, 4.50, -56, 14),
        # Track the gallop broadside with the feet and antlers in frame.
        (5.0, 2.86, 0.32, 2.46, -53, 14),
        (6.45, 2.56, 0.30, 2.37, -98, 12),
        (7.03, 2.15, 0.16, 2.21, -122, 31),
        *tracking,
        (13.4, 0.20, 0.91, 1.86, -33, 5),
        (14.9, 2.91, 0.36, 2.67, -39, 7),
        (15.9, 1.64, 0.55, 4.32, -77, 8),
        (16.9, 0.20, 0.73, 2.37, -58, 10),
        (18.7, 1.75, 0.48, 4.43, -48, 16),
        (20.6, 1.83, 0.52, 4.60, -42, 11),
        (22.0, 0.15, 0.87, 2.32, -29, 7),
        (23.7, 0.19, 0.86, 2.38, -38, 8),
        (25.1, 2.48, 0.41, 3.65, -53, 15),
        (26.4, 2.92, 0.35, 2.87, -61, 9),
        (28.8, 2.85, 0.37, 2.89, -46, 8),
        (30.6, 0.20, 0.90, 2.27, -32, 9),
        (31.65, 0.18, 0.91, 2.28, -37, 9),
        (34.0, 1.90, 0.48, 4.52, -46, 15),
    ]
    index = np.searchsorted([s[0] for s in shots[1:-1]], t)
    a, b = shots[index], shots[index + 1]
    u = min(1.0, (t - a[0]) / (b[0] - a[0]))
    _, x, z, d, az, el = np.asarray(a) + (np.asarray(b) - a) * u * u * (3.0 - 2.0 * u)
    yaw = trail(course(t)[0])[2]
    center = np.array([pos[0] + x * np.cos(yaw), pos[1] + x * np.sin(yaw), z])
    center[2] += snow_height(center[0])
    angle = yaw + np.deg2rad(az)
    # Preserve the width of the convoy shot in narrower windows.
    camera = getattr(viewer, "camera", None)
    if getattr(camera, "width", 0) and getattr(camera, "height", 0):
        d *= max(1.0, 16.0 * camera.height / (9.0 * camera.width))
    eye = center + d * np.array([np.cos(angle), np.sin(angle), np.tan(np.deg2rad(el))])
    viewer.set_camera(wp.vec3(*eye), float(-el), float(180 + np.rad2deg(angle)))


class Example:
    def __init__(self, viewer, args):
        self.viewer = viewer
        self.frame_dt = 1.0 / FPS
        self.follow = not args.free_camera
        self.camera_key = self.replay_key = self.throw_key = False
        self.throw_tap = False
        self.visible = not isinstance(viewer, newton.viewer.ViewerNull)
        self.sim = Simulation(
            root=args.asset_root,
            viewer=viewer if self.visible else None,
            rider=True,
            cloth=True,
            cargo=True,
            snowballs=args.snowballs,
        )
        self._restart_clock()
        for path, controller in ((args.team_policy, self.sim.team), (args.rider_policy, self.sim.rider)):
            if path is not None:
                with np.load(path) as checkpoint:
                    weights = checkpoint["center"]
                if weights.shape != (controller.weights.shape[1],) or not np.isfinite(weights).all():
                    raise ValueError(f"Invalid controller parameters in {path}")
                controller.weights.assign(weights.astype(np.float32)[None, :])
        self.model = self.sim.model
        self.state_0 = self.sim.state_0
        self.state_1 = self.sim.state_1
        self.contacts = self.sim.contacts
        self.control = self.sim.control
        if self.visible:
            self.viewer.show_ground = False
            self.viewer.show_triangles = False
            self.decor = Decorations(viewer, self.sim)
            _camera(viewer, (0.0, 0.0), 0.0, show_pendants=self.sim.show_sled_asset)
            if hasattr(viewer, "register_ui_callback") and hasattr(viewer, "camera"):
                viewer.register_ui_callback(self._aim, position="free")

    def _aim(self, ui):
        self.sim.snowballs.aim_at_cursor(self.viewer, ui)
        # A short press and release can both arrive between physics frames.
        if ui.is_key_pressed(ui.Key.b, False) and not ui.get_io().want_text_input:
            self.throw_tap = True

    def gui(self, ui):
        balls = self.sim.snowballs
        ui.text(f"B  Throw snowball at cursor   {balls.next_ball + 1}/{balls.count}")
        ui.text("C  Follow / free camera")
        ui.text("P  Replay the ride")

    def _restart_clock(self):
        self.frame = 0
        self.sim_time = 0.0
        self.travel = self.wave_height = self.cheer_height = 0.0
        self.min_tip = np.inf
        self.max_tip = -np.inf
        self.scarf_trail = self.scarf_drop = 0.0
        self.scarf_low, self.scarf_high = np.inf, -np.inf
        # A launch impulse alone should not satisfy the downhill swing check.
        if self.sim.lanterns:
            centers = self.sim.model.body_com.numpy()[self.sim.pendant_ids.numpy()]
            self.pendant_up = -centers / np.linalg.norm(centers, axis=1, keepdims=True)
        self.pendant_low = np.ones((4, len(self.sim.pendant_ids)))
        self.pendant_high = -self.pendant_low
        self.bell_low = np.full(2, np.inf)
        self.bell_high = -self.bell_low
        self.pull = np.zeros(4)
        self.stance_frames = np.zeros((4, 4))
        self.gallop_frames = np.zeros((4, 3), dtype=int)
        self.airborne = np.zeros((4, 4), dtype=int)
        self.first_tap = np.full(4, np.inf)
        self.min_yaw = np.inf
        self.max_yaw = -np.inf

    def step(self):
        replay = self.viewer.is_key_down("p")
        if replay and not self.replay_key:
            self.sim.reset()
            self._restart_clock()
        self.replay_key = replay
        throw = self.viewer.is_key_down("b")
        camera = getattr(self.viewer, "camera", None)
        if (throw or self.throw_tap) and not self.throw_key and not replay and hasattr(camera, "get_world_ray"):
            self.sim.snowballs.throw(self.state_0, camera)
        self.throw_key = throw
        self.throw_tap = False
        self.sim.step()
        self.frame += 1
        self.sim_time = self.frame * self.frame_dt
        if self.visible:
            self.decor.record_runners(self.frame)

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        if self.visible:
            camera = self.viewer.is_key_down("c")
            if camera and not self.camera_key:
                self.follow = not self.follow
            self.camera_key = camera
            if self.follow:
                p = self.state_0.body_q[self.sim.sled : self.sim.sled + 1].numpy()[0]
                _camera(self.viewer, p, self.sim_time, show_pendants=self.sim.show_sled_asset)
            self.viewer.log_state(self.state_0)
            self.decor.draw(self.sim_time)
            self.viewer.log_contacts(self.contacts, self.state_0, observables=self.sim.observables)
        self.viewer.end_frame()

    def test_post_step(self):
        """Check upright robots, seat support, sack anchors and finite cloth motion."""
        sim = self.sim
        body = self.state_0.body_q.numpy()
        dogs = body[sim.dogs]
        sled = body[sim.sled]
        height = dogs[:, 2] - snow_height(dogs[:, 0])
        assert np.isfinite(body).all() and np.all((height > 0.22) & (height < 0.52)), "Go2 lost its footing"
        clearance = sled[2] - snow_height(sled[0])
        assert abs(clearance) < 0.045, "Runners lost the trail"
        if sim.lanterns:
            pendants = body[[*sim.lanterns.values(), *sim.ribbons.values(), *sim.bells.values()]]
            eyes = in_seat_frame(sled, pendants[:4, :3] - sled[:3])
            hooks = [*LANTERN_PIVOTS.values(), *RIBBON_PIVOTS.values()]
            assert np.max(np.abs(eyes - hooks)) < 0.001, "Pendant slipped off its hook"
            assert len(set(sim.bells.values())) == 4, "Expected four separate bell bodies"
            forks = body[[sim.ribbons[side] for side, _ in sim.bells]]
            rings = in_seat_frame(forks, pendants[4:, :3] - forks[:, :3])
            assert np.max(np.abs(rings - list(BELL_PIVOTS.values()))) < 0.001, "Bell slipped off its ring"
            # Test for tilt relative to the deck, excluding spin about the vertical.
            xyz = pendants[:, 3:6]
            tangent = 2.0 * np.cross(xyz, self.pendant_up)
            axes = self.pendant_up + pendants[:, 6:7] * tangent + np.cross(xyz, tangent)
            tilt = in_seat_frame(sled, axes)
            assert np.all(tilt[:2, 2] > 0.80) and np.max(np.abs(tilt[:2, 1])) < 0.21, "Lantern exceeded hook clearance"
            assert np.all(tilt[2:4, 2] > 0.74) and np.max(np.abs(tilt[2:4, 1])) < 0.27, "Ribbon exceeded hook clearance"
            local = in_seat_frame(forks, axes[4:])
            assert np.all(local[:, 2] > 0.65) and np.max(np.abs(local[:, 1])) < 0.60, "Bell exceeded ring clearance"
            if 4.0 < self.sim_time <= 16.0:
                # Subtract the shared swing and compare front and rear on each fork.
                delta = local[:2, 0] - local[2:, 0]
                self.bell_low = np.minimum(self.bell_low, delta)
                self.bell_high = np.maximum(self.bell_high, delta)
            window = (self.frame - 1) // (4 * FPS)
            if window < len(self.pendant_low):
                self.pendant_low[window] = np.minimum(self.pendant_low[window], tilt[:, 0])
                self.pendant_high[window] = np.maximum(self.pendant_high[window], tilt[:, 0])
        assert np.all(np.sum(dogs[:, 3:5] ** 2, axis=1) < 0.12), "Go2 tipped over"
        hip = body[sim.rider.pelvis]
        seated = in_seat_frame(sled, hip[:3] - sled[:3])
        assert 0.59 < seated[2] < 0.72 and np.linalg.norm(seated[:2]) < 0.27, "G1 left the seat"
        cloth = self.state_0.particle_q.numpy()
        outfit = cloth[: sim.sack.rings[0, 0]]
        assert np.isfinite(cloth).all() and np.max(np.linalg.norm(outfit - hip[:3], axis=1)) < 0.96, "Costume detached"
        if sim.costume.imported:
            band = in_seat_frame(hip, cloth[sim.costume.band] - hip[:3])
            # The jacket rises with the arm. Measure the belt relative to the hem.
            hem = in_seat_frame(hip, cloth[sim.costume.hem] - hip[:3])
            center = band.mean(axis=0)
            assert 0.035 < center[2] - hem[:, 2].mean() < 0.145, "Belt slipped along the coat"
            assert np.linalg.norm(center[:2]) < 0.055 and 0.0 < center[2] < 0.20, "Belt left the torso"
            assert np.all(band[:, :2].min(axis=0) < -0.055) and np.all(band[:, :2].max(axis=0) > 0.055), (
                "Belt no longer surrounds G1"
            )
        base = in_seat_frame(sled, cloth[sim.sack.particles.numpy()] - sled[:3])
        assert np.max(np.linalg.norm(base - sim.sack.offsets.numpy(), axis=1)) < 0.10, "Sack base detached"
        torso = body[sim.rider.bodies["torso_link"]]
        x, y, z, w = torso[3:]
        up = np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])
        assert up[2] > 0.89, "G1 lost balance"
        brim = cloth[sim.costume.brim].mean(axis=0)
        assert np.linalg.norm(brim - torso[:3] - sim.costume.brim_height * up) < 0.05, "Cap slipped off"
        wrists = [body[sim.rider.bodies[f"{side}_wrist_yaw_link"], :3] for side in ("left", "right")]
        for sleeve, wrist in zip(sim.costume.cuffs, wrists, strict=True):
            cuff = cloth[sleeve].mean(axis=0)
            assert np.linalg.norm(cuff - wrist) < 0.065, "Sleeve slipped off"
        tip = float(np.mean(cloth[sim.costume.tip, 2]) - hip[2])
        self.min_tip = min(self.min_tip, tip)
        self.max_tip = max(self.max_tip, tip)
        assert 0.25 < tip < 0.87, "Cap left the head"
        knot = cloth[sim.costume.knot].mean(axis=0)
        collar = cloth[sim.costume.collar_ids]
        if sim.costume.imported:
            # The fold can slide around the shoulders. Check the wrap against
            # the neck itself, independently of the material point at the fold.
            wrap = in_seat_frame(torso, collar - torso[:3])
            assert np.linalg.norm(wrap.mean(axis=0) - [0.0, 0.0, 0.34]) < 0.11, "Scarf left the neck"
            assert wrap[:, 1].min() < -0.045 and wrap[:, 1].max() > 0.045, "Scarf slipped to one side"
        else:
            assert np.min(np.linalg.norm(collar - knot, axis=1)) < 0.035, "Scarf came untied"
        tail = in_seat_frame(sled, cloth[sim.costume.tail].mean(axis=0) - knot)
        if 5.0 < self.sim_time <= 16.0:
            self.scarf_trail -= tail[0] * self.frame_dt
            self.scarf_low = min(self.scarf_low, tail[2])
            self.scarf_high = max(self.scarf_high, tail[2])
        if 24.0 < self.sim_time <= 27.0:
            self.scarf_drop -= tail[2] * self.frame_dt
        assert int(self.contacts.rigid_contact_count.numpy()[0]) <= self.contacts.rigid_contact_max
        soft_count = int(self.contacts.soft_contact_count.numpy()[0])
        assert soft_count <= self.contacts.soft_contact_max
        self.pull += sim.team.loads.numpy()[0] * self.frame_dt
        if self.frame == 1:
            assert sled[2] > 1.0, "Sleigh did not start on the hill"
            shapes = self.contacts.soft_contact_shape.numpy()[:soft_count]
            if sim.costume.imported:
                flags = self.model.particle_flags.numpy()[: len(outfit)]
                assert np.all(flags & int(newton.ParticleFlags.ACTIVE)), "Inactive garment particle"
                assert np.all(self.model.particle_inv_mass.numpy()[: len(outfit)] > 0.0), "Pinned garment particle"
                assert not np.isin(sim.costume.pairs.numpy(), sim.costume.band).any(), "Elastic added to the belt"
            on_rider = np.isin(self.model.shape_body.numpy()[shapes], list(sim.rider.bodies.values()))
            contacts = self.model.shape_type.numpy()[shapes[on_rider]]
            assert contacts.size and np.all(contacts == newton.GeoType.CONVEX_MESH), "Expected G1 cloth hull contacts"
        if self.frame == 12 * FPS:
            assert 0.1 < sled[2] < 0.55, "Sleigh did not descend the hill"
        if self.frame == 17 * FPS:
            assert sled[0] > 23.0 and abs(sled[2]) < 0.045, "Runners missed the flat runout"
        feet = sim.foot_clearance(body)
        grounded = feet < 0.005
        if self.sim_time <= STOP:
            self.airborne = np.where(grounded, 0, self.airborne + 1)
            assert np.max(self.airborne) <= 0.26 * FPS, "Go2 missed a paw landing"
        if 3.0 < self.sim_time <= 19.0:
            self.stance_frames += grounded
            if self.sim_time <= 17.0:
                self.gallop_frames += gallop_beats(grounded)
        if 21.8 < self.sim_time <= 27.0:
            raised = feet[:, :2].max(axis=1) > 0.018
            self.first_tap[raised] = np.minimum(self.first_tap[raised], self.sim_time)
        if 25.0 < self.sim_time <= 32.0:
            yaw = np.arctan2(2 * (w * z + x * y), 1.0 - 2 * (y * y + z * z))
            self.min_yaw = min(self.min_yaw, yaw)
            self.max_yaw = max(self.max_yaw, yaw)
        self.travel = max(self.travel, float(sled[0]))
        right = in_seat_frame(sled, wrists[1] - sled[:3])[2]
        if self.sim_time < 3.0:
            self.wave_height = max(self.wave_height, right)
        if 21.0 <= self.sim_time <= 24.0:
            self.cheer_height = max(self.cheer_height, right)
            hand = body[sim.rider.bodies["left_wrist_yaw_link"]]
            cuff = cloth[sim.costume.cuffs[0]]
            assert rein_clearance(sled, hand, cuff, bool(sim.lanterns)) > 0.0, "Reins crossed the left cuff"

    def test_final(self):
        """Check the wave, actual traction, turn and stop as their phases finish."""
        assert np.all(self.sim.sack.bodies.numpy() == self.sim.sled), "Sack tethered to a parcel"
        pool = self.sim.snowballs
        mass = self.model.body_mass.numpy()[pool.first :].reshape(pool.count, -1)
        assert np.all(mass > 0.0) and np.all(np.ptp(mass, axis=1) > 0.0), "Expected unequal, dynamic snow fragments"
        assert np.allclose(mass.sum(axis=1), mass[0].sum()), "Snowball mass depends on its fracture pattern"
        windows = self.frame // (4 * FPS)
        swing = self.pendant_high[:windows] - self.pendant_low[:windows]
        assert np.all(swing > 0.24), "A lantern, ribbon or bell stopped swinging during the ride"
        if self.sim.bells and self.sim_time >= 16.0:
            assert np.all(self.bell_high - self.bell_low > 0.14), "Two bells moved as one piece"
        unused = pool.released.numpy() == 0
        positions = self.state_0.body_q.numpy()[pool.first :, :3]
        centers = (positions - pool.offsets.numpy()).reshape(pool.count, -1, 3)
        assert np.all(np.ptp(centers[unused], axis=1) < 0.001), "A snowball came apart before launch"
        if self.sim_time >= 2.0:
            assert self.wave_height > 1.04, "G1 did not wave"
            assert self.max_tip - self.min_tip > 0.01, "Cap did not move"
        if self.sim_time >= 8.0:
            assert self.travel > 8.0 and np.min(self.pull) > 3.0, "Team did not pull the sleigh"
            marks = self.sim.tracks.counts.numpy()
            assert len(marks) == 16 and np.min(marks) > 16, "A foot failed to leave tracks"
        if self.sim_time >= 17.0:
            assert self.scarf_trail / 11.0 > 0.22, "Scarf did not trail behind G1"
            assert self.scarf_high - self.scarf_low > 0.07, "Scarf did not flutter"
            beats = self.gallop_frames / (14 * FPS)
            assert np.all(beats > [0.04, 0.10, 0.05]), "Expected forefoot catch, hindfoot push and flight on each Go2"
        if self.sim_time >= 19.0:
            duty = self.stance_frames / (16 * FPS)
            assert np.all((duty > 0.28) & (duty < 0.73)), "Go2 failed to alternate stance and swing"
        if self.sim_time >= 22.0:
            sled = self.state_0.body_q.numpy()[self.sim.sled]
            destination = trail(course(self.sim_time)[0])[:2]
            assert np.linalg.norm(sled[:2] - destination) < 0.85, "Sleigh missed the stop after the S-bend"
            speed = np.linalg.norm(self.state_0.body_qd.numpy()[self.sim.sled, :3])
            assert speed < 0.22, "Sleigh did not stop"
        if self.sim_time >= 23.5:
            assert self.cheer_height > 1.18, "G1 did not raise its free hand to cheer"
        if self.sim_time >= 27.0:
            assert self.scarf_drop / 3.0 > 0.18, "Scarf did not settle after braking"
            assert np.isfinite(self.first_tap).all(), "A dog never tapped a paw"
            assert np.min(np.diff(np.sort(self.first_tap))) > 0.25, "The dogs tapped in unison"
        if self.sim_time >= 32.0:
            assert self.max_yaw - self.min_yaw > 0.16, "G1 went still after cheering"

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        parser.add_argument(
            "--asset-root", type=Path, help="Local newton-assets checkout with unitree_go2 and unitree_g1."
        )
        parser.add_argument(
            "--team-policy", type=Path, help="Override the shared Go2 controller with a training checkpoint."
        )
        parser.add_argument(
            "--rider-policy", type=Path, help="Override the seated G1 controller with a training checkpoint."
        )
        parser.add_argument(
            "--snowballs",
            type=int,
            choices=range(1, Snowballs.MAX_COUNT + 1),
            default=Snowballs.MAX_COUNT,
            help="Number of eight-piece snowballs to reuse in throwing order.",
        )
        parser.add_argument("--free-camera", action="store_true", help="Disable the animated tracking camera.")
        return parser


if __name__ == "__main__":
    viewer, args = newton.examples.init(Example.create_parser())
    newton.examples.run(Example(viewer, args), args)
