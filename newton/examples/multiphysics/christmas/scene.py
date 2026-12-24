# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Build and advance the sleigh and its team in Newton."""

from pathlib import Path

import numpy as np
import warp as wp
import yaml
from pxr import Usd, UsdShade

import newton
import newton.utils
from newton.solvers import SolverStyle3D

from .costume import SACK_X, Costume, Sack
from .drive import FORMATION, FPS, SNOW_EXTENT, SNOW_X, SUBSTEPS, Team, snow_height
from .outfit import OUTFIT, Outfit
from .rider import Rider
from .sled import BELL_PIVOTS, GIFT_PATHS, LANTERN_PIVOTS, RIBBON_PIVOTS, SLED_PATH, bell_hulls, gift_size
from .snowballs import Snowballs
from .tracks import SnowTracks


def assets(name, root):
    if root is not None:
        return Path(root) / name
    # Support a sibling checkout of newton-assets for offline demos.
    sibling = Path(__file__).resolve().parents[5] / "newton-assets" / name
    return sibling if sibling.is_dir() else newton.utils.download_asset(name)


def pose(x, y, z):
    return wp.transform(wp.vec3(x, y, z), wp.quat_identity())


def contact(mu=0.95):
    return newton.ModelBuilder.ShapeConfig(ke=6e4, kd=500.0, kf=1e4, mu=mu, gap=0.0)


def build_dog(path, visuals):
    dog = newton.ModelBuilder()
    dog.default_shape_cfg = contact()
    source = str(path / "usd/go2.usda")
    if visuals:
        # The Go2 subsets bind materials without declaring the binding API. Author only session overrides.
        source = Usd.Stage.Open(source)
        source.SetEditTarget(source.GetSessionLayer())
        for prim in list(source.Traverse()):
            if prim.IsInstance() and prim.GetName() == "visuals":
                prim.SetInstanceable(False)
        for prim in source.Traverse():
            if prim.HasRelationship("material:binding") and not prim.HasAPI(UsdShade.MaterialBindingAPI):
                UsdShade.MaterialBindingAPI.Apply(prim)
    dog.add_usd(
        source,
        collapse_fixed_joints=True,
        enable_self_collisions=False,
        hide_collision_shapes=True,
        load_visual_shapes=visuals,
        load_sites=False,
    )
    cfg = yaml.safe_load((path / "rl_policies/go2.yaml").read_text(encoding="utf-8"))
    if [name.split("/")[-1] for name in dog.joint_label[1:]] != cfg["mjw_joint_names"]:
        raise ValueError("Go2 joint order differs from the walking policy")
    dog.joint_q[:7] = [0.0, 0.0, 0.325, 0.0, 0.0, 0.0, 1.0]
    dog.joint_q[7:] = cfg["mjw_joint_pos"]
    dog.joint_target_q[7:] = cfg["mjw_joint_pos"]
    # Stiffer, more damped drives keep the outside pair upright while galloping under load.
    dog.joint_target_ke[6:] = [190.0] * 12
    dog.joint_target_kd[6:] = [2.9] * 12
    dog.joint_armature[6:] = [0.014] * 12
    dog.joint_target_mode[6:] = [int(newton.JointTargetMode.POSITION)] * 12
    for i, color in enumerate(dog.shape_color):
        if color is not None and dog.shape_flags[i] & newton.ShapeFlags.VISIBLE and color[0] > 0.8:
            dog.shape_color[i] = (0.55, 0.25, 0.10) if color[0] < 0.9 else (0.16, 0.058, 0.024)
    return dog


def add_snow(builder):
    y = np.linspace(-SNOW_EXTENT, SNOW_EXTENT, 129)
    snow = newton.Heightfield(
        data=snow_height(SNOW_X, y[:, None]), nrow=len(y), ncol=len(SNOW_X), hx=SNOW_EXTENT, hy=SNOW_EXTENT
    )
    return builder.add_shape_heightfield(heightfield=snow, cfg=contact(1.0), color=(0.64, 0.76, 0.88))


def build_sled(scene, ballast, with_pendants):
    mass = 14.0 + ballast
    inertia = wp.mat33(0.115 * mass, 0.0, 0.0, 0.0, 0.27 * mass, 0.0, 0.0, 0.0, 0.3 * mass)
    sled = scene.add_link(
        xform=pose(0.0, 0.0, 0.001),
        mass=mass,
        inertia=inertia,
        com=wp.vec3(0.0, 0.0, 0.55 if ballast else 0.27),
        lock_inertia=True,
        label="sleigh",
    )
    runner = contact(0.0034)
    runner.ke = 1.9e5
    for y in (-0.375, 0.375):
        scene.add_shape_box(
            sled, xform=pose(0.0, y, 0.032), hx=0.82, hy=0.034, hz=0.032, cfg=runner, color=(0.9, 0.55, 0.09)
        )
    scene.add_shape_box(
        sled, xform=pose(0.0, 0.0, 0.155), hx=0.86, hy=0.45, hz=0.035, cfg=contact(), color=(0.64, 0.01, 0.02)
    )
    scene.add_shape_box(
        sled, xform=pose(0.175, 0.0, 0.345), hx=0.175, hy=0.30, hz=0.155, cfg=contact(), color=(0.30, 0.025, 0.025)
    )
    scene.add_shape_box(
        sled, xform=pose(0.027, 0.0, 0.677), hx=0.032, hy=0.30, hz=0.178, cfg=contact(), color=(0.12, 0.035, 0.015)
    )
    # Let loose cloth slide over the backrest trim without changing the sleigh's inertia.
    trim = scene.ShapeConfig(density=0.0, has_shape_collision=False)
    gold = (1.0, 0.51, 0.075)
    for y in (-0.304, 0.304):
        scene.add_shape_box(sled, xform=pose(0.02, y, 0.688), hx=0.032, hy=0.017, hz=0.185, cfg=trim, color=gold)
        scene.add_shape_sphere(sled, xform=pose(0.02, y, 0.878), radius=0.046, cfg=trim, color=gold)
    rail = wp.transform(wp.vec3(0.02, 0.0, 0.856), wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), np.pi / 2))
    scene.add_shape_capsule(sled, xform=rail, radius=0.025, half_height=0.30, cfg=trim, color=(0.70, 0.008, 0.017))
    joints = [scene.add_joint_free(child=sled, label="sleigh_free_joint")]
    lanterns = {}
    ribbons = {}
    bells = {}
    if with_pendants:
        # Deflect snow fragments off the fixed scrolls beside the swinging shades.
        brass = scene.ShapeConfig(density=0.0, has_particle_collision=False, is_visible=False)
        for _, y, _ in LANTERN_PIVOTS.values():
            scene.add_shape_box(
                sled, xform=pose(-0.953, np.copysign(0.468, y), 0.402), hx=0.127, hy=0.043, hz=0.286, cfg=brass
            )
            # Span the curl behind each runner, above the snow contact patch.
            scene.add_shape_box(
                sled, xform=pose(-0.962, np.copysign(0.375, y), 0.052), hx=0.143, hy=0.036, hz=0.036, cfg=brass
            )

        # Place each body origin at its eye. The offset collision shape
        # supplies the mass, center of mass and pendulum inertia.
        def hang(label, pivot, drop, size, density):
            body = scene.add_link(xform=pose(*pivot), label=label)
            cfg = scene.ShapeConfig(density=density, kd=8.0, is_visible=False)
            scene.add_shape_box(body, xform=pose(0.0, 0.0, -drop), hx=size[0], hy=size[1], hz=size[2], cfg=cfg)
            joints.append(
                scene.add_joint_ball(parent=sled, child=body, parent_xform=pose(*pivot), label=f"hook_{label}")
            )
            return body

        for side, pivot in LANTERN_PIVOTS.items():
            lanterns[side] = hang(f"lantern_{side}", pivot, 0.187, (0.057, 0.066, 0.121), 90.0)
        for side, pivot in RIBBON_PIVOTS.items():
            ribbons[side] = hang(f"ribbon_{side}", pivot, 0.126, (0.044, 0.026, 0.033), 140.0)

        # Each fork carries two independent bells. The short branches and
        # their brass eyes follow the bow. The cups can swing into one another.
        hulls = bell_hulls()
        for (side, end), eye in BELL_PIVOTS.items():
            label = f"bell_{side}_{end}"
            body = scene.add_link(xform=pose(*np.add(RIBBON_PIVOTS[side], eye)), label=label)
            cfg = scene.ShapeConfig(density=1490.0, ke=2200.0, kd=9.0, mu=0.15, is_visible=False)
            scene.add_shape_convex_hull(body, mesh=hulls[side, end], cfg=cfg)
            joints.append(
                scene.add_joint_ball(parent=ribbons[side], child=body, parent_xform=pose(*eye), label=f"hook_{label}")
            )
            bells[side, end] = body
    scene.add_articulation(joints, label="sleigh_articulation")
    return sled, lanterns, ribbons, bells


@wp.kernel
def _swing_pendants(
    sled: int,
    pendants: wp.array[int],
    com: wp.array[wp.vec3],
    tick: wp.array[int],
    poses: wp.array2d[wp.transform],
    twists: wp.array2d[wp.spatial_vector],
    forces: wp.array2d[wp.spatial_vector],
):
    w = wp.tid()
    deck = wp.transform_get_rotation(poses[w, sled])
    t = float(tick[0]) / float(FPS * SUBSTEPS)
    distance = wp.transform_get_translation(poses[w, sled])[0]
    speed = wp.clamp(wp.quat_rotate_inv(deck, wp.spatial_top(twists[w, sled]))[0], 0.0, 2.3)
    for i in range(pendants.shape[0]):
        body = pendants[i]
        # Pairs are lanterns, forked ribbons, rear cups and front cups.
        bell = i >= 4
        parent = pendants[2 + i % 2] if bell else sled
        hook = wp.transform_get_rotation(poses[w, parent])
        side = -1.0 if i % 2 == 0 else 1.0
        # The wake reaches the two sides and the individual cups at different times.
        phase = 1.65 * distance + 3.77 * t + 0.83 * side
        if i >= 2:
            phase += 0.43 * distance + 1.7 + 0.51 * side
        if bell:
            phase += -0.85 if i < 6 else 0.85
        gust = wp.sin(phase) + 0.26 * wp.sin(1.47 * phase + side)
        if bell:
            # Smaller eddies excite the short pendulums below the shared bow.
            gust += 0.30 * wp.sin(1.87 * phase + side)
        # Air in the wake follows part of the sled's motion. Subtract each
        # body's COM velocity so drag also damps the swing after the stop.
        wake = wp.vec3(0.65 - 2.0 * gust, 0.26 * wp.cos(phase + side), 0.0)
        air = wp.quat_rotate(deck, wake * speed) - wp.spatial_top(twists[w, body])
        area = 0.004 if bell else (0.009 if i >= 2 else 0.033)
        force = (0.5 * 1.225 * area * wp.length(air)) * air
        rot = wp.transform_get_rotation(poses[w, body])
        # The two cups were modeled at different inclinations. The line
        # from the center of mass to the ring is the pendulum axis.
        pivot_axis = -wp.normalize(com[body])
        axis_z = wp.quat_rotate(rot, pivot_axis)
        up = wp.quat_rotate_inv(hook, axis_z)
        # Predict one substep so a fast strike cannot skip the narrow clearance.
        omega = wp.spatial_bottom(twists[w, body] - twists[w, parent])
        up = wp.normalize(up + wp.cross(wp.quat_rotate_inv(hook, omega), up) / float(FPS * SUBSTEPS))
        # Damp twist more than swing so a glancing hit doesn't wind up a ribbon.
        relative = wp.quat_inverse(hook) * rot
        twist = 2.0 * wp.sign(relative[3]) * wp.dot(pivot_axis, wp.vec3(relative[0], relative[1], relative[2]))
        spin = wp.dot(omega, axis_z)
        torque = 0.006 * omega + (0.072 * twist + 0.010 * spin) * axis_z
        # The hook has less room to swing across the runners than along them.
        limit = 0.78 if bell else (0.65 if i >= 2 else 0.535)
        aspect = 2.3 if bell else 3.1
        radial = wp.length(wp.vec2(up[0], aspect * up[1]))
        excess = wp.atan2(radial, up[2]) - limit
        if excess > 0.0:
            # Angular gradient of atan2(radial, up.z) for the elliptical stop.
            gradient = wp.vec3(up[2] * up[0], up[2] * aspect * aspect * up[1], -radial * radial)
            normal = wp.cross(up, gradient)
            axis = wp.quat_rotate(hook, wp.normalize(normal))
            depth = excess * radial * (radial * radial + up[2] * up[2]) / wp.max(wp.length(normal), 1.0e-5)
            rate = wp.dot(axis, omega)
            torque += (145.0 * depth + 1.35 * wp.max(rate, 0.0)) * axis
        # Scale the stop by inertia about each eye. A small amount of
        # friction at the lower rings damps the short pendulums after a tap.
        reaction = (0.006 if bell else (0.32 if i >= 2 else 1.0)) * torque
        if bell:
            reaction += 0.00016 * omega
        forces[w, body] += wp.spatial_vector(force, -reaction)
        forces[w, parent] += wp.spatial_vector(wp.vec3(0.0), reaction)


def _add_sled_front(scene, sled):
    # Approximate the fitted Sled.usd dash from the footboard up to the rolled lip.
    front = contact()
    front.density = 0.0
    front.is_visible = False
    panel = wp.transform(wp.vec3(0.834, 0.0, 0.35), wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.35))
    scene.add_shape_box(sled, xform=panel, hx=0.05, hy=0.43, hz=0.198, cfg=front, label="sled_front_panel")
    lip = wp.transform(wp.vec3(1.032, 0.0, 0.53), wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), np.pi / 2))
    scene.add_shape_capsule(sled, xform=lip, radius=0.103, half_height=0.35, cfg=front, label="sled_front_lip")

    # Match the turned-up runners beyond the straight bearing surfaces.
    # Keep the lips just clear of level snow so only the flats carry the load.
    runner = contact(0.0034)
    runner.ke = 1.9e5
    runner.density = 0.0
    runner.is_visible = False
    toe = ((0.81, 0.0013), (1.10, 0.0013), (1.20, 0.011), (1.28, 0.029), (1.35, 0.058), (1.36, 0.084), (0.81, 0.034))
    heel = ((-0.81, 0.003), (-1.05, 0.003), (-1.09, 0.020), (-1.09, 0.042), (-0.81, 0.034))
    for profile in (toe, heel):
        points = np.array([(x, y, z) for x, z in profile for y in (-0.029, 0.029)])
        hull = newton.Mesh(points, np.empty(0, dtype=np.int32), compute_inertia=False).compute_convex_hull()
        for y in (-0.375, 0.375):
            scene.add_shape_convex_hull(sled, xform=pose(0.0, y, 0.0), mesh=hull, cfg=runner)


def add_presents(scene, sled):
    rails = contact()
    for y in (-0.429, 0.429):
        scene.add_shape_box(
            sled, xform=pose(-0.412, y, 0.29), hx=0.44, hy=0.021, hz=0.10, cfg=rails, color=(0.52, 0.009, 0.02)
        )
    scene.add_shape_box(
        sled, xform=pose(-0.84, 0.0, 0.35), hx=0.021, hy=0.449, hz=0.16, cfg=rails, color=(0.42, 0.009, 0.018)
    )
    # Stand the long boxes on end with the bows facing the gap. Two flat boxes
    # on edge form the third support. Nothing is tied to another parcel.
    green, blue = (0.018, 0.41, 0.19), (0.026, 0.25, 0.77)
    gold, berry = (1.0, 0.55, 0.045), (0.68, 0.022, 0.097)
    square, tall = (1.0, 1.0, 0.813), (1.0, 1.0, 1.317)
    flat, long = (1.0, 1.0, 0.547), (1.0, 0.503, 0.210)
    upright = wp.quat_identity()
    forward = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), np.pi / 2)
    backward = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), np.pi) * forward
    outward = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), -np.pi / 2)
    # Center offsets, supporting parcel index, local width, fallback proportions, orientation and wrapping.
    boxes = [
        (-0.193, 0.126, None, 0.123, square, upright, green),
        (0.000, -0.095, None, 0.114, tall, upright, green),
        (0.000, 0.133, None, 0.250, flat, outward, gold),
        (0.000, 0.133, 2, 0.250, flat, outward, green),
        (0.193, 0.126, None, 0.123, square, upright, berry),
        (-0.113, -0.069, None, 0.483, long, forward, blue),
        (0.113, -0.069, None, 0.500, long, backward, green),
        (-0.094, -0.065, 5, 0.150, tall, upright, green),
        (0.094, -0.065, 6, 0.152, flat, upright, blue),
        (0.000, 0.104, 3, 0.176, square, upright, gold),
    ]
    cfg = newton.ModelBuilder.ShapeConfig(ke=1.5e4, kd=75.0, kf=1.2e3, mu=0.98, gap=0.0)
    presents = []
    tops = []
    for i, (x, y, support, width, fallback, rot, color) in enumerate(boxes):
        dims = gift_size(GIFT_PATHS[i], width, fallback)
        height = np.abs(wp.quat_rotate_inv(rot, wp.vec3(0.0, 0.0, 1.0))) @ dims
        base = 0.208 if support is None else tops[support] + 0.003
        tops.append(base + height)
        xf = wp.transform(wp.vec3(SACK_X + x, y, base + height / 2), rot)
        body = scene.add_body(xform=xf, label=f"present{i}")
        cfg.density = 0.40 / np.prod(dims)
        scene.add_shape_box(
            body, xform=wp.transform_identity(), hx=dims[0] / 2, hy=dims[1] / 2, hz=dims[2] / 2, cfg=cfg, color=color
        )
        presents.append((body, dims))
    return presents


@wp.kernel
def _tick(tick: wp.array[int]):
    tick[0] += 1


class Simulation:
    def __init__(
        self,
        *,
        root=None,
        worlds=1,
        viewer=None,
        iterations=6,
        linear=22,
        rider=False,
        cloth=False,
        cargo=False,
        snowballs=0,
    ):
        self.worlds = worlds
        self.viewer = viewer
        self.tick = wp.zeros(1, dtype=int)
        path = assets("unitree_go2", root)
        scene = newton.ModelBuilder()
        scene.rigid_gap = 0.0
        if cloth:
            if worlds != 1 or not rider:
                raise ValueError("Costumes require one world with a rider.")
            SolverStyle3D.register_custom_attributes(scene)
        dog = build_dog(path, viewer is not None)
        self.dogs = []
        for i, (x, y) in enumerate(FORMATION):
            self.dogs.append(scene.body_count)
            scene.add_builder(dog, xform=pose(x, y, 0.0), label_prefix=f"dog{i}")
        toes = [i for i, name in enumerate(dog.shape_label) if "_foot/collisions/" in name]
        self.calves = np.asarray(self.dogs)[:, None] + np.array([dog.shape_body[i] for i in toes])
        self.toe_offset = np.array([np.asarray(dog.shape_transform[i])[:3] for i in toes])
        self.toe_radius = np.array([dog.shape_scale[i][0] for i in toes])
        has_sled_asset = SLED_PATH.is_file()
        self.sled, self.lanterns, self.ribbons, self.bells = build_sled(scene, 0.0 if rider else 39.0, has_sled_asset)
        self.pendant_ids = wp.array([*self.lanterns.values(), *self.ribbons.values(), *self.bells.values()], dtype=int)
        self.rider = (
            Rider(scene, assets("unitree_g1", root), self.sled, viewer is not None, worlds, cloth) if rider else None
        )
        self.costume = None
        if cloth:
            if all(path.is_file() for path in OUTFIT):
                self.costume = Outfit(scene, self.rider, viewer is not None)
            else:
                self.costume = Costume(scene, self.rider)
        self.presents = add_presents(scene, self.sled) if cargo else []
        self.sack = Sack(scene, self.sled, visuals=viewer is not None) if cloth and cargo else None
        self.snowballs = Snowballs(scene, self.sled, snowballs) if snowballs else None
        if has_sled_asset:
            # Keep the same front contacts in interactive and headless runs.
            _add_sled_front(scene, self.sled)
        self.show_sled_asset = viewer is not None and has_sled_asset
        self.gift_paths = {}
        if viewer is not None and self.presents:
            self.gift_paths = {
                body: path for (body, _), path in zip(self.presents, GIFT_PATHS, strict=True) if path.is_file()
            }
        if self.show_sled_asset or self.gift_paths:
            # Only hide the original primitives. They still support the rider and cargo.
            for i, body in enumerate(scene.shape_body):
                if (self.show_sled_asset and body == self.sled) or body in self.gift_paths:
                    scene.shape_flags[i] &= ~int(newton.ShapeFlags.VISIBLE)
        self.bodies = scene.body_count
        builder = newton.ModelBuilder()
        builder.rigid_gap = 0.0
        snow = add_snow(builder)
        start = pose(0.0, 0.0, snow_height(0.0))
        builder.replicate(scene, copy_count=worlds, xforms=[start] * worlds)
        self.model = m = builder.finalize()
        self.team = Team(self.dogs, self.sled, m, worlds)
        self.tracks = SnowTracks(m, snow) if cloth else None
        # Reserve contacts for the independent fragments once they land.
        extra_contacts = 18 * self.snowballs.body_count if self.snowballs else 0
        self.pipeline = newton.CollisionPipeline(
            m,
            rigid_contact_max=((224 if cargo else 96) + extra_contacts) * worlds,
            soft_contact_max=max(2048, m.particle_count) if cloth else 0,
            soft_contact_gap=0.012,
        )
        m.soft_contact_ke = 4500.0
        m.soft_contact_kd = 8.0
        m.soft_contact_kf = 55.0
        m.soft_contact_mu = 0.58 if cloth else 0.23
        self.contacts = self.pipeline.contacts()
        self.solver = SolverStyle3D(
            m,
            dynamics=SolverStyle3D.Dynamics.ALL if cloth else SolverStyle3D.Dynamics.AFFINE_BODY,
            config=SolverStyle3D.Config(
                iterations=10,
                linear_iterations=20,
                augmented_lagrangian_rho_scale=1e3,
            ),
        )
        if cloth and self.costume.imported:
            # Include the coupling between cloth particles in contact so the
            # belt and coat can travel together during acceleration.
            self.solver.collision.enable_contact_off_diagonal = True
            # collision = self.solver.collision
            # collision.radius = 0.0016
            # collision.stiff_vf = 0.026
            # collision.stiff_ee = 0.003
            # collision.stiff_ef = 0.0
        elif cloth:
            # The provisional sleeve caps overlap the tunic. Keep garment-to-body
            # collisions on, without trying to untangle the overlapping seams.
            # self.solver.collision.stiff_vf = self.solver.collision.stiff_ee = self.solver.collision.stiff_ef = 0.0
            pass
        self.observables = (
            self.solver.observables({self.solver.ObservableKind.CONTACT_F}, contacts=self.contacts)
            if viewer is not None
            else None
        )
        self.state_0 = m.state()
        self.state_1 = m.state()
        self.control = m.control()
        self.control.joint_target_q = wp.clone(m.joint_target_q)
        self.targets = self.control.joint_target_q.reshape((worlds, -1))
        self.reset()
        if viewer is not None:
            viewer.set_model(m)
        self.graph = None
        if m.device.is_cuda and not wp.config.verify_cuda:
            with wp.ScopedCapture() as cap:
                self.substep()
            self.graph = cap.graph

    def foot_clearance(self, poses):
        """Signed toe clearance, measured from each Go2 foot sphere to the trail."""
        calves = poses[..., self.calves, :]
        axis = calves[..., 3:6]
        t = 2.0 * np.cross(axis, self.toe_offset)
        feet = calves[..., :3] + self.toe_offset + calves[..., 6:7] * t + np.cross(axis, t)
        return feet[..., 2] - snow_height(feet[..., 0]) - self.toe_radius

    def reset(self):
        self.tick.zero_()
        if self.tracks is not None:
            self.tracks.reset()
        if self.snowballs is not None:
            self.snowballs.reset()
        self.team.loads.zero_()
        m = self.model
        wp.copy(self.state_0.joint_q, m.joint_q)
        wp.copy(self.state_0.joint_qd, m.joint_qd)
        newton.eval_fk(m, m.joint_q, m.joint_qd, self.state_0)
        if self.costume:
            wp.copy(self.state_0.particle_q, m.particle_q)
            wp.copy(self.state_0.particle_qd, m.particle_qd)
        self.state_1.assign(self.state_0)
        self.solver.reset(self.state_0)

    def substep(self):
        self.state_0.clear_forces()
        if self.viewer is not None:
            self.viewer.apply_forces(self.state_0)
        self.team.control(self.state_0, self.tick, self.targets)
        self.team.pull(self.state_0)
        if self.lanterns:
            shape = (self.worlds, -1)
            wp.launch(
                _swing_pendants,
                dim=self.worlds,
                inputs=[
                    self.sled,
                    self.pendant_ids,
                    self.model.body_com,
                    self.tick,
                    self.state_0.body_q.reshape(shape),
                    self.state_0.body_qd.reshape(shape),
                ],
                outputs=[self.state_0.body_f.reshape(shape)],
            )
        if self.costume is not None:
            if self.costume.imported:
                self.costume.apply_elasticity(self.state_0)
            self.costume.apply_wind(self.state_0, self.tick, self.sled)
        if self.sack is not None:
            self.sack.attach(self.state_0, self.model.body_com)
        if self.snowballs is not None:
            self.snowballs.prepare(self.model, self.state_0)
        self.pipeline.collide(self.state_0, self.contacts)
        if self.tracks is not None:
            self.tracks.record(self.state_0, self.team, self.contacts)
        self.solver.step(
            self.state_0,
            self.state_1,
            self.control,
            self.contacts,
            1.0 / (SUBSTEPS * FPS),
            observables=self.observables,
        )
        self.state_0.assign(self.state_1)
        wp.launch(_tick, dim=1, inputs=[self.tick])

    def step(self):
        if self.rider is not None:
            self.rider.control(self.state_0, self.tick, self.targets)
        for _ in range(SUBSTEPS):
            if self.graph is not None:
                wp.capture_launch(self.graph)
            else:
                self.substep()
        newton.eval_ik(self.model, self.state_0, self.state_0.joint_q, self.state_0.joint_qd)
