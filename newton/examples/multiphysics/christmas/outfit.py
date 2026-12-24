# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The three Style3D exports fitted to the seated G1."""

import numpy as np
import warp as wp
from PIL import Image
from pxr import Usd, UsdGeom, UsdShade
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

import newton.utils
from newton.solvers import style3d

from .costume import _scarf_wind
from .drive import FPS, SUBSTEPS
from .rider import HIP
from .sled import SANTA_ASSETS

OUTFIT = tuple(SANTA_ASSETS / f"{name}.usd" for name in ("garment", "maozi", "Weibo"))
SCARF_TEXTURE = SANTA_ASSETS / "Weibo_textures" / "PineJacquard.png"


def _property(api, name, count):
    pv = api.GetPrimvar("style3d:" + name)
    values = np.asarray(pv.ComputeFlattened())
    return np.repeat(values, count, axis=0) if pv.GetInterpolation() == "constant" else values


def _fit_collar(points, clearance):
    # The seated export wraps through the opening under G1's visor. Widen
    # the initial drape around the solid head hull, fading out at the shoulders.
    z = points[:, 2]
    chin = 0.044 * np.clip((z - 1.052) / 0.047, 0.0, 1.0)
    radial = points[:, :2].copy()
    radial[:, 0] -= HIP[0] + chin
    radius = np.linalg.norm(radial, axis=1)
    weight = np.clip((z - 0.977) / 0.029, 0.0, 1.0) * np.maximum(1.0 - radius / 0.14, 0.0)
    points[:, 0] -= chin * np.clip((0.16 - radius) / 0.07, 0.0, 1.0)
    points[:, :2] += radial * (clearance * weight / np.maximum(radius, 1.0e-6))[:, None]


def _fit_shoulders(scene, suit, scarf):
    # Seat the coat collar under the wrap, keeping both pieces' original
    # flat patterns and rest lengths. Work in the seated pelvis frame.
    points = np.asarray(scene.particle_q, dtype=float)
    coat = points[suit.coat] - np.asarray(HIP)
    radius = np.linalg.norm(coat[:, :2], axis=1)
    collar = np.interp(coat[:, 2], [0.256, 0.364], [0.0, 1.0]) * np.interp(radius, [0.115, 0.195], [1.0, 0.0])
    points[suit.coat, 2] -= 0.014 * collar

    # The shoulders are wider than the neck. Lift the knit at the sides,
    # easing it forward over the chest and back over the shoulder blades.
    knit = points[scarf.ids] - np.asarray(HIP)
    radius = np.maximum(np.linalg.norm(knit[:, :2], axis=1), 0.001)
    side = (knit[:, 1] / radius) ** 2
    wrap = np.interp(knit[:, 2], [0.211, 0.296, 0.371, 0.443], [0.0, 1.0, 1.0, 0.0])
    wrap *= np.interp(radius, [0.153, 0.265], [1.0, 0.0])
    knit[:, :2] *= (1.0 + (0.026 - 0.012 * side) * wrap / radius)[:, None]
    knit[:, 2] += (0.007 + 0.022 * side) * wrap

    # Follow the two sides of the knot in the exported seated pose. The short
    # end sits between the reins and clear of the rider's left sleeve.
    x, y, z = scarf.local.T
    knot = np.interp(x, [-0.094, -0.048], [1.0, 0.0]) * np.interp(z, [0.802, 0.849], [0.0, 1.0])
    back = np.interp(y, [-0.284, -0.149, -0.117, -0.060], [0.0, 1.0, 1.0, 0.0])
    knit[:, 0] += 0.013 * knot * np.interp(y, [-0.025, 0.006], [1.0, 0.0])
    knit[:, 0] -= 0.016 * back * np.interp(z, [0.786, 0.840], [1.0, 0.0])
    knit[:, 1] -= 0.034 * np.interp(z, [0.628, 0.793], [1.0, 0.0]) * np.interp(y, [0.012, 0.060], [0.0, 1.0])
    tip = np.interp(z, [0.495, 0.585], [1.0, 0.0]) * np.interp(y, [0.075, 0.126], [0.0, 1.0])
    knit[:, 0] += 0.017 * tip
    knit[:, 2] += 0.011 * tip

    # Keep the two layers of the wrap apart. Forcing the fold inwards
    # can send the short end behind the shoulder during untangling.
    points[scarf.ids] = knit + np.asarray(HIP)
    scene.particle_q[:] = points.tolist()


def _fit_to_hulls(scene, rest):
    # Only fit the initial pose. A point deep inside a motor housing can
    # be outside the mesh query distance.
    points = np.asarray(scene.particle_q, dtype=float)
    radii = np.asarray(scene.particle_radius)
    for i, body in enumerate(scene.shape_body):
        if body not in rest or scene.shape_type[i] != newton.GeoType.CONVEX_MESH:
            continue
        mesh = scene.shape_source[i]
        pose = wp.transform_multiply(rest[body], scene.shape_transform[i])
        rotation = np.asarray(wp.quat_to_matrix(wp.transform_get_rotation(pose)), dtype=float).reshape(3, 3)
        vertices = mesh.vertices @ rotation.T + np.asarray(wp.transform_get_translation(pose))
        pad = scene.shape_margin[i] + radii.max()
        lo, hi = vertices.min(axis=0) - pad, vertices.max(axis=0) + pad
        ids = np.flatnonzero(((points > lo) & (points < hi)).all(axis=1))
        if not len(ids):
            continue
        # The largest signed face distance selects the closest exit from a convex solid.
        a, b, c = vertices[mesh.indices.reshape(-1, 3)].transpose(1, 0, 2)
        normals = np.cross(b - a, c - a)
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        distances = np.einsum("ij,kj->ik", points[ids], normals)
        distances -= np.sum(normals * a, axis=1)
        face = distances.argmax(axis=1)
        depth = radii[ids] + scene.shape_margin[i] - distances[np.arange(len(ids)), face]
        points[ids] += np.maximum(depth, 0.0)[:, None] * normals[face]
    scene.particle_q[:] = points.tolist()


def _weld(points, faces):
    # The separate jacket and trouser panels have duplicate points on their
    # sewn borders. Join positions only, retaining both textile and UV seams.
    a, b = cKDTree(points).query_pairs(1.0e-6, output_type="ndarray").T
    pairs = coo_matrix((np.ones(len(a)), (a, b)), shape=(len(points), len(points)))
    _, ids = connected_components(pairs, directed=False)
    # Four panels often meet at one point on the cuffs and hem. Only split
    # a seam if welding it would give an edge more than two incident faces.
    triangles = ids[faces]
    sides = triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    edges, counts = np.unique(np.sort(sides, axis=1), axis=0, return_counts=True)
    for a, b in edges[counts > 2]:
        # At one endpoint, follow each fan of triangles around the vertex
        # without crossing the shared edge. Give each fan its own particle.
        rows, corners = np.nonzero(triangles == a)
        ring = triangles[rows]
        rim = ring[ring != a].reshape(-1, 2)
        links = rim[(rim != b).all(axis=1)]
        graph = coo_matrix((np.ones(len(links)), links.T), shape=pairs.shape)
        _, fan = connected_components(graph, directed=False)
        neighbor = np.where(rim[:, 0] == b, rim[:, 1], rim[:, 0])
        ids[faces[rows, corners]] = ids.max() + 1 + fan[neighbor]
    _, ids = np.unique(ids, return_inverse=True)
    return ids


def _texture(color):
    if not color.HasConnectedSource():
        # The belt uses a solid USD Preview Surface color.
        return np.full((1, 1, 3), np.asarray(color.Get()) * 255.0, dtype=np.uint8)
    shader = color.GetConnectedSource()[0]
    tint = np.asarray(shader.GetInput("scale").Get(), dtype=np.float32)[:3]
    with Image.open(shader.GetInput("file").Get().resolvedPath) as image:
        rgb = np.asarray(image.convert("RGB"))
    return (rgb * tint).astype(np.uint8)


def _visuals(scene, prim, points, faces, particles, visible, label):
    # The texture map and the 2D cutting patterns have independent indices.
    uv = UsdGeom.PrimvarsAPI(prim).GetPrimvar("st")
    corners = np.asarray(uv.ComputeFlattened()).reshape(-1, 3, 2)
    groups = {}
    for subset in UsdGeom.Subset.GetAllGeomSubsets(UsdGeom.Mesh(prim)):
        indices = np.asarray(subset.GetIndicesAttr().Get())
        path = subset.GetPrim().GetRelationship("material:binding").GetTargets()[0]
        groups.setdefault(path, []).extend(indices[visible[indices]])
    if not groups:
        groups[prim.GetRelationship("material:binding").GetTargets()[0]] = np.flatnonzero(visible)
    for path, indices in groups.items():
        if len(indices) == 0:
            continue
        ids = faces[indices].ravel()
        st = corners[indices].reshape(-1, 2)
        if label == "Weibo" and SCARF_TEXTURE.is_file():
            # The USD tiles plain yarn along V. Mirror the half-length knit
            # at the first flower's center so only the two tips get ribbing.
            st = (st - st.min(axis=0)) / np.ptp(st, axis=0)
            st[:, 1] = 0.975 - 0.97 * np.abs(2.0 * st[:, 1] - 1.0)
            texture = SCARF_TEXTURE
        else:
            material = UsdShade.Material.Get(prim.GetStage(), path)
            texture = _texture(material.ComputeSurfaceSource()[0].GetInput("diffuseColor"))
        _, unique, remap = np.unique(np.column_stack((ids, st)), axis=0, return_index=True, return_inverse=True)
        scene.add_deformable_visual_mesh(
            points[ids[unique]],
            remap.ravel(),
            kind="particle",
            parent=particles[ids[unique]],
            uvs=st[unique],
            texture=texture,
            label=f"{label}_{path.name}",
        )


class _Piece:
    def __init__(self, scene, path, visuals):
        stage = Usd.Stage.Open(str(path))
        prim = stage.GetPrimAtPath(f"/Root/{path.stem}/Root_Garment")
        mesh = UsdGeom.Mesh(prim)
        api = UsdGeom.PrimvarsAPI(prim)
        # The seated avatar uses +Y forward and +Z up in the exported point
        # arrays. Its foot plane is 0.47853 m below the pelvis.
        v = np.asarray(mesh.GetPointsAttr().Get())
        self.local = v
        points = v[:, [1, 0, 2]] * [1.0, -1.0, 1.0] + np.asarray(HIP) - [0.0, 0.0, 0.47853]
        if path.stem == "Weibo":
            # Lay the free end over the parcels, clear of the sack.
            angle = 0.60 * np.clip((-v[:, 1] - 0.05) / 0.09, 0.0, 1.0)
            shoulder_x, shoulder_z = HIP[0] - 0.080, HIP[2] + 0.304
            along, height = points[:, 0] - shoulder_x, points[:, 2] - shoulder_z
            points[:, 0] = shoulder_x + np.cos(angle) * along + np.sin(angle) * height
            points[:, 2] = shoulder_z - np.sin(angle) * along + np.cos(angle) * height
            _fit_collar(points, 0.085)
            # Lay the short, folded end over the belt instead of starting inside it.
            points[:, 0] += 0.052 * np.clip((1.026 - points[:, 2]) / 0.167, 0.0, 1.0) * (v[:, 1] > 0.0)
        elif path.stem == "garment":
            _fit_collar(points, 0.080)
        faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        mask = api.GetPrimvar("style3d:isCloth")
        cloth = np.asarray(mask.ComputeFlattened(), dtype=bool) if mask else np.ones(len(faces), dtype=bool)
        used, inverse = np.unique(faces[cloth], return_inverse=True)
        stitches = prim.GetAttribute("style3d:elastic:vertexIndices")
        if stitches:
            seam = np.asarray(stitches.Get())
            fixed = np.asarray(prim.GetAttribute("style3d:elastic:inextensible").Get())
            lengths = np.asarray(prim.GetAttribute("style3d:elastic:restLength").Get())
        if path.stem == "maozi" and stitches:
            # Each of the cap's two panels ends at the center seam. The
            # inextensible stitches fit inside the fabric contact thickness.
            # Share those nodes so self-contact cannot pry the seam apart.
            thickness = _property(api, "collisionThickness", len(v))
            a, b = seam[fixed & (lengths <= thickness[seam].sum(axis=1))].T
            points[a] = points[b] = (points[a] + points[b]) * 0.5
        welded = (
            _weld(points[used], inverse.reshape(-1, 3)) if path.stem in ("garment", "maozi") else np.arange(len(used))
        )
        self.ids = np.full(len(points), -1, dtype=np.int32)
        start = scene.particle_count
        self.ids[used] = start + welded
        if path.stem == "garment":
            trim = []
            for group in UsdGeom.Subset.GetAllGeomSubsets(mesh):
                material = group.GetPrim().GetRelationship("material:binding").GetTargets()[0]
                indices = np.asarray(group.GetIndicesAttr().Get())
                corners = faces[indices[cloth[indices]]]
                if material.name == "Style3DMaterial_2":
                    self.band = np.unique(self.ids[corners])
                elif material.name == "Style3DMaterial_1":
                    trim.append(corners.ravel())
            # Isolate the front of the white hem from the cuffs and collar.
            white = np.unique(np.concatenate(trim))
            _, y, z = v[white].T
            lap = white[(y > 0.035) & (z > 0.39) & (z < 0.51)]
            self.hem = np.unique(self.ids[lap])
        vertices = points[used[np.unique(welded, return_index=True)[1]]]
        triangles = welded[inverse.reshape(-1, 3)]
        pattern = api.GetPrimvar("style3d:panelPosition")
        panel = np.asarray(pattern.Get())
        indices = np.asarray(pattern.GetIndices()) if pattern.IsIndexed() else np.arange(len(panel))
        corners = indices[faces] if pattern.GetInterpolation() == "vertex" else indices.reshape(-1, 3)
        # Pattern Y points down in these exports. Preserve the winding of
        # the surface and reflect only the flat coordinate system.
        panel = panel * [1.0, -1.0]
        density = _property(api, "density", len(faces))[cloth]
        stretch = _property(api, "stretchStiffness", len(faces))[cloth]
        bend = _property(api, "bendingStiffness", len(faces))[cloth]
        if path.stem == "maozi":
            # Reinforce the crown along the flat pattern, leaving a softer
            # fold where the tip and pompom hang over the side.
            height = -panel[corners[cloth], 1].mean(axis=1)
            u = (height - height.min()) / np.ptp(height)
            bend *= np.interp(u, (0.0, 0.09, 0.20, 0.41, 0.53, 1.0), (3.0, 3.0, 46.0, 46.0, 3.0, 3.0))[:, None]
        adjacent = newton.utils.MeshAdjacency(triangles)
        front, back = adjacent.edge_tri_indices.T
        edge_bend = 0.5 * (bend[front] + bend[np.where(back >= 0, back, front)])
        fold = prim.GetAttribute("style3d:fold:vertexIndices")
        if fold:
            # These are flat hems (rest angle pi). Reinforce the marked
            # hinges with the authored multiplier on the fabric stiffness.
            hinges = self.ids[np.asarray(fold.Get())[:, 2:]] - start
            strength = np.asarray(prim.GetAttribute("style3d:fold:strength").Get())
            if not np.allclose(prim.GetAttribute("style3d:fold:restAngle").Get(), np.pi):
                raise ValueError(f"Expected flat hems in {path.name}")
            keys = np.sort(adjacent.edge_indices[:, 2:], axis=1) @ [len(vertices), 1]
            lookup = np.sort(hinges, axis=1) @ [len(vertices), 1]
            order = np.argsort(keys)
            edges = order[np.searchsorted(keys[order], lookup).clip(max=len(order) - 1)]
            if not np.array_equal(keys[edges], lookup):
                raise ValueError(f"Fold missing from the cloth mesh in {path.name}")
            edge_bend[edges] *= strength[:, None]
        first_tri = len(scene.tri_indices)
        style3d.add_cloth_mesh(
            scene,
            pos=(0.0, 0.0, 0.0),
            rot=wp.quat_identity(),
            vel=(0.0, 0.0, 0.0),
            vertices=vertices,
            indices=triangles,
            density=1.0,
            panel_verts=panel,
            panel_indices=corners[cloth],
            tri_aniso_ke=stretch.tolist(),
            edge_aniso_ke=edge_bend.tolist(),
            validate_mesh=False,
        )
        # add_cloth_mesh takes scalar density and radius. Accumulate mass from
        # the actual fabric of each face, including faces sharing a sewn edge.
        areas = np.asarray(scene.tri_areas[first_tri:])
        mass = np.bincount(triangles.ravel(), np.repeat(areas * density / 3.0, 3))
        radii = np.zeros(len(vertices))
        np.maximum.at(radii, welded, _property(api, "collisionThickness", len(v))[used])
        scene.particle_mass[start:] = mass.tolist()
        scene.particle_radius[start:] = radii.tolist()
        self.faces = self.ids[faces[cloth]]
        visible = cloth
        if path.stem == "garment":
            # The white lap trim belongs to the coat. Follow the welded
            # seams to distinguish it from the trousers of the same color.
            edges = self.faces[:, [0, 1, 1, 2]].reshape(-1, 2)
            graph = coo_matrix((np.ones(len(edges)), edges.T), shape=(scene.particle_count, scene.particle_count))
            _, panel = connected_components(graph, directed=False)
            self.coat = np.flatnonzero(panel == panel[self.hem[0]])
            # Keep the covered bib and suspenders in the simulation, but
            # don't draw a second red surface through the chest and back.
            low = points[faces[cloth], 2].min(axis=1)
            trousers = panel[self.faces[:, 0]] == panel[self.faces[low.argmin(), 0]]
            visible = cloth.copy()
            visible[cloth] = ~(trousers & (low > HIP[2] + 0.015))
        self.elastic = []
        if stitches:
            pairs = self.ids[seam]
            keep = pairs[:, 0] != pairs[:, 1]
            stiffness = np.asarray(prim.GetAttribute("style3d:elastic:stiffness").Get())
            compliance = np.where(fixed, 0.0, 1.0 / np.maximum(stiffness, 1.0))
            self.elastic = list(zip(pairs[keep], lengths[keep], compliance[keep], strict=True))
        if visuals:
            _visuals(scene, prim, points, faces, self.ids, visible, path.stem)
        self.pom = None
        if not np.all(cloth):
            trim, index = np.unique(faces[~cloth], return_inverse=True)
            center = points[trim].mean(axis=0)
            nearest = np.argsort(np.linalg.norm(vertices - center, axis=1))[:6]
            self.tip = start + nearest
            self.pom = (points[trim] - vertices[nearest].mean(axis=0), index.ravel())

    def pick(self, mask):
        return np.unique(self.ids[mask & (self.ids >= 0)])


@wp.kernel
def _elastic_edges(
    pairs: wp.array[wp.vec2i],
    rest: wp.array[float],
    compliance: wp.array[float],
    inv_mass: wp.array[float],
    x: wp.array[wp.vec3],
    v: wp.array[wp.vec3],
    forces: wp.array[wp.vec3],
):
    # A local implicit axial impulse. Zero compliance denotes a turned seam.
    k = wp.tid()
    a, b = pairs[k][0], pairs[k][1]
    dt = 1.0 / float(FPS * SUBSTEPS)
    delta = (x[b] - x[a]) + dt * (v[b] - v[a])
    denom = compliance[k] + dt * dt * (inv_mass[a] + inv_mass[b])
    f = wp.normalize(delta) * ((wp.length(delta) - rest[k]) / denom)
    wp.atomic_add(forces, a, f)
    wp.atomic_sub(forces, b, f)


@wp.kernel
def _place_pom(
    positions: wp.array[wp.vec3],
    links: wp.array[int],
    offsets: wp.array[wp.vec3],
    result: wp.array[wp.vec3],
):
    i = wp.tid()
    center = wp.vec3(0.0)
    for k in range(6):
        center += positions[links[k]]
    result[i] = center / 6.0 + offsets[i]


class Outfit:
    imported = True

    def __init__(self, scene, rider, visuals):
        suit = _Piece(scene, OUTFIT[0], visuals)
        self.band = suit.band
        self.hem = suit.hem
        cap, scarf = [_Piece(scene, path, visuals) for path in OUTFIT[1:]]
        _fit_shoulders(scene, suit, scarf)
        _fit_to_hulls(scene, rider.rest)
        self.brim = cap.pick(cap.local[:, 2] < 0.951)
        self.brim_height = 0.420
        self.tip = cap.tip
        self.pom_indices = wp.array(cap.pom[1], dtype=int)
        self.pom_offsets = wp.array(cap.pom[0], dtype=wp.vec3)
        self.pom_points = wp.empty_like(self.pom_offsets)
        self.pom_links = wp.array(self.tip, dtype=int)

        # Observation points only. All garment particles move freely.
        x, y, z = suit.local.T
        self.cuffs = [suit.pick((x * side > 0.125) & (z > 0.57) & (z < 0.755) & (y > 0.309)) for side in (-1, 1)]
        x, y, z = scarf.local.T
        self.collar_ids = scarf.pick(z > 0.875)
        self.knot = scarf.pick((y > -0.056) & (y < -0.024) & (z > 0.85) & (x < -0.08))
        self.tail = scarf.pick(y < -0.493)
        # Only the free tail projects into the wake. The rider's shoulders
        # shelter the fold next to the neck from the oncoming air.
        tail = scarf.pick(y < -0.15)
        self.scarf_faces = wp.array(scarf.faces[np.isin(scarf.faces, tail).all(axis=1)], dtype=int)
        # The USD elastic edges join fabric particles to one another.
        pairs, lengths, compliance = zip(*suit.elastic, *cap.elastic, *scarf.elastic, strict=True)
        self.pairs = wp.array(pairs, dtype=wp.vec2i)
        self.lengths = wp.array(lengths, dtype=float)
        self.compliance = wp.array(compliance, dtype=float)
        self.inv_mass = wp.array(1.0 / np.asarray(scene.particle_mass), dtype=float)

    def apply_elasticity(self, state):
        wp.launch(
            _elastic_edges,
            dim=len(self.pairs),
            inputs=[self.pairs, self.lengths, self.compliance, self.inv_mass, state.particle_q, state.particle_qd],
            outputs=[state.particle_f],
        )

    def apply_wind(self, state, tick, sled):
        wp.launch(
            _scarf_wind,
            dim=len(self.scarf_faces),
            inputs=[tick, state.body_q, state.body_qd, sled, self.scarf_faces, state.particle_q, state.particle_qd],
            outputs=[state.particle_f],
        )

    def draw_trim(self, viewer, state):
        wp.launch(
            _place_pom,
            dim=len(self.pom_offsets),
            inputs=[state.particle_q, self.pom_links, self.pom_offsets],
            outputs=[self.pom_points],
        )
        viewer.log_mesh(
            "/christmas/pom",
            self.pom_points,
            self.pom_indices,
            color=(1.0, 0.96, 0.89),
            backface_culling=False,
            dynamic=True,
        )
