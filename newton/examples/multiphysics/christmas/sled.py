# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Fit the optional sleigh and parcel artwork to their simulated bodies."""

from collections import defaultdict
from functools import cache
from pathlib import Path

import numpy as np
import warp as wp
from PIL import Image, ImageStat
from pxr import Usd, UsdGeom, UsdShade
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

import newton
import newton.usd

SANTA_ASSETS = Path(__file__).resolve().parents[4] / "santa_assets"
SLED_PATH = SANTA_ASSETS / "Sled/Sled.usd"
# Seven parcels packed inside the sack, then three distinct wrappings at the opening.
GIFT_PATHS = tuple(SANTA_ASSETS / f"gift/gift_{n:02d}/gift_{n:02d}.usd" for n in (2, 5, 9, 10, 1, 7, 8, 4, 11, 3))

# The deck is at 19 cm and the seat at 50 cm in the physics model.
_HULL_X = (-1.78, -0.82, 0.08, 1.78)
_FITTED_X = (-1.114, -0.568, 0.435, 1.387)
_HULL_Z = (0.0, 0.42, 0.58, 0.985, 1.77)
_FITTED_Z = (0.0, 0.144, 0.194, 0.5, 0.90)
# Keep the scrollwork continuous and place the runners over the two tracks at y = +/-0.375 m.
_RUNNER_X = (-1.78, 0.81, 1.78)
_FITTED_RUNNER_X = (-1.11, 0.844, 1.387)
_RUNNER_WIDTH = 0.64
_RUNNER_HEIGHT = 0.385

# Leave room on either side of the shades for the scrolls and the bell sprays.
_BRACKET_EXTENSION = 0.096
_FINIAL_EXTENSION = 0.043
_EYE_Y = 0.75412
_RIBBON_Y = 0.958
LANTERN_PIVOTS = {
    side: (
        float(np.interp(-1.61588, _HULL_X, _FITTED_X)),
        sign * (0.71 * _EYE_Y + _BRACKET_EXTENSION),
        float(np.interp(1.0044, _HULL_Z, _FITTED_Z)),
    )
    for side, sign in (("Left", -1), ("Right", 1))
}
RIBBON_PIVOTS = {
    side: (x, np.copysign(0.71 * _RIBBON_Y + _BRACKET_EXTENSION + _FINIAL_EXTENSION, y), z)
    for side, (x, y, z) in LANTERN_PIVOTS.items()
}
# Centers of the two brass eyes on the fork of PendantRibbon, in the
# swinging ribbon's frame. Each row is a left/right pair.
_BELL_EYES = {
    (side, end): (dx, float(np.copysign(dy, y)), dz)
    for end, (dx, dy, dz) in (
        ("rear", (-0.01682, 0.00061, -0.16720)),
        ("front", (0.01112, 0.01045, -0.16267)),
    )
    for side, (_, y, _) in RIBBON_PIVOTS.items()
}
# Give the rims a few millimeters of clearance and stagger their heights.
_FORK_OFFSETS = {"rear": (-0.008, 0.0, -0.017), "front": (0.013, 0.0, -0.006)}
BELL_PIVOTS = {key: np.add(eye, _FORK_OFFSETS[key[1]]) for key, eye in _BELL_EYES.items()}
_LANTERN_PARTS = {part + side: side for side in LANTERN_PIVOTS for part in ("Lantern", "Glass", "Wick")}
_BELL_PARTS = {"PendantRibbon", "Bells", "Bows", "Berries", *(f"Holly{i:02d}" for i in range(1, 7))}


def _fit_axis(v, src, dst):
    # Apply the corresponding inverse scale to the normal on each span.
    inv_scale = np.diff(src) / np.diff(dst)
    return np.interp(v, src, dst), inv_scale[np.searchsorted(src[1:-1], v)]


def _seat_vertices(name, vertices):
    # The seat plinth, backing and trim share meshes with parts of the hull.
    x, y, z = vertices.T
    if name in ("Seat", "SeatPearls", "Backrest", "BackPearls", "Crown"):
        return slice(None)
    if name == "BodyInterior":
        return (x > -0.70) & (x < 0.08) & (z > 0.445) & (np.abs(y) < 0.57)
    if name == "BodyTrim":
        return (x > 0.0) & (x < 0.072) & (z > 0.56)
    if name == "Hardware":
        return x > -1.0
    return slice(0)


def _fit_part(name, mesh):
    x, y, z = mesh.vertices.T
    vertices = mesh.vertices.copy()
    normals = mesh.normals.copy()
    if name in ("RunnerLeft", "RunnerRight", "Crossbar"):
        vertices[:, 0], inv_x = _fit_axis(x, _RUNNER_X, _FITTED_RUNNER_X)
        vertices[:, 1] = y * _RUNNER_WIDTH
        vertices[:, 2] = z * _RUNNER_HEIGHT
        normals[:, 1] /= _RUNNER_WIDTH
        normals[:, 2] /= _RUNNER_HEIGHT
    else:
        vertices[:, 0], inv_x = _fit_axis(x, _HULL_X, _FITTED_X)
        vertices[:, 1] = y * 0.71
        vertices[:, 2], inv_z = _fit_axis(z, _HULL_Z, _FITTED_Z)
        normals[:, 1] /= 0.71
        normals[:, 2] *= inv_z
        if name in _LANTERN_PARTS:
            # Keep the shade nearly round in plan after fitting the sleigh.
            pivot = LANTERN_PIVOTS[_LANTERN_PARTS[name]]
            vertices[:, 1] = pivot[1] + 0.56 * (y - np.copysign(_EYE_Y, pivot[1]))
            normals[:, 1] *= 0.71 / 0.56
            vertices -= pivot
        elif name.startswith("Hook"):
            stretch = np.clip((np.abs(y) - 0.671) / 0.029, 0.0, 1.0)
            vertices[:, 1] += np.sign(y) * _BRACKET_EXTENSION * stretch
            normals[(stretch > 0) & (stretch < 1), 1] *= 0.71 / (0.71 + _BRACKET_EXTENSION / 0.029)
        elif name == "Finial":
            # Only lengthen the straight shaft between the two eyes.
            stretch = np.clip((np.abs(y) - 0.825) / 0.11, 0.0, 1.0)
            vertices[:, 1] += np.sign(y) * (_BRACKET_EXTENSION + _FINIAL_EXTENSION * stretch)
            normals[(stretch > 0) & (stretch < 1), 1] *= 0.71 / (0.71 + _FINIAL_EXTENSION / 0.11)
        elif name in _BELL_PARTS:
            vertices[:, 1] += np.sign(y) * (_BRACKET_EXTENSION + _FINIAL_EXTENSION)
            if name == "PendantRibbon":
                # The fork has three rows of vertices along each cord. Keep
                # the top row in the knot and move each brass eye as a unit.
                cx, _, cz = RIBBON_PIVOTS["Left"]
                depth = cz - vertices[:, 2]
                weight = np.where(depth > 0.158, 1.0, np.where(depth > 0.150, 0.6, 0.0))
                offset = np.where((vertices[:, 0] < cx)[:, None], _FORK_OFFSETS["rear"], _FORK_OFFSETS["front"])
                vertices += weight[:, None] * offset
        # Move the backrest forward to the G1 support and leave the aft deck clear for the sack.
        seat = _seat_vertices(name, mesh.vertices)
        vertices[seat, 0] = 0.525 * x[seat] + 0.343
        inv_x[seat] = 1.0 / 0.525
    normals[:, 0] *= inv_x
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1.0e-8)
    return vertices, normals


def _split_bells(mesh, points):
    # The cups come very close at the rim. Classify whole connected pieces,
    # including the separate clappers, without cutting through a UV seam.
    faces = mesh.indices.reshape(-1, 3)
    verts, ids = np.unique(points.round(6), axis=0, return_inverse=True)
    tris = ids.ravel()[faces]
    a, b = tris.ravel(), np.roll(tris, -1, axis=1).ravel()
    edges = coo_matrix((np.ones(len(a)), (a, b)), shape=(len(verts), len(verts)))
    _, island = connected_components(edges, directed=False)
    center_x = np.bincount(island, weights=verts[:, 0]) / np.bincount(island)
    for key, eye in _BELL_EYES.items():
        side, end = key
        hook = RIBBON_PIVOTS[side]
        front = center_x[island[tris[:, 0]]] > hook[0]
        selected = faces[(points[faces[:, 0], 1] * hook[1] > 0.0) & (front == (end == "front"))]
        used, indices = np.unique(selected.ravel(), return_inverse=True)
        yield key, points[used] - hook - eye, used, indices


@cache
def bell_hulls():
    # Read only the bell mesh for headless simulation. Keep the same local
    # origin for the rendered cup, its contact hull and its ball joint.
    stage = Usd.Stage.Open(str(SLED_PATH))
    mesh = newton.usd.get_mesh(
        stage.GetPrimAtPath("/World/Sled/visual/Bells"),
        load_normals=True,
        compute_inertia=False,
        load_visual_materials=False,
    )
    points, _ = _fit_part("Bells", mesh)
    hulls = {}
    for key, vertices, _, indices in _split_bells(mesh, points):
        # Keep the cup and clapper's mass properties when closing the bell
        # mouth for contact. Filling the cup would move its center of mass.
        cup = newton.Mesh(vertices, indices, maxhullvert=len(vertices))
        hulls[key] = cup.compute_convex_hull()
    return hulls


def _load_visuals(path):
    stage = Usd.Stage.Open(str(path))
    # GL accepts scalar roughness and metallic values per instance. Keep the base color maps intact.
    stage.SetEditTarget(stage.GetSessionLayer())
    for material in stage.GetPrimAtPath("/World/Looks").GetChildren():
        if not material.IsA(UsdShade.Material):
            continue
        shader = UsdShade.Material(material).ComputeSurfaceSource()[0]
        if not shader:
            continue
        for name in ("roughness", "metallic"):
            param = shader.GetInput(name)
            if param and param.HasConnectedSource():
                texture = param.GetConnectedSource()[0].GetInput("file").Get().resolvedPath
                with Image.open(texture) as image:
                    value = ImageStat.Stat(image).mean[0] / 255.0
                param.DisconnectSource()
                param.Set(value)

    # A separate builder resolves the USD material subsets without importing any bodies into the solver.
    parts = newton.ModelBuilder()
    root = f"/World/{path.stem}/visual"
    parts.add_usd(stage, root_path=root, load_sites=False, load_cameras=False)
    return root, parts


def _instance(source, color, roughness, metallic):
    material = wp.vec4(roughness, metallic, 0.0, float(source.texture is not None))
    return source, wp.array([color], dtype=wp.vec3), wp.array([material], dtype=wp.vec4)


@cache
def _gift_bounds(path):
    # The supplied collision meshes share the visual's local frame. Include
    # the ribbon wrapped around the lid but leave the bow free of contacts.
    stage = Usd.Stage.Open(str(path))
    collision = stage.GetPrimAtPath(f"/World/{path.stem}/collision")
    points = np.vstack(
        [
            np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
            for prim in collision.GetChildren()
            if prim.GetName() in ("Body", "Lid", "RibbonX", "RibbonY")
        ]
    )
    low, high = points.min(axis=0), points.max(axis=0)
    return (low + high) * 0.5, high - low


def gift_size(path, width, fallback):
    """Size the contact box with the same uniform scale as the wrapped parcel."""
    if not path.is_file():
        return width * np.asarray(fallback)
    _, size = _gift_bounds(path)
    return size * (width / size[0])


def load_gift(path, dims):
    _, parts = _load_visuals(path)
    center, size = _gift_bounds(path)
    scale = dims[0] / size[0]
    result = []
    for mesh, color in zip(parts.shape_source, parts.shape_color, strict=True):
        source = newton.Mesh(
            (mesh.vertices - center) * scale,
            mesh.indices,
            normals=mesh.normals,
            uvs=mesh.uvs,
            texture=mesh.texture,
            compute_inertia=False,
        )
        result.append(_instance(source, color, mesh.roughness, mesh.metallic))
    return result


def load_sled():
    root, parts = _load_visuals(SLED_PATH)
    batches = defaultdict(list)
    for label, mesh, color in zip(parts.shape_label, parts.shape_source, parts.shape_color, strict=True):
        part = label.removeprefix(f"{root}/").partition("/")[0]
        material = mesh.texture, tuple(color), mesh.roughness, mesh.metallic
        points, normals = _fit_part(part, mesh)
        if part == "Bells":
            for (side, end), vertices, ids, indices in _split_bells(mesh, points):
                uvs = mesh.uvs[ids] if mesh.texture else None
                batches[f"bell_{side}_{end}", material].append((vertices, normals[ids], indices, uvs))
        elif part in _BELL_PARTS:
            # Each bow, its foliage and the forked ribbon move together.
            faces = mesh.indices.reshape(-1, 3)
            for side, pivot in RIBBON_PIVOTS.items():
                selected = faces[points[faces[:, 0], 1] * pivot[1] > 0.0]
                ids, indices = np.unique(selected.ravel(), return_inverse=True)
                uvs = mesh.uvs[ids] if mesh.texture else None
                batches[f"ribbon_{side}", material].append((points[ids] - pivot, normals[ids], indices, uvs))
        else:
            body = f"lantern_{_LANTERN_PARTS[part]}" if part in _LANTERN_PARTS else "sled"
            batches[body, material].append((points, normals, mesh.indices, mesh.uvs))

    # Combine materials only within a single rigid body.
    result = defaultdict(list)
    for (body, (texture, color, roughness, metallic)), items in batches.items():
        vertices, normals, faces, uvs = zip(*items, strict=True)
        offsets = np.cumsum([0, *(len(v) for v in vertices[:-1])])
        source = newton.Mesh(
            np.concatenate(vertices),
            np.concatenate([indices + offset for indices, offset in zip(faces, offsets, strict=True)]),
            normals=np.concatenate(normals),
            uvs=np.concatenate(uvs) if texture else None,
            texture=texture,
            compute_inertia=False,
        )
        result[body].append(_instance(source, color, roughness, metallic))
    return result


def tow_points(anchors):
    # Four traces on the forward crossbar and two reins on the brass fittings above the rolled dash.
    points = anchors[[0, 1, 2, 3, 2, 3]]
    points[:4, 0] = np.interp(1.578, _RUNNER_X, _FITTED_RUNNER_X)
    points[:4, 2] = 0.709 * _RUNNER_HEIGHT
    points[2:4, 1] = (0.58 * _RUNNER_WIDTH, -0.58 * _RUNNER_WIDTH)
    points[4:, 0] = np.interp(1.143, _HULL_X, _FITTED_X)
    points[4:, 1] = (0.395, -0.395)
    points[4:, 2] = np.interp(1.219, _HULL_Z, _FITTED_Z) + 0.03
    return points
