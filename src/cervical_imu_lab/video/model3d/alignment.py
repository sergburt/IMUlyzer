"""Planar CAD projection shared by alignment preview and frozen sidecar poses.

Projection axes are CAD-native, never the movable renderer camera. Positive
depth points away from the acquisition camera and cannot affect an orthographic
contour. All model dimensions remain in CAD millimetres.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from .assets import HolderMesh


def projection_rotation(plane: str) -> np.ndarray:
    """Map CAD-native coordinates to right-handed projection X/Y/depth."""
    rotations = {
        "XY": ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
        "XZ": ((1, 0, 0), (0, 0, 1), (0, -1, 0)),
        "YZ": ((0, 1, 0), (0, 0, 1), (1, 0, 0)),
    }
    if plane not in rotations:
        raise ValueError("projection plane must be XY, XZ or YZ")
    return np.asarray(rotations[plane], dtype=float)


def planar_alignment_matrix(
    center_xy: Any,
    mapped_edge_xy: Any,
    sensor_center_mm: Any,
    configuration: Any,
    px_per_mm: float,
) -> np.ndarray:
    """Rigid planar orientation and shared scale; never fit a local edge length."""
    center = np.asarray(center_xy, dtype=float)
    observed = np.asarray(mapped_edge_xy, dtype=float)
    sensor = np.asarray(sensor_center_mm, dtype=float)
    if center.shape != (2,) or observed.shape != (2, 2) or sensor.shape != (3,):
        raise ValueError("alignment requires a centre, two mapped endpoints and CAD centre landmark")
    if not all(np.isfinite(v).all() for v in (center, observed, sensor)):
        raise ValueError("alignment geometry must be finite")
    if not np.isfinite(px_per_mm) or px_per_mm <= 0:
        raise ValueError("alignment requires a positive common metric scale")
    projected = projection_rotation(configuration.projection_plane)
    cad_edge = np.asarray(configuration.mapped_model_edge_mm, dtype=float)
    cad_direction = (projected @ (cad_edge[1] - cad_edge[0]))[:2]
    direction = observed[1] - observed[0]
    if min(np.linalg.norm(direction), np.linalg.norm(cad_direction)) <= 1e-9:
        raise ValueError("alignment edge direction is degenerate")
    angle = np.arctan2(direction[1], direction[0]) - np.arctan2(cad_direction[1], cad_direction[0])
    # Acquisition pixels have y down, so positive rotation is clockwise.
    angle += np.deg2rad(configuration.rotation_offset_deg)
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.asarray(((c, -s, 0), (s, c, 0), (0, 0, 1))) @ projected
    matrix = np.eye(4, dtype=float)
    matrix[:3, :3] = px_per_mm * rotation
    image_anchor = observed.mean(axis=0) if configuration.model_snap_point == "edges" else center
    cad_anchor = cad_edge.mean(axis=0) if configuration.model_snap_point == "edges" else sensor
    matrix[:3, 3] = (
        np.asarray((*image_anchor, configuration.forward_back_offset_mm * px_per_mm))
        - matrix[:3, :3] @ cad_anchor
    )
    return matrix


def projected_mesh_edges(mesh: HolderMesh, plane: str) -> np.ndarray:
    """CAD-native feature-edge endpoints, omitting coplanar triangle diagonals."""
    vertices = mesh.vertices_mm
    triangles = vertices[mesh.faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    norms = np.linalg.norm(normals, axis=1)
    normals /= np.maximum(norms[:, None], 1e-15)
    adjacency: dict[tuple[int, int], list[int]] = {}
    for face_index, face in enumerate(mesh.faces):
        for a, b in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
            adjacency.setdefault(tuple(sorted((int(a), int(b)))), []).append(face_index)
    projection = projection_rotation(plane)
    result = []
    for indices, faces in sorted(adjacency.items()):
        if len(faces) == 2 and abs(float(normals[faces[0]] @ normals[faces[1]])) > 1 - 1e-7:
            continue
        edge = vertices[list(indices)]
        if np.linalg.norm((projection @ (edge[1] - edge[0]))[:2]) > 1e-9:
            result.append(edge)
    return np.asarray(result, dtype=float).reshape(-1, 2, 3)


def projected_mesh_contours(
    mesh: HolderMesh,
    plane: str,
    model_matrix: Any | None = None,
    *,
    raster_pixels_per_mm: float = 8.0,
) -> tuple[np.ndarray, ...]:
    """Projected triangle-union silhouette, including holes, not a convex hull.

    Returns closed contours in projected millimetres, or image pixels when a
    model matrix is supplied. Rasterization is only for the display outline.
    """
    rotation = projection_rotation(plane)
    projected = (rotation @ mesh.vertices_mm.T).T[:, :2]
    density = float(raster_pixels_per_mm)
    if not np.isfinite(density) or density <= 0:
        raise ValueError("contour resolution must be positive")
    lower = np.floor(projected.min(axis=0) * density - 2)
    upper = np.ceil(projected.max(axis=0) * density + 2)
    size = (upper - lower + 1).astype(int)
    if int(size[0]) * int(size[1]) > 32_000_000:
        raise ValueError("projected contour exceeds safety limit")
    mask = np.zeros((size[1], size[0]), dtype=np.uint8)
    points = np.rint(projected * density - lower).astype(np.int32)
    for face in mesh.faces:
        cv2.fillConvexPoly(mask, points[face], 1)
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    output = []
    for contour in contours:
        xy = (contour.reshape(-1, 2) + lower) / density
        if len(xy) < 3:
            continue
        if model_matrix is not None:
            matrix = np.asarray(model_matrix, dtype=float)
            linear = matrix[:2, :3] @ rotation.T
            xy = xy @ linear[:, :2].T + matrix[:2, 3]
        output.append(np.vstack((xy, xy[:1])))
    return tuple(output)


def projected_mesh_contour_segments(
    mesh: HolderMesh, plane: str, model_matrix: Any | None = None
) -> np.ndarray:
    contours = projected_mesh_contours(mesh, plane, model_matrix)
    if not contours:
        return np.empty((0, 2, 2), dtype=float)
    return np.concatenate([np.stack((c[:-1], c[1:]), axis=1) for c in contours])
