"""Pinhole model of a MuJoCo camera, for the upright image (raw OpenGL render flipped vertically).

MuJoCo cameras look along their local -z with +y up. Pixel u grows to the right, v downwards.
Only camera parameters are used (a calibrated camera), never object poses.
"""
from __future__ import annotations

import numpy as np


def camera_params(sim, name: str, size: int) -> dict:
    cid = sim.model.camera_name2id(name)
    fovy = float(sim.model.cam_fovy[cid])
    f = 0.5 * size / np.tan(np.deg2rad(fovy) / 2)
    return {
        "pos": sim.data.cam_xpos[cid].tolist(),
        "rot": sim.data.cam_xmat[cid].reshape(3, 3).tolist(),  # camera axes as columns, world frame
        "f": f,
        "size": size,
    }


def _centre(cam):
    """Principal point; a crop (see crop_params) moves it away from the image centre."""
    return cam.get("cx", cam["size"] / 2), cam.get("cy", cam["size"] / 2)


def crop_params(cam: dict, x0: int, y0: int, w: int, h: int) -> dict:
    cx, cy = _centre(cam)
    return {**cam, "cx": cx - x0, "cy": cy - y0, "w": w, "h": h}


def project(cam: dict, p_world) -> np.ndarray:
    """World point(s) -> (u, v) pixels in the upright image."""
    R, t = np.asarray(cam["rot"]), np.asarray(cam["pos"])
    pc = (np.atleast_2d(p_world) - t) @ R  # camera frame
    cx, cy = _centre(cam)
    u = cx + cam["f"] * pc[:, 0] / -pc[:, 2]
    v = cy - cam["f"] * pc[:, 1] / -pc[:, 2]
    return np.stack([u, v], 1)


def backproject_to_plane(cam: dict, uv, z: float) -> np.ndarray:
    """Pixel(s) -> world point(s) where the viewing ray meets the horizontal plane at height z."""
    R, t = np.asarray(cam["rot"]), np.asarray(cam["pos"])
    uv = np.atleast_2d(uv).astype(float)
    cx, cy = _centre(cam)
    d_cam = np.stack([(uv[:, 0] - cx) / cam["f"], -(uv[:, 1] - cy) / cam["f"], -np.ones(len(uv))], 1)
    d = d_cam @ R.T  # world directions
    s = (z - t[2]) / d[:, 2]
    return t + s[:, None] * d


def locate_from_bbox(cam: dict, box, floor_z: float = 0.0) -> dict:
    """Object on the floor, seen in an upright image box [x1, y1, x2, y2] (pixels).

    The bottom edge of the box is the object's foot (on the floor plane), the top edge its top.
    Height: the top-centre ray's height above the foot point, where that ray passes closest to the
    vertical line through the foot. Centre: the box-centre ray at half that height.
    """
    x1, y1, x2, y2 = map(float, box)
    uc = (x1 + x2) / 2
    foot = backproject_to_plane(cam, [uc, y2], floor_z)[0]
    R, t = np.asarray(cam["rot"]), np.asarray(cam["pos"])
    cx, cy = _centre(cam)
    d = np.array([(uc - cx) / cam["f"], -(y1 - cy) / cam["f"], -1.0]) @ R.T
    # point t + s d closest (in xy) to the foot's vertical line
    s = float(np.dot(foot[:2] - t[:2], d[:2]) / np.dot(d[:2], d[:2]))
    h = max(float(t[2] + s * d[2] - floor_z), 0.01)
    centre = backproject_to_plane(cam, [uc, (y1 + y2) / 2], floor_z + h / 2)[0]
    return {"xy": centre[:2].tolist(), "foot_xy": foot[:2].tolist(), "height": h}


def locate_box_model(cam: dict, box, floor_z: float = 0.0) -> dict:
    """Like locate_from_bbox, but treats the object as a block as deep as it is wide.

    The box's bottom edge is the object's near bottom edge, so the centre lies half a depth further
    along the horizontal viewing direction; the box's top edge is the far top edge, which gives the
    height. Width comes from the bottom corners on the floor; depth = width is the only assumption.
    """
    x1, y1, x2, y2 = map(float, box)
    uc = (x1 + x2) / 2
    near = backproject_to_plane(cam, [uc, y2], floor_z)[0]
    left, right = backproject_to_plane(cam, [[x1, y2], [x2, y2]], floor_z)
    width = float(np.linalg.norm(left[:2] - right[:2]))
    t = np.asarray(cam["pos"])
    view = near[:2] - t[:2]
    view /= np.linalg.norm(view)
    centre = near[:2] + view * width / 2
    far = near[:2] + view * width
    R = np.asarray(cam["rot"])
    cx, cy = _centre(cam)
    d = np.array([(uc - cx) / cam["f"], -(y1 - cy) / cam["f"], -1.0]) @ R.T
    s = float(np.dot(far - t[:2], d[:2]) / np.dot(d[:2], d[:2]))
    h = max(float(t[2] + s * d[2] - floor_z), 0.01)
    return {"xy": centre.tolist(), "near_xy": near[:2].tolist(), "height": h, "width": width}
