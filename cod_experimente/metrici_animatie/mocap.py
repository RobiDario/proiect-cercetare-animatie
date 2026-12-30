"""Reading motion capture data (BVH) and turning it into 2D animations.

The CMU Motion Capture Database is used in the BVH conversion of B. Hahne
(one T-pose frame first, 120 fps, Y axis pointing up). Only what the
experiments need is implemented: parsing the skeleton, forward kinematics
for a few joints, resampling and projection of a 3D trajectory onto the
plane in which it moves.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np


@dataclass
class Joint:
    name: str
    parent: int
    offset: np.ndarray
    channels: List[str]


def read_bvh(path: str | Path):
    """Return (joints, motion, frame_time). motion has one row per frame."""
    tokens = Path(path).read_text().split()
    joints: List[Joint] = []
    stack: List[int] = []
    i = 0
    last = -1
    while tokens[i] != "MOTION":
        tok = tokens[i]
        if tok in ("ROOT", "JOINT"):
            joints.append(Joint(tokens[i + 1], stack[-1] if stack else -1, np.zeros(3), []))
            last = len(joints) - 1
            i += 2
        elif tok == "End":                       # End Site: skip its block
            depth = 0
            while True:
                i += 1
                if tokens[i] == "{":
                    depth += 1
                elif tokens[i] == "}":
                    depth -= 1
                    if depth == 0:
                        break
            i += 1
        elif tok == "{":
            stack.append(last)
            i += 1
        elif tok == "}":
            stack.pop()
            i += 1
        elif tok == "OFFSET":
            joints[last].offset = np.array([float(t) for t in tokens[i + 1:i + 4]])
            i += 4
        elif tok == "CHANNELS":
            n = int(tokens[i + 1])
            joints[last].channels = tokens[i + 2:i + 2 + n]
            i += 2 + n
        else:
            i += 1
    n_frames = int(tokens[i + 2])
    frame_time = float(tokens[i + 5])
    n_ch = sum(len(j.channels) for j in joints)
    data = np.array(tokens[i + 6:i + 6 + n_frames * n_ch], dtype=float).reshape(n_frames, n_ch)
    return joints, data, frame_time


def _rot(axis: str, deg: np.ndarray) -> np.ndarray:
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    o, z = np.ones_like(a), np.zeros_like(a)
    if axis == "X":
        m = [[o, z, z], [z, c, -s], [z, s, c]]
    elif axis == "Y":
        m = [[c, z, s], [z, o, z], [-s, z, c]]
    else:
        m = [[c, -s, z], [s, c, z], [z, z, o]]
    return np.moveaxis(np.array(m), [0, 1], [-2, -1])          # (T, 3, 3)


def joint_positions(joints: List[Joint], data: np.ndarray, names: List[str]) -> Dict[str, np.ndarray]:
    """World positions (T, 3) of the requested joints (forward kinematics)."""
    T = len(data)
    idx = {j.name: k for k, j in enumerate(joints)}
    need = set()
    for n in names:
        k = idx[n]
        while k >= 0:
            need.add(k)
            k = joints[k].parent
    R = [None] * len(joints)
    P = [None] * len(joints)
    col = 0
    for k, j in enumerate(joints):
        ch = data[:, col:col + len(j.channels)]
        col += len(j.channels)
        if k not in need:
            continue
        rot = np.broadcast_to(np.eye(3), (T, 3, 3)).copy()
        trans = np.zeros((T, 3))
        for c, name in enumerate(j.channels):
            if name.endswith("rotation"):
                rot = rot @ _rot(name[0], ch[:, c])
            else:
                trans[:, "XYZ".index(name[0])] = ch[:, c]
        if j.parent < 0:
            P[k] = trans + j.offset
            R[k] = rot
        else:
            P[k] = P[j.parent] + np.einsum("tij,j->ti", R[j.parent], j.offset)
            R[k] = R[j.parent] @ rot
    return {n: P[idx[n]] for n in names}


def load_joints(path: str | Path, names: List[str], fps: float = 30.0):
    """Positions of the joints resampled to `fps` (the T-pose frame is dropped)."""
    joints, data, ft = read_bvh(path)
    data = data[1:]
    pos = joint_positions(joints, data, names)
    t_src = np.arange(len(data)) * ft
    t_new = np.arange(0, t_src[-1], 1.0 / fps)
    return {n: np.stack([np.interp(t_new, t_src, p[:, d]) for d in range(3)], 1)
            for n, p in pos.items()}


# --------------------------------------------------------------- projections
def to_vertical_plane(p3: np.ndarray) -> np.ndarray:
    """Project onto the vertical plane containing the main horizontal motion:
    x = displacement along that horizontal direction, y = height."""
    h = p3[:, [0, 2]] - p3[0, [0, 2]]
    if np.linalg.norm(h[-1]) > 1e-6:
        d = h[-1] / np.linalg.norm(h[-1])
    else:
        d = np.array([1.0, 0.0])
    return np.stack([h @ d, p3[:, 1]], 1)


def to_best_plane(p3: np.ndarray) -> np.ndarray:
    """Project onto the plane that best fits the trajectory (PCA), keeping
    the first axis along the start-to-end chord."""
    q = p3 - p3.mean(0)
    _, _, vt = np.linalg.svd(q, full_matrices=False)
    n = vt[2]                                        # normal of the plane
    c = p3[-1] - p3[0]
    c = c - (c @ n) * n
    if np.linalg.norm(c) < 1e-9:
        e1 = vt[0]
    else:
        e1 = c / np.linalg.norm(c)
    e2 = np.cross(n, e1)
    return np.stack([(p3 - p3[0]) @ e1, (p3 - p3[0]) @ e2], 1)
