"""Extracting a character's 2D trajectory from a video clip.

The character is followed with the CSRT tracker from OpenCV, starting from
a box drawn on the first frame. Camera motion (pan, tilt, zoom) is estimated
from the background and removed, so the trajectory is expressed in the
coordinates of the scene, not of the screen:

  * in every frame, corner features are taken outside the character's box;
  * they are followed into the next frame with optical flow (Lucas-Kanade);
  * a similarity transform (translation, rotation, scale) is fitted with
    RANSAC; composing these transforms gives the camera motion;
  * the character's centre is mapped back into the first frame.

The result is normalised by the height of the first box, so positions are
measured in "character heights" (y pointing up).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Track:
    fps: float
    pos: np.ndarray          # (T, 2), scene coordinates, character heights, y up
    size: np.ndarray         # (T, 2), box width and height in the same units
    ok: np.ndarray           # (T,), False where the tracker lost the character
    camera_motion: float     # mean camera displacement per frame (pixels)


def _camera_step(prev, cur, box, max_corners=400):
    """Similarity transform (3x3) that maps frame `prev` onto frame `cur`,
    estimated from the background only."""
    mask = np.full(prev.shape, 255, np.uint8)
    x, y, w, h = [int(v) for v in box]
    pad = int(0.15 * max(w, h))
    mask[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad] = 0
    p0 = cv2.goodFeaturesToTrack(prev, max_corners, 0.01, 8, mask=mask)
    if p0 is None or len(p0) < 12:
        return np.eye(3)
    p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, cur, p0, None, winSize=(21, 21), maxLevel=3)
    good = st.ravel() == 1
    if good.sum() < 12:
        return np.eye(3)
    A, _ = cv2.estimateAffinePartial2D(p0[good], p1[good], method=cv2.RANSAC,
                                       ransacReprojThreshold=2.0)
    if A is None:
        return np.eye(3)
    return np.vstack([A, [0, 0, 1]])


def track_clip(path: str, start_s: float, end_s: float, init_box=None,
               compensate_camera: bool = True) -> Track:
    """Follow one character between start_s and end_s. If init_box is None a
    window opens on the first frame and the box is drawn with the mouse
    (Enter to confirm)."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    cap.set(cv2.CAP_PROP_POS_MSEC, start_s * 1000.0)
    ok, frame = cap.read()
    if not ok:
        raise ValueError(f"cannot read {path} at {start_s}s")
    if init_box is None:
        init_box = cv2.selectROI("Deseneaza un dreptunghi in jurul personajului, apoi Enter",
                                 frame, showCrosshair=True)
        cv2.destroyAllWindows()
    box = tuple(float(v) for v in init_box)
    if box[2] <= 0 or box[3] <= 0:
        raise ValueError("empty box")

    tracker = cv2.TrackerCSRT_create()
    tracker.init(frame, tuple(int(v) for v in box))
    prev = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    C = np.eye(3)                                   # camera: frame 0 -> frame t
    centres, sizes, oks, cam = [], [], [], []
    n = int(round((end_s - start_s) * fps))
    for t in range(n + 1):
        if t > 0:
            ok, frame = cap.read()
            if not ok:
                break
            cur = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if compensate_camera:
                S = _camera_step(prev, cur, box)
                C = S @ C
                cam.append(np.hypot(S[0, 2], S[1, 2]))
            found, b = tracker.update(frame)
            if found:
                box = tuple(float(v) for v in b)
            oks.append(bool(found))
            prev = cur
        else:
            oks.append(True)
        cx, cy = box[0] + box[2] / 2, box[1] + box[3] / 2
        Cinv = np.linalg.inv(C)
        q = Cinv @ np.array([cx, cy, 1.0])
        scale = np.sqrt(abs(np.linalg.det(Cinv[:2, :2])))
        centres.append(q[:2] / q[2])
        sizes.append((box[2] * scale, box[3] * scale))
    cap.release()

    centres = np.array(centres)
    sizes = np.array(sizes)
    h0 = sizes[0, 1]
    pos = (centres - centres[0]) / h0
    pos[:, 1] *= -1                                  # y up
    return Track(fps=fps, pos=pos, size=sizes / h0, ok=np.array(oks),
                 camera_motion=float(np.mean(cam)) if cam else 0.0)
