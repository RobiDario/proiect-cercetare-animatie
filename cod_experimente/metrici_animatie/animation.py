"""Data model for a 2D animation.

An animation is a sequence of T frames sampled at `fps` frames per second.
For every frame t we store:

* ``pos[t]``     - centre of the main object, (x, y), y pointing up;
* ``theta[t]``   - orientation (radians) of the object's main axis;
* ``s_par[t]``   - scale along the main axis   (1 = rest shape);
* ``s_perp[t]``  - scale perpendicular to it   (1 = rest shape);
* ``chain[t]``   - optional (K, 2) points of a free appendage (tail, antenna),
                   attached at chain[t, 0].

The area of the (elliptic) object relative to its rest shape is
``s_par * s_perp``, which is what squash and stretch must keep close to 1.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np


@dataclass
class Animation:
    pos: np.ndarray
    fps: float = 30.0
    theta: Optional[np.ndarray] = None
    s_par: Optional[np.ndarray] = None
    s_perp: Optional[np.ndarray] = None
    chain: Optional[np.ndarray] = None
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.pos = np.asarray(self.pos, dtype=float)
        if self.pos.ndim != 2 or self.pos.shape[1] != 2:
            raise ValueError("pos must have shape (T, 2)")
        T = len(self.pos)
        if T < 3:
            raise ValueError("an animation needs at least 3 frames")
        self.theta = np.zeros(T) if self.theta is None else np.asarray(self.theta, float)
        self.s_par = np.ones(T) if self.s_par is None else np.asarray(self.s_par, float)
        self.s_perp = np.ones(T) if self.s_perp is None else np.asarray(self.s_perp, float)
        if self.chain is not None:
            self.chain = np.asarray(self.chain, dtype=float)
        for name in ("theta", "s_par", "s_perp"):
            if len(getattr(self, name)) != T:
                raise ValueError(f"{name} must have length T={T}")

    # ------------------------------------------------------------------ basics
    @property
    def n_frames(self) -> int:
        return len(self.pos)

    @property
    def dt(self) -> float:
        return 1.0 / self.fps

    def velocity(self, points: Optional[np.ndarray] = None) -> np.ndarray:
        """Central-difference velocity (units per second)."""
        p = self.pos if points is None else points
        return np.gradient(p, self.dt, axis=0)

    def acceleration(self) -> np.ndarray:
        return np.gradient(self.velocity(), self.dt, axis=0)

    def speed(self) -> np.ndarray:
        return np.linalg.norm(self.velocity(), axis=1)

    def area_ratio(self) -> np.ndarray:
        return self.s_par * self.s_perp

    def axis(self) -> np.ndarray:
        return np.stack([np.cos(self.theta), np.sin(self.theta)], axis=1)

    # ---------------------------------------------------------------- file I/O
    def to_dict(self) -> dict:
        d = {
            "fps": self.fps,
            "pos": self.pos.tolist(),
            "theta": self.theta.tolist(),
            "s_par": self.s_par.tolist(),
            "s_perp": self.s_perp.tolist(),
            "meta": self.meta,
        }
        if self.chain is not None:
            d["chain"] = self.chain.tolist()
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Animation":
        return cls(
            pos=np.array(d["pos"]),
            fps=d.get("fps", 30.0),
            theta=np.array(d["theta"]) if "theta" in d else None,
            s_par=np.array(d["s_par"]) if "s_par" in d else None,
            s_perp=np.array(d["s_perp"]) if "s_perp" in d else None,
            chain=np.array(d["chain"]) if "chain" in d else None,
            meta=d.get("meta", {}),
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict()))

    @classmethod
    def load(cls, path: str | Path) -> "Animation":
        return cls.from_dict(json.loads(Path(path).read_text()))
