"""Objective metrics for five principles of animation (research code).

Modules
-------
animation  - data model of a 2D animation (positions, shape scales, appendage)
generator  - procedural generation of the controlled stimuli
metrics    - the five principle metrics (squash and stretch, anticipation,
             slow in / slow out, follow-through, arcs)
baselines  - comparison metrics: jerk and AnimationBench-style scores
methods    - re-implementations of Chenney et al. (2002) and Wang et al. (2006)
"""

from .animation import Animation
from .metrics import analyze, anticipation, arcs, follow_through, slow_in_out, squash_stretch

__all__ = ["Animation", "analyze", "squash_stretch", "anticipation", "slow_in_out",
           "follow_through", "arcs"]
