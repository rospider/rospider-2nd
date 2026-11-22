"""Straight flights of stairs that differ from tile to tile (docs/design/scratch-plan.md 9.7).

Why (user, 11/22): the pyramid stairs of Rsp-ScratchHouse-v1 are the same in every tile - equal
risers, equal treads, the first riser always 0.35 m from the start - so a policy can count steps
instead of reacting, and it climbed them even without the map. Real stairs differ from one
another and are not built exactly.

One tile, along +x (the commanded direction), across the whole width:

    flat approach | n steps up | landing | n steps down | flat

  n            steps[0]..steps[1], drawn per tile
  riser        nominal = riser_range[0] + difficulty x (riser_range[1] - riser_range[0]),
               each step x (1 +- riser_jitter)
  tread        nominal drawn per tile from tread_range, each step +- tread_jitter [m]
  approach     flat distance from the start to the first riser, drawn from approach
  landing      length drawn from landing

start = "bottom": the robot starts on the approach and climbs (then walks down the far side).
start = "top":    it starts on the landing, `approach` m before the first riser down.
The far side has the same number of steps but its own risers and treads, so going down is not
the mirror image of going up. Both ends of
the tile are at height 0: walking off the tile does not end at a cliff.

Not modelled: nosing (a tread that overhangs its riser), open risers, side walls, a flight that
is not square to the heading (the start heading is drawn from +-0.3 rad instead).

variant = None: every tile is drawn from numpy's global generator (training).
variant = k:    the draws depend on k alone, and `profile(cfg)` returns the same geometry again,
                so an evaluation knows where the landing is (eval_terrain.py --kind flight_*).
"""
from __future__ import annotations

from dataclasses import MISSING

import numpy as np
import trimesh
from isaaclab.terrains import SubTerrainBaseCfg
from isaaclab.utils import configclass


def profile(cfg, difficulty: float | None = None) -> dict:
    """Segments [(x0, x1, height)] of the tile and where things are.
    Returns: segments, origin (x, z), top (x0, x1 of the landing), height (of the landing),
    goal = x distance from the origin to the end of the flight the robot starts in front of."""
    d = cfg.difficulty if difficulty is None else difficulty
    rng = np.random.default_rng(1000 + cfg.variant) if cfg.variant is not None else np.random.default_rng(
        np.random.randint(0, 2**31 - 1))
    riser = cfg.riser_range[0] + d * (cfg.riser_range[1] - cfg.riser_range[0])
    u = lambda lo_hi: float(rng.uniform(lo_hi[0], lo_hi[1]))  # noqa: E731

    def flight(n=None):
        drawn = int(rng.integers(cfg.steps[0], cfg.steps[1] + 1))   # always drawn: the up flight of a variant stays the same
        n = drawn if n is None else n
        t0 = u(cfg.tread_range)
        treads = np.clip(t0 + rng.uniform(-cfg.tread_jitter, cfg.tread_jitter, n), 0.20, None)
        risers = riser * (1.0 + rng.uniform(-cfg.riser_jitter, cfg.riser_jitter, n))
        return treads, risers

    approach, landing = u(cfg.approach), u(cfg.landing)
    up_t, up_r = flight()
    # the far side has as many steps as the near side. Until 11/22 17:20 it drew its own number, and
    # the scaling below then made risers of up to 0.30 m on a nominal 0.18 m flight (6 steps up, 4 down).
    dn_t, dn_r = flight(len(up_r))
    top = float(up_r.sum())
    dn_r = dn_r * top / dn_r.sum()            # the far side comes back down to 0
    margin = 0.5
    # the up flight: riser i stands at x_i, the tread behind it is up_t[i] long (the last one is the landing)
    segs, x = [], margin + approach
    x_first = x
    h = 0.0
    for i in range(len(up_r)):
        h += up_r[i]
        length = up_t[i] if i < len(up_r) - 1 else landing
        segs.append((x, x + length, h))
        x += length
    top_x0, top_x1 = segs[-1][0], segs[-1][1]
    for i in range(len(dn_r) - 1):
        h -= dn_r[i]
        segs.append((x, x + dn_t[i], h))
        x += dn_t[i]
    x_last = x                                 # the last riser down, to height 0
    if x_last > cfg.size[0] - 0.3:
        raise ValueError(f"flight of {x_last:.2f} m does not fit a tile of {cfg.size[0]} m")
    if cfg.start == "bottom":
        ox, oz, goal = margin, 0.0, top_x0 - margin
    else:
        ox = min(top_x1 - approach, top_x1 - 0.25)
        ox = max(ox, top_x0 + 0.25)
        oz, goal = top, x_last - ox
    return {"segments": segs, "origin": (ox, oz), "top": (top_x0, top_x1), "height": top, "goal": goal,
            "first": x_first, "last": x_last, "risers_up": up_r, "risers_down": dn_r}


def flight_terrain(difficulty: float, cfg: "FlightStairsCfg"):
    p = profile(cfg, difficulty)
    sx, sy = cfg.size
    box = lambda x0, x1, z0, z1: trimesh.creation.box(  # noqa: E731
        (x1 - x0, sy, z1 - z0), trimesh.transformations.translation_matrix(((x0 + x1) / 2, sy / 2, (z0 + z1) / 2)))
    meshes = [box(0.0, sx, -0.5, 0.0)]
    meshes += [box(x0, x1, -0.5, h) for x0, x1, h in p["segments"] if h > 1e-4]
    return meshes, np.array([p["origin"][0], sy / 2, p["origin"][1]])


@configclass
class FlightStairsCfg(SubTerrainBaseCfg):
    function = flight_terrain
    riser_range: tuple[float, float] = MISSING
    tread_range: tuple[float, float] = (0.25, 0.31)
    riser_jitter: float = 0.10
    tread_jitter: float = 0.015
    steps: tuple[int, int] = (4, 6)
    approach: tuple[float, float] = (0.30, 0.80)
    landing: tuple[float, float] = (0.70, 1.00)
    start: str = "bottom"
    variant: int | None = None
