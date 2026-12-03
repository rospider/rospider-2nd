"""A walled room with obstacles and a 2D lidar, for trying SLAM and navigation in the simulator.

Not a training task: `apply_room(cfg)` changes a flat Play configuration (one robot) so that the
ground is one mesh holding the floor, the walls and the obstacles, and adds a ray caster in the
place of the lidar. Isaac Lab's ray caster hits one static mesh only, which is why the walls are
part of the ground mesh and not separate objects.

Lidar (docs/design/sensors.md 5, LD19): at base_link + (0.1016, 0.0002, 0.0352) m, one layer,
450 beams over 360 deg, 12 m. The beams turn with the body (roll and pitch included), as on the
robot, so that the scan levelling (rsp_scan_level) has something to do. Not modelled: the 0.1 s
the real lidar takes for one turn (every beam here is taken at the same instant), range noise
(added by the recorder), beams lost on dark or shiny surfaces.
"""
from __future__ import annotations

import os

import numpy as np
import trimesh
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.terrains.sub_terrain_cfg import SubTerrainBaseCfg
from isaaclab.terrains.terrain_generator_cfg import TerrainGeneratorCfg
from isaaclab.terrains.trimesh.utils import make_plane
from isaaclab.utils import configclass

ROOM = (5.0, 4.0)          # inside size [m], x by y
WALL_H, WALL_T = 0.40, 0.10
START = (0.8, 0.8)         # in room coordinates (a corner of the inside is 0, 0)
# boxes inside the room: centre x, centre y, size x, size y [m] (room coordinates)
BOXES = [(2.5, 1.5, 0.10, 3.0),      # a partition from the y = 0 wall, leaving a 1 m door at the far side
         (1.3, 2.8, 0.30, 0.30),
         (3.8, 1.3, 0.40, 0.60),
         (4.2, 3.2, 0.30, 0.30)]
# the path the recorder walks, room coordinates: around the partition and back, a closed loop.
# Every leg of it stays 0.4 m or more from walls and boxes (the robot is about 0.4 m wide).
LOOP = [(0.8, 0.8), (1.9, 0.9), (1.9, 3.4), (3.1, 3.5), (3.2, 2.0), (4.4, 2.0), (4.4, 0.55), (3.1, 0.55),
        (3.1, 3.5), (1.9, 3.4), (0.7, 3.4), (0.7, 2.0)]
# RSP_ROOM_STAIRS=1: the same room with a raised landing reached by stairs (nav-plan.md N5).
# RSP_ROOM_STEPS [2] risers of RSP_ROOM_RISER [0.15 m], treads of 0.28 m. The first riser stays at
# y = 1.92 and the landing stays 1.8 m deep: with more than two risers the room grows in y.
# Walls and the partition end 0.5 m above the landing so that the lidar sees them from the floor
# and from the landing; the door moves to the y = 0 side; the landing fills the far part of the
# right half. 11/24: 2 x 0.15 m was lower than any real flight; N5b uses 6 x 0.16 m (0.96 m).
STAIRS = os.environ.get("RSP_ROOM_STAIRS", "") == "1"
STEPS = int(os.environ.get("RSP_ROOM_STEPS", "2"))
RISER, TREAD = float(os.environ.get("RSP_ROOM_RISER", "0.15")), 0.28
FIRST_RISER_Y = 1.92
LANDING_Y = FIRST_RISER_Y + (STEPS - 1) * TREAD     # 2.2 with two risers
if STAIRS:
    ROOM = (5.0, LANDING_Y + 1.8)
    WALL_H = STEPS * RISER + 0.50                    # 0.80 with 2 x 0.15
    # centre x, centre y, size x, size y, height
    BOXES = [(2.5, (1.0 + ROOM[1]) / 2, 0.10, ROOM[1] - 1.0, WALL_H),      # partition, door at y = 0..1
             (1.3, 2.8, 0.30, 0.30, 0.40),
             (4.5, 0.6, 0.30, 0.30, 0.40)]
    BOXES += [(3.775, FIRST_RISER_Y + (i + 0.5) * TREAD, 2.45, TREAD, (i + 1) * RISER)     # the steps, as wide as the landing
              for i in range(STEPS - 1)]
    BOXES += [(3.775, (LANDING_Y + ROOM[1]) / 2, 2.45, ROOM[1] - LANDING_Y, STEPS * RISER)]   # the landing
LIDAR_POS = (0.1016, 0.0002, 0.0352)
LIDAR_BEAMS = 450
LIDAR_RANGE = 12.0
MARGIN = 1.0               # floor outside the walls [m]


def room_meshes(difficulty: float, cfg: "RoomCfg"):
    size = cfg.size
    ox, oy = (size[0] - ROOM[0]) / 2, (size[1] - ROOM[1]) / 2      # room corner in the tile
    meshes = [make_plane(size, 0.0, center_zero=False)]

    def box(cx, cy, sx, sy, h=WALL_H):
        meshes.append(trimesh.creation.box(
            (sx, sy, h), trimesh.transformations.translation_matrix([ox + cx, oy + cy, h / 2])))

    t = WALL_T
    box(ROOM[0] / 2, -t / 2, ROOM[0] + 2 * t, t)
    box(ROOM[0] / 2, ROOM[1] + t / 2, ROOM[0] + 2 * t, t)
    box(-t / 2, ROOM[1] / 2, t, ROOM[1])
    box(ROOM[0] + t / 2, ROOM[1] / 2, t, ROOM[1])
    for b in BOXES:
        box(*b)
    return meshes, np.array([ox + START[0], oy + START[1], 0.0])


@configclass
class RoomCfg(SubTerrainBaseCfg):
    function = room_meshes


def apply_room(cfg):
    """cfg: a flat Play env cfg. Returns the room corner relative to the env origin (x, y)."""
    size = (ROOM[0] + 2 * MARGIN, ROOM[1] + 2 * MARGIN)
    cfg.scene.terrain.terrain_type = "generator"
    cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
        size=size, border_width=0.0, num_rows=1, num_cols=1, horizontal_scale=0.05, vertical_scale=0.005,
        slope_threshold=0.75, use_cache=False, curriculum=False, sub_terrains={"room": RoomCfg(proportion=1.0)})
    cfg.scene.terrain.max_init_terrain_level = None
    cfg.scene.lidar = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base_link", offset=RayCasterCfg.OffsetCfg(pos=LIDAR_POS),
        ray_alignment="base", max_distance=LIDAR_RANGE, debug_vis=False, mesh_prim_paths=["/World/ground"],
        pattern_cfg=patterns.LidarPatternCfg(channels=1, vertical_fov_range=(0.0, 0.0),
                                             horizontal_fov_range=(0.0, 360.0), horizontal_res=360.0 / LIDAR_BEAMS))
    cfg.scene.lidar.update_period = 0.0
    return (-START[0], -START[1])
