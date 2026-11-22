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
LIDAR_POS = (0.1016, 0.0002, 0.0352)
LIDAR_BEAMS = 450
LIDAR_RANGE = 12.0
MARGIN = 1.0               # floor outside the walls [m]


def room_meshes(difficulty: float, cfg: "RoomCfg"):
    size = cfg.size
    ox, oy = (size[0] - ROOM[0]) / 2, (size[1] - ROOM[1]) / 2      # room corner in the tile
    meshes = [make_plane(size, 0.0, center_zero=False)]

    def box(cx, cy, sx, sy):
        meshes.append(trimesh.creation.box(
            (sx, sy, WALL_H), trimesh.transformations.translation_matrix([ox + cx, oy + cy, WALL_H / 2])))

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
