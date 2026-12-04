"""A construction site set for the simulator (docs/design/site-plan.md): obstacles to walk round, a work
deck reached by 5.6 cm steps, and a weld station marked with an ArUco marker.

Not a training task. `apply_site(cfg)` changes a flat Play configuration (one robot), as room.py does:
the ground is ONE static mesh holding the floor, the fence, every obstacle, the steps and the deck (Isaac
Lab's ray caster hits one static mesh only; the robot's feet stand on it too). That mesh is hidden;
what the cameras see is authored on top by `spawn_site_visuals()`: real materials (NVIDIA vMaterials
from the asset server) and props, each one built from the same layout entry as its collision shape, so
they cannot drift apart.

Coordinates: site frame, metres, the inside corner of the fence at (0, 0), x along the long side.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

import numpy as np
import trimesh
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.terrains.sub_terrain_cfg import SubTerrainBaseCfg
from isaaclab.terrains.terrain_generator_cfg import TerrainGeneratorCfg
from isaaclab.terrains.trimesh.utils import make_plane
from isaaclab.utils import configclass

SITE = (12.0, 9.0)                 # inside the fence [m]
MARGIN = 1.5                       # floor outside the fence
FENCE_T, FENCE_H = 0.05, 1.0       # collision; the hoarding drawn is 1.8 m high
START = (1.2, 1.4)                 # robot start, facing +x
# steps up to the deck: 5.6 cm risers (r1), 0.28 m treads, climbed along +y
RISER, TREAD, STEPS = 0.056, 0.28, 6
DECK_X, DECK_Y1 = (8.4, 11.8), 8.8
STAIR_X = (9.2, 10.8)
FIRST_RISER_Y = 4.6
DECK_Y0 = FIRST_RISER_Y + (STEPS - 1) * TREAD    # 6.0
DECK_H = STEPS * RISER                           # 0.336
# weld station on the deck: the sim_weld.py workpiece (a 6 mm plate on a low bench, a 6 x 60 mm plate
# standing on it; the seam is the inside corner, along x). Where the arm reaches it at 45 deg and the
# camera still sees it: 0.36 m ahead of base_link and 0.05 m below its origin (final-plan 8.2, 8.5);
# standing on r1's stance base_link is 0.077 m above the floor, so the seam is 0.027 m above the deck.
SEAM_LEN = 0.15
SEAM_H = 0.077 - 0.05
PLATE_T, WALL_T, WALL_H, PLATE_D = 0.006, 0.006, 0.06, 0.12
SEAM_Y = 8.0                                     # the seam line (site frame), x in WELD_C[0] +- SEAM_LEN / 2
WELD_C = (10.0, SEAM_Y)
WELD_STAND = (10.0, SEAM_Y - 0.36, 90.0)         # base_link there, facing +y: the arm's working place
MARKER_ID, MARKER_SIZE = 7, 0.12                 # ArUco DICT_4X4_50
MARKER_C = (10.42, 7.86, DECK_H + 0.24)          # marker centre, facing -y (towards the robot's approach)
LIDAR_POS = (0.1016, 0.0002, 0.0352)
LIDAR_BEAMS, LIDAR_RANGE = 450, 12.0
ASSETS = os.environ.get("RSP_ASSET_ROOT", "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1")
MAT = ASSETS + "/NVIDIA/Materials/Base/"


@dataclass
class Item:
    """one thing on the site: its collision shape (in the hidden ground mesh) and how it is drawn"""
    kind: str                       # visual builder name
    shape: str                      # box | cyl | cone | none (drawn only)
    c: tuple                        # centre x, y [m] (site frame)
    size: tuple                     # box: sx, sy, h; cyl: r, h; cone: r, h
    z0: float = 0.0                 # bottom of the shape
    yaw: float = 0.0                # degrees
    extra: dict = field(default_factory=dict)


def _layout() -> list[Item]:
    L: list[Item] = []
    # fence (hoarding), four sides
    W, H = SITE
    for c, s in (((W / 2, -FENCE_T / 2), (W + 2 * FENCE_T, FENCE_T)), ((W / 2, H + FENCE_T / 2), (W + 2 * FENCE_T, FENCE_T)),
                 ((-FENCE_T / 2, H / 2), (FENCE_T, H)), ((W + FENCE_T / 2, H / 2), (FENCE_T, H))):
        L.append(Item("hoarding", "box", c, (*s, FENCE_H)))
    L.append(Item("container", "box", (1.8, 8.3), (3.0, 1.2, 2.5)))                       # site office
    # material yard
    L.append(Item("pallet_cement", "box", (3.1, 0.75), (1.1, 1.1, 0.78)))
    L.append(Item("pallet_cement", "box", (4.35, 0.75), (1.1, 1.1, 0.62)))
    L.append(Item("rebar", "box", (4.7, 3.1), (3.2, 0.5, 0.27)))                         # timbers 0.12 + three layers of bars
    L.append(Item("hbeam_stack", "box", (2.1, 4.9), (2.6, 0.75, 0.46)))
    L.append(Item("drum", "cyl", (6.3, 1.3), (0.45, 0.55), extra={"lying": True}))       # cable drum on its side (axis y)
    L.append(Item("barrel", "cyl", (5.4, 5.6), (0.29, 0.88)))
    L.append(Item("barrel", "cyl", (5.95, 5.85), (0.29, 0.88)))
    L.append(Item("cone", "cone", (3.6, 6.3), (0.17, 0.70)))
    L.append(Item("cone", "cone", (4.3, 6.55), (0.17, 0.70)))
    L.append(Item("cone", "cone", (8.0, 3.9), (0.17, 0.70)))
    L.append(Item("barrier", "box", (7.3, 0.6), (1.2, 0.45, 0.80)))
    L.append(Item("sandpile", "cone", (10.6, 1.2), (0.75, 0.50)))
    # frame: columns and an unfinished block wall
    for c in ((6.9, 6.6), (11.4, 4.2), (8.8, 2.2)):
        L.append(Item("column", "box", c, (0.40, 0.40, 2.6)))
    L.append(Item("blockwall", "box", (7.6, 4.4), (0.20, 2.2, 1.0)))
    # steps and deck
    sx = (STAIR_X[1] - STAIR_X[0])
    for i in range(STEPS - 1):
        L.append(Item("step", "box", ((STAIR_X[0] + STAIR_X[1]) / 2, FIRST_RISER_Y + (i + 0.5) * TREAD), (sx, TREAD, (i + 1) * RISER)))
    L.append(Item("deck", "box", ((DECK_X[0] + DECK_X[1]) / 2, (DECK_Y0 + DECK_Y1) / 2), (DECK_X[1] - DECK_X[0], DECK_Y1 - DECK_Y0, DECK_H)))
    # guard rail posts on the deck edges (not across the stair opening), seen by the lidar on the deck
    posts = []
    for x in np.arange(DECK_X[0] + 0.05, DECK_X[1], 1.0):
        if not (STAIR_X[0] - 0.05 < x < STAIR_X[1] + 0.05):
            posts.append((x, DECK_Y0 + 0.05))
        posts.append((x, DECK_Y1 - 0.05))
    for y in np.arange(DECK_Y0 + 0.05, DECK_Y1, 1.0):
        posts += [(DECK_X[0] + 0.05, y), (DECK_X[1] - 0.05, y)]
    for p in posts:
        L.append(Item("rail_post", "box", p, (0.05, 0.05, 1.0), z0=DECK_H))
    L.append(Item("rails", "none", (0, 0), (0, 0, 0), extra={"posts": posts}))
    # weld station on the deck
    L.append(Item("bench", "box", (WELD_C[0], SEAM_Y + 0.03), (0.50, 0.30, SEAM_H - PLATE_T), z0=DECK_H))
    L.append(Item("workpiece", "none", WELD_C, (0, 0, 0)))
    L.append(Item("marker_sign", "box", (MARKER_C[0], MARKER_C[1] + 0.03), (0.04, 0.04, 0.32), z0=DECK_H))
    # low things that the 2D lidar does not see, kept off the walking lines (visual only)
    L.append(Item("dirt", "none", (5.0, 2.2), (1.6, 0.9, 0)))
    L.append(Item("dirt", "none", (8.9, 3.3), (1.0, 1.4, 0)))
    L.append(Item("planks", "none", (0.7, 6.4), (1.8, 0.5, 0.06)))
    L.append(Item("bags_low", "none", (11.4, 0.5), (0.8, 0.5, 0.15)))
    return L


LAYOUT = _layout()


# ------------------------------------------------------------------ the hidden ground mesh (collision + lidar)
def _shape_mesh(it: Item, ox: float, oy: float):
    x, y = it.c[0] + ox, it.c[1] + oy
    if it.shape == "box":
        sx, sy, h = it.size
        m = trimesh.creation.box((sx, sy, h))
        m.apply_transform(trimesh.transformations.rotation_matrix(math.radians(it.yaw), (0, 0, 1)))
        m.apply_translation((x, y, it.z0 + h / 2))
        return m
    if it.shape == "cyl":
        r, h = it.size
        if it.extra.get("lying"):
            m = trimesh.creation.cylinder(radius=r, height=h, sections=32)
            m.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, (1, 0, 0)))
            m.apply_translation((x, y, it.z0 + r))
            return m
        m = trimesh.creation.cylinder(radius=r, height=h, sections=32)
        m.apply_translation((x, y, it.z0 + h / 2))
        return m
    if it.shape == "cone":
        r, h = it.size
        m = trimesh.creation.cone(radius=r, height=h, sections=32)
        m.apply_translation((x, y, it.z0))
        return m
    return None


def site_meshes(difficulty: float, cfg: "SiteCfg"):
    size = cfg.size
    ox, oy = MARGIN, MARGIN
    meshes = [make_plane(size, 0.0, center_zero=False)]
    for it in LAYOUT:
        m = _shape_mesh(it, ox, oy)
        if m is not None:
            meshes.append(m)
    return meshes, np.array([ox + START[0], oy + START[1], 0.0])


@configclass
class SiteCfg(SubTerrainBaseCfg):
    function = site_meshes


def apply_site(cfg):
    """cfg: a flat Play env cfg. Returns the site corner relative to the env origin (x, y)."""
    size = (SITE[0] + 2 * MARGIN, SITE[1] + 2 * MARGIN)
    cfg.scene.terrain.terrain_type = "generator"
    cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
        size=size, border_width=0.0, num_rows=1, num_cols=1, horizontal_scale=0.05, vertical_scale=0.005,
        slope_threshold=0.75, use_cache=False, curriculum=False, sub_terrains={"site": SiteCfg(proportion=1.0)})
    cfg.scene.terrain.max_init_terrain_level = None
    cfg.scene.lidar = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base_link", offset=RayCasterCfg.OffsetCfg(pos=LIDAR_POS),
        ray_alignment="base", max_distance=LIDAR_RANGE, debug_vis=False, mesh_prim_paths=["/World/ground"],
        pattern_cfg=patterns.LidarPatternCfg(channels=1, vertical_fov_range=(0.0, 0.0),
                                             horizontal_fov_range=(0.0, 360.0), horizontal_res=360.0 / LIDAR_BEAMS))
    cfg.scene.lidar.update_period = 0.0
    if getattr(cfg.scene, "sky_light", None) is not None:     # the task's own dome (750): the site brings its sky and sun
        cfg.scene.sky_light = None
    if getattr(cfg.scene, "key_light", None) is not None:
        cfg.scene.key_light = None
    return (-START[0], -START[1])


# ------------------------------------------------------------------ what the cameras see
def aruco_png(path: str, marker_id: int = MARKER_ID, px: int = 400, border_px: int = 60, label: str = "WELD ZONE"):
    """the marker on a white sign with a quiet zone and a label (ASCII: no Korean font in the container)"""
    import cv2
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    mk = cv2.aruco.generateImageMarker(d, marker_id, px) if hasattr(cv2.aruco, "generateImageMarker") else cv2.aruco.drawMarker(d, marker_id, px)
    img = np.full((px + 2 * border_px + 90, px + 2 * border_px), 255, np.uint8)
    img[border_px:border_px + px, border_px:border_px + px] = mk
    cv2.putText(img, label, (border_px, px + border_px + 70), cv2.FONT_HERSHEY_SIMPLEX, 1.6, 0, 4)
    cv2.imwrite(path, img)
    return img.shape[1] / px, img.shape[0] / px          # sign size / marker size


def spawn_site_visuals(origin, tex_dir: str):
    """origin: world position of the site corner (x, y, z). Authors the visible site under /World/Site."""
    import isaaclab.sim as sim_utils
    import omni.usd
    from pxr import Gf, Sdf, UsdGeom, UsdShade

    stage = omni.usd.get_context().get_stage()
    from pxr import Usd
    ground = stage.GetPrimAtPath("/World/ground")
    if ground.IsValid():                                    # collision and lidar only: not drawn
        for p_ in Usd.PrimRange(ground):
            if p_.IsA(UsdGeom.Imageable):
                UsdGeom.Imageable(p_).CreatePurposeAttr().Set(UsdGeom.Tokens.guide)
                if p_.IsA(UsdGeom.Mesh):
                    UsdGeom.Imageable(p_).MakeInvisible()
    ox, oy, oz = (float(v) for v in origin)
    os.makedirs(tex_dir, exist_ok=True)

    looks = {}

    def mdl(name, file, scale=(1.0, 1.0)):
        path = f"/World/Looks/{name}"
        cfg = sim_utils.MdlFileCfg(mdl_path=MAT + file, project_uvw=True, texture_scale=scale)
        cfg.func(path, cfg)
        looks[name] = path

    def paint(name, rgb, rough=0.6, metal=0.0, emissive=(0.0, 0.0, 0.0)):
        path = f"/World/Looks/{name}"
        cfg = sim_utils.PreviewSurfaceCfg(diffuse_color=rgb, roughness=rough, metallic=metal, emissive_color=emissive)
        cfg.func(path, cfg)
        looks[name] = path

    mdl("concrete_floor", "Masonry/Concrete_Rough.mdl", (0.35, 0.35))
    mdl("concrete_formed", "Masonry/Concrete_Formed.mdl", (0.8, 0.8))
    mdl("block", "Masonry/Concrete_Block.mdl", (0.9, 0.9))
    mdl("steel", "Metals/Steel_Carbon.mdl", (2.0, 2.0))
    mdl("iron", "Metals/Iron.mdl", (2.0, 2.0))
    mdl("steel_blued", "Metals/Steel_Blued.mdl", (2.0, 2.0))
    mdl("corrugated", "Metals/CorrugatedMetal.mdl", (0.6, 0.6))
    mdl("plywood", "Wood/Plywood.mdl", (0.7, 0.7))
    mdl("timber", "Wood/Timber.mdl", (1.0, 1.0))
    mdl("dirt", "Natural/Dirt.mdl", (0.6, 0.6))
    mdl("sand", "Natural/Sand.mdl", (0.8, 0.8))
    mdl("asphalt", "Natural/Asphalt.mdl", (0.4, 0.4))
    mdl("rubber", "Plastics/Rubber_Smooth.mdl")
    paint("hoard_white", (0.86, 0.87, 0.86), 0.5)
    paint("hoard_blue", (0.05, 0.22, 0.55), 0.45)
    paint("safety_yellow", (0.92, 0.72, 0.05), 0.45, 0.1)
    paint("primer_red", (0.45, 0.10, 0.07), 0.6, 0.2)
    paint("cone_orange", (0.95, 0.32, 0.03), 0.35)
    paint("white", (0.92, 0.92, 0.90), 0.35)
    paint("black", (0.04, 0.04, 0.04), 0.5)
    paint("barrel_blue", (0.06, 0.20, 0.50), 0.35)
    paint("bag_paper", (0.72, 0.66, 0.55), 0.85)
    paint("container_green", (0.18, 0.32, 0.22), 0.5, 0.2)
    paint("cable_black", (0.02, 0.02, 0.02), 0.4)
    paint("galv", (0.60, 0.61, 0.62), 0.42, 0.75)          # galvanised stair treads, deck frame
    paint("plate", (0.33, 0.34, 0.36), 0.5, 0.7)           # mild steel plate with mill scale (the workpiece)
    paint("dark_paint", (0.14, 0.14, 0.15), 0.6, 0.1)      # trestle, sign post

    n = {"i": 0}

    def P(prefix):
        n["i"] += 1
        return f"/World/Site/{prefix}_{n['i']:03d}"

    def cuboid(size, pos, look, yaw=0.0, prefix="box"):
        path = P(prefix)
        cfg = sim_utils.MeshCuboidCfg(size=tuple(float(s) for s in size))
        q = (math.cos(math.radians(yaw) / 2), 0.0, 0.0, math.sin(math.radians(yaw) / 2))
        cfg.func(path, cfg, translation=(ox + pos[0], oy + pos[1], oz + pos[2]), orientation=q)
        sim_utils.bind_visual_material(path, looks[look])
        return path

    def cylinder(r, h, pos, look, axis="Z", prefix="cyl"):
        path = P(prefix)
        cfg = sim_utils.MeshCylinderCfg(radius=float(r), height=float(h), axis=axis)
        cfg.func(path, cfg, translation=(ox + pos[0], oy + pos[1], oz + pos[2]))
        sim_utils.bind_visual_material(path, looks[look])
        return path

    def cone(r, h, pos, look, prefix="cone"):
        path = P(prefix)
        cfg = sim_utils.MeshConeCfg(radius=float(r), height=float(h), axis="Z")
        cfg.func(path, cfg, translation=(ox + pos[0], oy + pos[1], oz + pos[2]))
        sim_utils.bind_visual_material(path, looks[look])
        return path

    def textured_quad(path, w, h, png, centre, normal_yaw_deg):
        """a vertical rectangle w x h facing the direction normal_yaw_deg (0 = +x), textured with png"""
        mesh = UsdGeom.Mesh.Define(stage, path)
        hw, hh = w / 2, h / 2
        mesh.CreatePointsAttr([Gf.Vec3f(0, -hw, -hh), Gf.Vec3f(0, hw, -hh), Gf.Vec3f(0, hw, hh), Gf.Vec3f(0, -hw, hh)])
        mesh.CreateFaceVertexCountsAttr([4]); mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        mesh.CreateNormalsAttr([Gf.Vec3f(1, 0, 0)] * 4)
        st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
        st.Set([Gf.Vec2f(0, 0), Gf.Vec2f(1, 0), Gf.Vec2f(1, 1), Gf.Vec2f(0, 1)])   # left edge (-y local) = s 0, seen from the front
        xf = UsdGeom.Xformable(mesh)
        xf.AddTranslateOp().Set(Gf.Vec3d(ox + centre[0], oy + centre[1], oz + centre[2]))
        xf.AddRotateZOp().Set(float(normal_yaw_deg))
        mp = Sdf.Path(path + "_mat")
        mat = UsdShade.Material.Define(stage, mp)
        sh = UsdShade.Shader.Define(stage, mp.AppendChild("pbr"))
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.7)
        rd = UsdShade.Shader.Define(stage, mp.AppendChild("st"))
        rd.CreateIdAttr("UsdPrimvarReader_float2"); rd.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        tx = UsdShade.Shader.Define(stage, mp.AppendChild("tex"))
        tx.CreateIdAttr("UsdUVTexture")
        tx.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(png)
        tx.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(rd.ConnectableAPI(), "result")
        tx.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tx.ConnectableAPI(), "rgb")
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI(mesh.GetPrim()).Bind(mat)

    # ---- ground: concrete slab inside, asphalt outside
    W, H = SITE
    cuboid((W + 2 * MARGIN, H + 2 * MARGIN, 0.02), (W / 2, H / 2, -0.0105), "asphalt", prefix="outside")
    cuboid((W, H, 0.02), (W / 2, H / 2, -0.0098), "concrete_floor", prefix="slab")

    for it in LAYOUT:
        x, y = it.c
        k = it.kind
        if k == "hoarding":
            sx, sy, _ = it.size
            cuboid((sx, sy, 1.8), (x, y, 0.9), "hoard_white", prefix="hoarding")
            stripe = (sx + 0.004, sy + 0.004, 0.25)
            cuboid(stripe, (x, y, 1.45), "hoard_blue", prefix="hoarding")
            cuboid((sx + 0.004, sy + 0.004, 0.12), (x, y, 0.06), "hoard_blue", prefix="hoarding")
        elif k == "container":
            sx, sy, h = it.size
            cuboid((sx, sy, h), (x, y, h / 2), "corrugated", prefix="container")
            cuboid((sx + 0.02, sy + 0.02, 0.06), (x, y, h + 0.03), "container_green", prefix="container")
            cuboid((0.9, 0.02, 2.0), (x - 0.6, y - sy / 2 - 0.011, 1.02), "container_green", prefix="door")
            cuboid((1.0, 0.02, 0.6), (x + 0.7, y - sy / 2 - 0.011, 1.5), "black", prefix="window")
        elif k == "pallet_cement":
            sx, sy, h = it.size
            for dx in (-0.45, 0.0, 0.45):
                cuboid((0.1, sy, 0.10), (x + dx, y, 0.05), "timber", prefix="pallet")
            cuboid((sx, sy, 0.03), (x, y, 0.115), "plywood", prefix="pallet")
            layers = int(round((h - 0.13) / 0.13))
            for L_ in range(layers):
                for j, (dx, dy, yaw) in enumerate(((-0.27, -0.25, 0), (0.27, -0.25, 0), (-0.27, 0.25, 0), (0.27, 0.25, 0))):
                    rot = 90 if L_ % 2 else 0
                    cuboid((0.50, 0.40, 0.12), (x + dx, y + dy, 0.13 + 0.065 + L_ * 0.13), "bag_paper", yaw=rot + (j * 3), prefix="bag")
        elif k == "rebar":
            sx, sy, h = it.size
            for dx in (-1.1, 0.0, 1.1):
                cuboid((0.12, sy, 0.12), (x + dx, y, 0.06), "timber", prefix="sleeper")
            rng = np.random.default_rng(3)
            for i in range(30):
                rr = 0.011
                yy = y - 0.18 + (i % 10) * 0.04 + rng.uniform(-0.005, 0.005)
                zz = 0.12 + rr + (i // 10) * 0.045 + 0.06 * (i // 10 == 2)
                cylinder(rr, sx, (x + rng.uniform(-0.05, 0.05), yy, zz), "steel_blued", axis="X", prefix="rebar")
        elif k == "hbeam_stack":
            sx, sy, h = it.size
            for lay in range(2):
                for j in range(3):
                    yy = y - 0.24 + j * 0.24
                    z = 0.0 + lay * 0.22
                    cuboid((sx, 0.20, 0.012), (x, yy, z + 0.006), "primer_red", prefix="hbeam")
                    cuboid((sx, 0.20, 0.012), (x, yy, z + 0.20 - 0.006), "primer_red", prefix="hbeam")
                    cuboid((sx, 0.008, 0.18), (x, yy, z + 0.10), "primer_red", prefix="hbeam")
        elif k == "drum":
            r, w = it.size
            cylinder(r, 0.04, (x, y - w / 2 + 0.02, r), "plywood", axis="Y", prefix="drum")
            cylinder(r, 0.04, (x, y + w / 2 - 0.02, r), "plywood", axis="Y", prefix="drum")
            cylinder(r * 0.72, w - 0.08, (x, y, r), "cable_black", axis="Y", prefix="drum")
        elif k == "barrel":
            r, h = it.size
            cylinder(r, h, (x, y, h / 2), "barrel_blue", prefix="barrel")
            for zz in (h * 0.33, h * 0.66):
                cylinder(r + 0.006, 0.02, (x, y, zz), "barrel_blue", prefix="barrel")
        elif k == "cone":
            r, h = it.size
            cuboid((0.38, 0.38, 0.03), (x, y, 0.015), "black", prefix="cone_base")
            cone(r, h - 0.03, (x, y, 0.03 + (h - 0.03) / 2), "cone_orange")
            cylinder(r * 0.62, 0.10, (x, y, 0.03 + (h - 0.03) * 0.55), "white", prefix="cone_band")
        elif k == "barrier":
            sx, sy, h = it.size
            cuboid((sx, sy, h * 0.55), (x, y, h * 0.275), "cone_orange", prefix="barrier")
            cuboid((sx, sy * 0.8, h * 0.45), (x, y, h * 0.55 + h * 0.225), "white", prefix="barrier")
        elif k == "sandpile":
            r, h = it.size
            cone(r, h, (x, y, h / 2), "sand", prefix="sand")
        elif k == "column":
            sx, sy, h = it.size
            cuboid((sx, sy, h), (x, y, h / 2), "concrete_formed", prefix="column")
            for dx in (-0.14, 0.14):
                for dy in (-0.14, 0.14):
                    cylinder(0.012, 0.5, (x + dx, y + dy, h + 0.25), "steel_blued", prefix="starter")
        elif k == "blockwall":
            sx, sy, h = it.size
            cuboid((sx, sy, h), (x, y, h / 2), "block", prefix="blockwall")
            for j in range(4):
                cuboid((0.19, 0.39, 0.19), (x + 0.2 + 0.02 * j, y + 0.6 + 0.42 * j - 1.2 * (j > 1), 0.095 + 0.2 * (j == 3)), "block", prefix="block")
        elif k == "step":
            sx, sy, h = it.size
            cuboid((sx, sy, h), (x, y, h / 2), "galv", prefix="step")
            cuboid((sx, 0.04, 0.004), (x, y - sy / 2 + 0.02, h + 0.002), "safety_yellow", prefix="nosing")
        elif k == "deck":
            sx, sy, h = it.size
            cuboid((sx, sy, 0.03), (x, y, h - 0.015), "plywood", prefix="deck")
            cuboid((sx, sy, h - 0.03), (x, y, (h - 0.03) / 2), "galv", prefix="deck_frame")
            for (ex, ey, ew, ed) in ((x, DECK_Y0 + 0.01, sx, 0.02), (x, DECK_Y1 - 0.01, sx, 0.02), (DECK_X[0] + 0.01, y, 0.02, sy), (DECK_X[1] - 0.01, y, 0.02, sy)):
                if ey == DECK_Y0 + 0.01:     # toe board, split round the stair opening
                    for a, b in ((DECK_X[0], STAIR_X[0]), (STAIR_X[1], DECK_X[1])):
                        cuboid((b - a, 0.02, 0.15), ((a + b) / 2, ey, h + 0.075), "safety_yellow", prefix="toe")
                else:
                    cuboid((ew, ed, 0.15), (ex, ey, h + 0.075), "safety_yellow", prefix="toe")
        elif k == "rail_post":
            sx, sy, h = it.size
            cuboid((sx, sy, h), (x, y, it.z0 + h / 2), "safety_yellow", prefix="post")
        elif k == "rails":
            z = DECK_H
            for zz in (0.5, 1.0):
                for (a, b) in ((DECK_X[0], STAIR_X[0]), (STAIR_X[1], DECK_X[1])):
                    cuboid((b - a, 0.04, 0.04), ((a + b) / 2, DECK_Y0 + 0.05, z + zz), "safety_yellow", prefix="rail")
                cuboid((DECK_X[1] - DECK_X[0], 0.04, 0.04), ((DECK_X[0] + DECK_X[1]) / 2, DECK_Y1 - 0.05, z + zz), "safety_yellow", prefix="rail")
                for xx in (DECK_X[0] + 0.05, DECK_X[1] - 0.05):
                    cuboid((0.04, DECK_Y1 - DECK_Y0, 0.04), (xx, (DECK_Y0 + DECK_Y1) / 2, z + zz), "safety_yellow", prefix="rail")
            # stair hand rails
            for xx in (STAIR_X[0] - 0.03, STAIR_X[1] + 0.03):
                L_ = (STEPS - 1) * TREAD
                ang = math.degrees(math.atan2(DECK_H, L_))
                path = cuboid((0.04, math.hypot(L_, DECK_H) + 0.3, 0.04), (xx, FIRST_RISER_Y + L_ / 2, DECK_H / 2 + 0.85), "safety_yellow", prefix="handrail")
                prim = stage.GetPrimAtPath(path)
                UsdGeom.Xformable(prim).AddRotateXOp().Set(float(ang))
                for yy, zz in ((FIRST_RISER_Y - 0.1, 0.0), (FIRST_RISER_Y + L_, DECK_H)):
                    cuboid((0.04, 0.04, 0.9), (xx, yy, zz + 0.45), "safety_yellow", prefix="handpost")
        elif k == "bench":
            sx, sy, h = it.size
            cuboid((sx, sy, h), (x, y, it.z0 + h / 2), "dark_paint", prefix="bench")
        elif k == "workpiece":
            # sim_weld.py's T-joint: plate PLATE_D deep towards the robot, its top at the seam; the wall
            # standing on it beyond the seam. The seam is the inside corner at y = SEAM_Y.
            z = DECK_H + SEAM_H
            cuboid((SEAM_LEN, PLATE_D, PLATE_T), (x, SEAM_Y - PLATE_D / 2 + WALL_T, z - PLATE_T / 2), "plate", prefix="work_plate")
            cuboid((SEAM_LEN, WALL_T, WALL_H), (x, SEAM_Y + WALL_T / 2, z + WALL_H / 2), "plate", prefix="work_wall")
        elif k == "marker_sign":
            sx, sy, h = it.size
            cuboid((0.03, 0.03, h), (x, y, it.z0 + h / 2), "dark_paint", prefix="sign_post")
        elif k == "dirt":
            sx, sy, _ = it.size
            cuboid((sx, sy, 0.002), (x, y, 0.001), "dirt", yaw=17.0, prefix="dirt")
        elif k == "planks":
            sx, sy, h = it.size
            for j in range(3):
                cuboid((sx, 0.15, 0.02), (x, y - 0.17 + 0.17 * j, 0.01 + 0.02 * (j == 1)), "timber", yaw=3 * j, prefix="plank")
        elif k == "bags_low":
            sx, sy, h = it.size
            cuboid((0.5, 0.4, 0.12), (x - 0.15, y, 0.06), "bag_paper", yaw=12, prefix="bag")
            cuboid((0.5, 0.4, 0.12), (x + 0.2, y + 0.05, 0.06), "bag_paper", yaw=-20, prefix="bag")

    # the weld zone sign: ArUco marker (DICT_4X4_50 id MARKER_ID), MARKER_SIZE black square, on a white board
    png = os.path.join(tex_dir, f"aruco_{MARKER_ID}.png")
    kx, ky = aruco_png(png)
    sw, sh_ = MARKER_SIZE * kx, MARKER_SIZE * ky
    # the board's centre sits so that the marker's centre is at MARKER_C (the label is under the marker)
    mc_off = (sh_ / 2 - (60 + 200) / 400 * MARKER_SIZE)
    textured_quad("/World/Site/aruco_sign", sw, sh_, png, (MARKER_C[0], MARKER_C[1], MARKER_C[2] - mc_off), -90.0)
    cuboid((sw + 0.01, 0.006, sh_ + 0.01), (MARKER_C[0], MARKER_C[1] + 0.0035, MARKER_C[2] - mc_off), "white", prefix="sign_board")

    # light: low sun, sky, two work lights on the deck
    sun = sim_utils.DistantLightCfg(intensity=float(os.environ.get("RSP_SITE_SUN", "1500")), color=(1.0, 0.94, 0.84), angle=0.6)
    sun.func("/World/Site/sun", sun, orientation=(0.82, 0.18, 0.36, 0.41))
    sky = sim_utils.DomeLightCfg(intensity=float(os.environ.get("RSP_SITE_SKY", "700")),
                                 texture_file=ASSETS + "/Isaac/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr")
    sky.func("/World/Site/sky", sky)
    for i, (xx, yy) in enumerate(((DECK_X[0] + 0.3, DECK_Y1 - 0.3), (DECK_X[1] - 0.3, DECK_Y1 - 0.3))):
        sp = sim_utils.SphereLightCfg(intensity=9000.0, radius=0.06, color=(1.0, 0.92, 0.78))
        sp.func(f"/World/Site/worklight_{i}", sp, translation=(ox + xx, oy + yy, oz + DECK_H + 1.6))
        cuboid((0.04, 0.04, 1.6), (xx, yy, DECK_H + 0.8), "black", prefix="lightstand")
    return looks


# ------------------------------------------------------------------ room.py's interface, so that sim_live.py can load the site
# (RSP_SCENE=site): the same names it reads from room.py.
ROOM = SITE
BOXES = [(it.c[0], it.c[1], it.size[0], it.size[1], it.size[2]) for it in LAYOUT if it.shape == "box" and it.z0 == 0.0]
FIRST_RISER = FIRST_RISER_Y
apply_room = apply_site
