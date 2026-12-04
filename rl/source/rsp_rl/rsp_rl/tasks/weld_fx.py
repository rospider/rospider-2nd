"""What a weld looks like in the site simulation (docs/design/site-plan.md S6): the arc's light at
the tool tip and the bead it leaves, cooling from white through orange to dark steel.

Only drawn, nothing is simulated: no heat, no metal, no forces. The arc is on while ROS says so
(`weld/arc`, sim_bridge -> RSPW); the robot never sees anything from here.

Where the bead goes: metal is laid where the arc is, so a bead piece is put on the seam's inside
corner at the point nearest the tool tip, but only while the tip is within `reach` of the corner
(a tip that wandered off the seam lays nothing there). That uses the true seam, as the real metal
would; it is a picture and a score, not an input to the robot.

Score (`summary()`): seconds of arc, how much of the seam got bead (2 mm bins), and the tip's
side error (across the seam, perpendicular to the corner's bisector) and standoff (along the
bisector) while the arc was on.
"""
from __future__ import annotations

import math

import numpy as np


def _lerp(a, b, t):
    t = min(1.0, max(0.0, t))
    return tuple(float(x + (y - x) * t) for x, y in zip(a, b))


# (age [s], emissive, diffuse): white heat -> yellow -> orange -> dull red -> cold steel
# (s7_full3: emission of 14-60 rendered every age as white; these stay below the renderer's white point)
COOL = [(0.0, (9.0, 8.5, 7.5), (1.0, 0.95, 0.85)),
        (0.8, (6.0, 3.6, 0.8), (1.0, 0.8, 0.4)),
        (3.0, (3.2, 0.9, 0.08), (0.9, 0.45, 0.15)),
        (8.0, (0.9, 0.1, 0.0), (0.45, 0.2, 0.12)),
        (20.0, (0.0, 0.0, 0.0), (0.22, 0.2, 0.2))]          # slower than real steel, to be seen in the video


def cool_colour(age: float):
    for (a0, e0, d0), (a1, e1, d1) in zip(COOL, COOL[1:]):
        if age <= a1:
            t = (age - a0) / (a1 - a0)
            return _lerp(e0, e1, t), _lerp(d0, d1, t)
    return COOL[-1][1], COOL[-1][2]


class WeldFx:
    def __init__(self, seam_a, seam_b, bisector, root: str = "/World/WeldFx", tool=(0.0, 0.0, 0.046),
                 reach: float = 0.008, bead_step: float = 0.002, bead_r: float = 0.0035, seed: int = 0):
        import isaaclab.sim as sim_utils
        import omni.usd

        self.stage = omni.usd.get_context().get_stage()
        self.a, self.b = np.asarray(seam_a, float), np.asarray(seam_b, float)
        self.L = float(np.linalg.norm(self.b - self.a))
        self.u = (self.b - self.a) / self.L
        self.n = np.asarray(bisector, float) / np.linalg.norm(bisector)        # out of the corner
        self.side = np.cross(self.u, self.n)
        self.root, self.reach, self.step, self.r = root, reach, bead_step, bead_r
        self.rng = np.random.default_rng(seed)
        self.beads: list[tuple[str, float, float]] = []                         # prim path, s along the seam, time laid
        self.bins = np.zeros(max(1, int(math.ceil(self.L / 0.002))), bool)
        self.last_s, self.on_t, self.err = None, 0.0, []
        self.arc_was = False
        self._shaders = {}
        self.tool = np.array(tool if np.ndim(tool) else (0.0, 0.0, float(tool)), float)   # tip in end_effector_link
        tool_len = float(self.tool[2])
        sim_utils.SphereLightCfg(intensity=0.0, radius=0.004, color=(0.78, 0.86, 1.0)).func(
            f"{root}/arc_light", sim_utils.SphereLightCfg(intensity=0.0, radius=0.004, color=(0.78, 0.86, 1.0)))
        glow = sim_utils.SphereCfg(radius=0.0035, visual_material=sim_utils.PreviewSurfaceCfg(
            diffuse_color=(1.0, 1.0, 1.0), emissive_color=(80.0, 90.0, 120.0)))
        glow.func(f"{root}/arc_glow", glow)
        torch_ = sim_utils.CylinderCfg(radius=0.004, height=tool_len, axis="Z",
                                       visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.45, 0.2), metallic=0.8, roughness=0.4))
        torch_.func(f"{root}/torch", torch_)
        self._show(f"{root}/arc_glow", False)

    # ---- USD helpers
    def _xf(self, path):
        from pxr import UsdGeom
        x = UsdGeom.Xformable(self.stage.GetPrimAtPath(path))
        ops = {op.GetOpName(): op for op in x.GetOrderedXformOps()}
        return x, ops

    def _place(self, path, pos, quat_wxyz=None):
        from pxr import Gf, UsdGeom
        x, ops = self._xf(path)
        op = ops.get("xformOp:translate") or x.AddTranslateOp()
        v = [float(c) for c in pos]
        op.Set(Gf.Vec3d(*v) if op.GetPrecision() == UsdGeom.XformOp.PrecisionDouble else Gf.Vec3f(*v))
        if quat_wxyz is not None:
            q = Gf.Quatd(*[float(v) for v in quat_wxyz])
            op = ops.get("xformOp:orient") or x.AddOrientOp()
            # the attribute is double or float precision depending on who made it: match its type
            if op.GetPrecision() == UsdGeom.XformOp.PrecisionDouble:
                op.Set(q)
            else:
                op.Set(Gf.Quatf(*[float(v) for v in quat_wxyz]))

    def _show(self, path, on: bool):
        from pxr import UsdGeom
        im = UsdGeom.Imageable(self.stage.GetPrimAtPath(path))
        im.MakeVisible() if on else im.MakeInvisible()

    def _shader(self, path):
        """the bead's material shader (sim_utils puts it at <sphere>/geometry/material/Shader, three levels
        down: weld_fx_check found the first version, two levels, never updating a colour)"""
        if path in self._shaders:
            return self._shaders[path]
        from pxr import Usd, UsdShade
        sh = None
        for q in Usd.PrimRange(self.stage.GetPrimAtPath(path)):
            if q.IsA(UsdShade.Shader):
                sh = UsdShade.Shader(q)
                break
        self._shaders[path] = sh
        return sh

    # ---- each tick
    def update(self, t: float, dt: float, link5_pos, link5_quat_wxyz, arc_on: bool):
        """link5's world pose (Isaac Lab: quaternion w, x, y, z). The tip is `tool` in end_effector_link
        (0.08 m along link5's z); the drawn tool runs along z from end_effector_link to the tip's height."""
        import isaaclab.sim as sim_utils
        w, x, y, z = (float(v) for v in link5_quat_wxyz)
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        p5 = np.asarray(link5_pos, float)
        tx, ty, tz = self.tool
        tip = p5 + R @ np.array([tx, ty, 0.08 + tz])
        self._place(f"{self.root}/torch", p5 + R @ np.array([tx, ty, 0.08 + tz / 2]), (w, x, y, z))
        light = self.stage.GetPrimAtPath(f"{self.root}/arc_light")
        if arc_on:
            self._place(f"{self.root}/arc_light", tip)
            self._place(f"{self.root}/arc_glow", tip)
            light.GetAttribute("inputs:intensity").Set(float(4.0e5 * (0.55 + 0.45 * self.rng.random())))
            self.on_t += dt
            d = tip - self.a
            s = float(d @ self.u)
            perp = d - s * self.u
            self.err.append((float(perp @ self.side), float(perp @ self.n), s))
            if np.linalg.norm(perp) < self.reach and 0.0 <= s <= self.L and (self.last_s is None or abs(s - self.last_s) >= self.step):
                self.last_s = s
                path = f"{self.root}/bead_{len(self.beads):04d}"
                pos = self.a + s * self.u + self.n * (self.r * 0.5)
                cfg = sim_utils.SphereCfg(radius=self.r, visual_material=sim_utils.PreviewSurfaceCfg(
                    diffuse_color=COOL[0][2], emissive_color=COOL[0][1], roughness=0.35, metallic=0.6))
                cfg.func(path, cfg, translation=tuple(float(v) for v in pos))
                # every 2 mm bin between the last piece and this one (review 3: one bin per piece left a bin
                # in about 11 empty at 2.2 mm spacing; coverage read pieces x 2 mm)
                s0 = s if len(self.beads) == 0 or self.beads[-1][1] is None else self.beads[-1][1]
                lo, hi = sorted((s0, s))
                if hi - lo > 0.006:                       # a jump (the arc was off, or off the seam): this bin only
                    lo = hi = s
                self.bins[min(len(self.bins) - 1, int(lo / 0.002)):min(len(self.bins), int(hi / 0.002) + 1)] = True
                self.beads.append((path, s, t))
        if arc_on != self.arc_was:
            self._show(f"{self.root}/arc_glow", arc_on)
            if not arc_on:
                light.GetAttribute("inputs:intensity").Set(0.0)
            self.arc_was = arc_on

    def cool(self, t: float):
        """the beads' colours by age (call every few ticks)"""
        from pxr import Gf
        for path, _, t0 in self.beads:
            age = t - t0
            if age > COOL[-1][0] + 1.0:
                continue
            em, di = cool_colour(age)
            sh = self._shader(path)
            if sh is None:
                continue
            if sh.GetInput("emissiveColor"):
                sh.GetInput("emissiveColor").Set(Gf.Vec3f(*em))
            if sh.GetInput("diffuseColor"):
                sh.GetInput("diffuseColor").Set(Gf.Vec3f(*di))

    def summary(self) -> str:
        e = np.array(self.err) if self.err else np.zeros((0, 3))
        on = e[(e[:, 2] >= 0) & (e[:, 2] <= self.L)] if len(e) else e
        side = f"{1000 * math.sqrt(np.mean(on[:, 0] ** 2)):.2f}" if len(on) else "nan"
        mean = f"{1000 * np.mean(on[:, 0]):+.2f}" if len(on) else "nan"
        so = f"{1000 * np.mean(on[:, 1]):.2f}" if len(on) else "nan"
        return (f"arc {self.on_t:.1f} s, {len(self.beads)} bead pieces, covered {100 * self.bins.mean():.0f} % of "
                f"{1000 * self.L:.0f} mm; tip on the seam: side RMS {side} mm (mean {mean}), standoff {so} mm")
