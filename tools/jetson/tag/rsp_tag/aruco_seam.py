"""ArUco 마커로 골(용접선) 자세를 잰다 (2026-12-14).

붙이는 법 (assets/aruco_jig/ 인쇄물):
  우리 용접판(12/09 STL, parts.py)은 세로면 앞쪽에 50×50 mm · 깊이 0.6 mm 스티커 홈이 두 개 있다:
  골 위 45~95 mm (가운데 70 mm), 골 가운데에서 좌우 100 mm. 여기에 50 mm 스티커(검은 사각형 36 mm)를 붙인다.
  · 로봇에서 봤을 때 왼쪽 홈 = ID 1, 오른쪽 홈 = ID 2.
  · 다른 판에 붙일 때도 같은 자리(골 위 가운데 70 mm, 긋기 가운데에서 좌우 100 mm)에 붙이면 된다.
  · 인쇄 배율이 틀리면 거리가 그만큼 틀린다 -> 자로 검은 사각형을 재서 --marker-mm 로 줄 것.

계산:
  1) 영상에서 마커 네 모서리 (cv2.aruco — OpenCV 4.5 옛 API, 4.7+ 새 API 둘 다)
  2) 네 모서리 -> 카메라 기준 마커 자세 (평면 호모그래피 + 가우스-뉴턴, numpy)
  3) 팔 순기구학의 카메라 자세로 몸통 기준으로 옮김
  4) 마커 가운데에서 70 mm 아래 = 골 위의 점. '아래'는 IMU 중력 방향 (세로판은 수직이라 가정).
     작은 마커의 자기 '위' 축은 몇 도씩 틀리기 쉽고 70 mm 를 내려가면 그게 앞뒤 수 mm 로 커져서 쓰지 않는다.
  5) 두 마커의 골 위 점을 잇는 선 = 골 방향 (방향 오차 ≈ 위치 오차 / 200 mm), 두 점의 가운데 = 긋기 가운데.
     마커가 하나만 보이면 그 마커의 법선으로 방향, 알려진 좌우 100 mm 로 가운데를 잡는다 (덜 정확 — 경고).

12/20 추가 — 다른 마커 쓰기 (configure, weld_run 의 --marker-dict / --markers):
  사용자가 AprilTag 36h11 (ID 3 등, 스티커 65 mm · 바깥 검은 테두리 53 mm · 안쪽 검은 사각형 35 mm)를 붙였다.
  cv2.aruco 는 DICT_APRILTAG_36h11 로 읽고, 재는 사각형은 '가장 안쪽 검은 사각형'(흑백 칸을 바로 감싸는 것) — 12/20 사진으로 확인.
  마커마다 좌우 위치·골 위 높이를 따로 줄 수 있다 (LAYOUT {id: (좌우 m, 골 위 m)}, 좌우는 로봇에서 봐 왼쪽 +).
  마커의 자기 '위' 축은 쓰지 않으므로 태그를 돌려 붙여도 된다 (법선·가운데만 씀).
"""
import math

import numpy as np

from . import weld as W

DICT_NAME = "DICT_4X4_50"
MARKER_M = 0.036          # 검은 사각형 한 변 (스티커 50 mm = 홈 크기, 흰 여백 7 mm = 1.17 칸 — 1 칸보다 좁으면 옛 OpenCV(4.6) 가 바깥이 어두울 때 거의 못 읽는다, 12/14 시험)
STICKER_M = 0.050
RISE_M = 0.070            # 골 ~ 마커 가운데 높이 (홈 45~95 mm 의 가운데, parts.py)
HALF_M = 0.100            # 골 가운데 ~ 마커 가운데 (골 방향). 홈은 각 200 mm 토막의 가운데
IDS = (1, 2)
ALONG = {1: +HALF_M, 2: -HALF_M}   # 골 방향 좌표 (로봇 왼쪽 +). ID 1 = 로봇에서 봤을 때 왼쪽
RISE = {1: RISE_M, 2: RISE_M}      # 마커마다 골 위 높이 (12/20: 마커마다 다를 수 있음)
FRAME_M = None                     # 가짜 세계 그림용: 스티커 바깥 검은 테두리 (바깥, 안쪽) m — 36h11 인쇄물은 (0.053, 0.045)


def configure(dict_name=None, size=None, layout=None, sticker=None, frame=None):
    """마커 종류·크기·배치를 바꾼다 (모듈 전역 — 가짜 세계 그림도 이걸 따른다).
    layout: {id: (좌우 m, 골 위 m)}  좌우는 로봇에서 봐 왼쪽 +."""
    global DICT_NAME, MARKER_M, IDS, ALONG, RISE, STICKER_M, FRAME_M
    if dict_name:
        DICT_NAME = dict_name
    if size:
        MARKER_M = float(size)
    if layout:
        IDS = tuple(sorted(layout))
        ALONG = {int(i): float(v[0]) for i, v in layout.items()}
        RISE = {int(i): float(v[1]) for i, v in layout.items()}
    if sticker:
        STICKER_M = float(sticker)
    FRAME_M = frame


def parse_layout(spec):
    """'3:-100:57,4:100:70' (ID:좌우 mm(로봇 왼쪽 +):골 위 mm) -> {id: (좌우 m, 골 위 m)}"""
    out = {}
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        f = part.split(":")
        if len(f) != 3:
            raise ValueError(f"--markers 형식은 ID:좌우mm:골위mm (예 3:-100:57) — 받은 것 '{part}'")
        out[int(f[0])] = (float(f[1]) / 1000.0, float(f[2]) / 1000.0)
    if not out:
        raise ValueError("--markers 가 비었다")
    return out


def rise_of(i, rise=None):
    """마커 i 의 골 위 높이: rise 가 dict 면 그 값, 숫자면 그 숫자, 없으면 전역 RISE"""
    if isinstance(rise, dict):
        return float(rise[i])
    if rise is not None:
        return float(rise)
    return float(RISE.get(i, RISE_M))


def marker_bits(i, dict_name=None):
    """마커 i 의 칸 무늬 (바깥 검은 테두리 1칸 포함, 1 = 흰색, 위 줄부터) — 가짜 세계 그림용"""
    dict_name = dict_name or DICT_NAME
    if dict_name == "DICT_4X4_50" and i in BITS_4X4_50:
        return np.array([[int(ch) for ch in r] for r in BITS_4X4_50[i]])
    import cv2
    ar = cv2.aruco
    dic = ar.getPredefinedDictionary(getattr(ar, dict_name))
    n = int(getattr(dic, "markerSize", 6)) + 2
    if hasattr(ar, "generateImageMarker"):
        img = ar.generateImageMarker(dic, int(i), n, borderBits=1)
    else:
        img = ar.drawMarker(dic, int(i), n, borderBits=1)
    return (np.asarray(img) > 127).astype(int)

BITS_4X4_50 = {   # cv2.aruco DICT_4X4_50, 6x6 칸 (바깥 1칸 검은 테두리 포함), 1 = 흰색
    0: ['000000', '010110', '001010', '000110', '000100', '000000'],
    1: ['000000', '000000', '011110', '010010', '010100', '000000'],
    2: ['000000', '000110', '000110', '000100', '011010', '000000'],
    3: ['000000', '010010', '010010', '001000', '001100', '000000'],
    4: ['000000', '001010', '001000', '010010', '011100', '000000'],
    5: ['000000', '001110', '010010', '011000', '011010', '000000'],
    6: ['000000', '010010', '011100', '000100', '011100', '000000'],
    7: ['000000', '011000', '001000', '011110', '000100', '000000'],
    8: ['000000', '011110', '011100', '011010', '010100', '000000'],
    9: ['000000', '011000', '011110', '001010', '001100', '000000'],
}


# ── 검출 ─────────────────────────────────────────────────────────────────
def make_detector(dict_name=None):
    """영상(BGR) -> [(id, 모서리 (4,2))]. cv2.aruco 가 없으면 ImportError."""
    import cv2
    dict_name = dict_name or DICT_NAME
    if not hasattr(cv2, "aruco"):
        raise ImportError(f"cv2 {cv2.__version__} 에 aruco 가 없다 (opencv-contrib 필요)")
    ar = cv2.aruco
    dic = ar.getPredefinedDictionary(getattr(ar, dict_name))
    if hasattr(ar, "ArucoDetector"):                       # OpenCV 4.7+
        p = ar.DetectorParameters()
        p.cornerRefinementMethod = ar.CORNER_REFINE_SUBPIX
        det = ar.ArucoDetector(dic, p)
        run = lambda g: det.detectMarkers(g)
    else:                                                  # OpenCV 4.5 (젯슨 ROS humble 의 python3-opencv)
        p = ar.DetectorParameters_create()
        p.cornerRefinementMethod = ar.CORNER_REFINE_SUBPIX
        run = lambda g: ar.detectMarkers(g, dic, parameters=p)

    def detect(bgr):
        g = bgr if bgr.ndim == 2 else (0.114 * bgr[..., 0] + 0.587 * bgr[..., 1] + 0.299 * bgr[..., 2]).astype(np.uint8)
        corners, ids = run(np.ascontiguousarray(g))[:2]
        if ids is None:
            return []
        return [(int(i), np.asarray(c, float).reshape(4, 2)) for i, c in zip(np.asarray(ids).ravel(), corners)]
    detect.version = cv2.__version__
    detect.dict_name = dict_name
    return detect


# ── 네 모서리 -> 자세 ────────────────────────────────────────────────────
def _rodrigues(w):
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def marker_obj(size):
    h = size / 2.0             # OpenCV 모서리 순서: 왼위, 오른위, 오른아래, 왼아래. 마커 x 오른쪽, y 위, z 카메라 쪽
    return np.array([[-h, h, 0.0], [h, h, 0.0], [h, -h, 0.0], [-h, -h, 0.0]])


def _proj(K, R, t, X):
    fx, fy, cx, cy = K
    pc = X @ R.T + t
    return np.stack([fx * pc[:, 0] / pc[:, 2] + cx, fy * pc[:, 1] / pc[:, 2] + cy], 1)


def marker_pose(corners, K, size=MARKER_M, iters=15):
    """(R 카메라<-마커, t 카메라 기준 마커 가운데 m, 재투영 오차 px)"""
    fx, fy, cx, cy = K
    X = marker_obj(size)
    xn = np.stack([(corners[:, 0] - cx) / fx, (corners[:, 1] - cy) / fy], 1)
    A = []
    for (Xo, Yo, _), (u, v) in zip(X, xn):
        A.append([Xo, Yo, 1, 0, 0, 0, -u * Xo, -u * Yo, -u])
        A.append([0, 0, 0, Xo, Yo, 1, -v * Xo, -v * Yo, -v])
    Hm = np.linalg.svd(np.array(A))[2][-1].reshape(3, 3)
    lam = (np.linalg.norm(Hm[:, 0]) + np.linalg.norm(Hm[:, 1])) / 2.0
    Hm = Hm / lam
    if Hm[2, 2] < 0:                                     # 마커가 카메라 앞 (t_z > 0)
        Hm = -Hm
    r1, r2, t = Hm[:, 0], Hm[:, 1], Hm[:, 2]
    R0 = np.stack([r1, r2, np.cross(r1, r2)], 1)
    U, _, Vt = np.linalg.svd(R0)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        R = U @ np.diag([1, 1, -1]) @ Vt
    # 가우스-뉴턴 (회전 벡터 + 이동, 수치 야코비)
    for _ in range(iters):
        r0 = (_proj(K, R, t, X) - corners).ravel()
        Jm = np.zeros((8, 6))
        for k in range(6):
            dv = np.zeros(6)
            dv[k] = 1e-6
            Rk = _rodrigues(dv[:3]) @ R
            Jm[:, k] = ((_proj(K, Rk, t + dv[3:], X) - corners).ravel() - r0) / 1e-6
        step = np.linalg.lstsq(Jm, -r0, rcond=None)[0]
        R = _rodrigues(step[:3]) @ R
        t = t + step[3:]
        if np.linalg.norm(step) < 1e-9:
            break
    err = float(np.sqrt(np.mean(np.sum((_proj(K, R, t, X) - corners) ** 2, 1))))
    return R, t, err


# ── 몸통 기준 골 ─────────────────────────────────────────────────────────
def to_body(R_cm, t_cm, cam_p, cam_R):
    """카메라 기준 마커 자세 -> 몸통 기준 (가운데 P, 마커 축 3x3 열 = x 오른쪽, y 위, z 로봇 쪽)"""
    return cam_p + cam_R @ t_cm, cam_R @ R_cm


def seam_from_markers(obs, up, rise=None, along=None):
    """obs: {id: [(P 몸통, Rb 몸통), ...]} (여러 영상·방향에서 모은 것), up: 몸통 기준 위 (IMU 중력 반대, 단위).
    rise: 숫자 또는 {id: m} (없으면 전역 RISE), along: {id: m} (없으면 전역 ALONG).
    -> (결과 dict 또는 None, 이유)"""
    up = np.asarray(up, float) / np.linalg.norm(up)
    along = ALONG if along is None else along
    pts, nrm, spread = {}, {}, {}
    for i, lst in obs.items():
        if not lst:
            continue
        P = np.array([p for p, _ in lst])
        Pm = np.median(P, 0)
        spread[i] = float(np.max(np.linalg.norm(P - Pm, axis=1))) if len(P) > 1 else 0.0
        pts[i] = Pm - rise_of(i, rise) * up          # 골 위의 점
        n = np.median(np.array([-R[:, 2] for _, R in lst]), 0)    # 벽 안쪽(로봇에서 먼 쪽)
        nrm[i] = n / np.linalg.norm(n)
    if not pts:
        return None, "마커가 안 보인다"
    info = {"ids": sorted(pts), "spread_mm": {i: round(v * 1000, 1) for i, v in spread.items()}}
    if len(pts) >= 2:
        a, b = sorted(pts)[:2]
        Sa, Sb = pts[a], pts[b]
        if a in along and b in along:          # 알려진 좌우 위치로 정렬 (a 가 더 왼쪽이 되게)
            if along[a] < along[b]:
                a, b, Sa, Sb = b, a, Sb, Sa
        d = Sb - Sa
        if d[1] < 0:
            d = -d
        dl = np.array([d[0], d[1]]) / max(1e-9, math.hypot(d[0], d[1]))
        ex = np.array([dl[1], -dl[0]])
        c = 0.5 * (Sa + Sb)
        if a in along and b in along and abs(along[a] + along[b]) > 1e-9:     # 가운데가 두 마커 한가운데가 아닌 배치
            c = Sa + (Sb - Sa) * (along[a] / (along[a] - along[b]))
        info.update(pair_mm=round(float(np.linalg.norm(Sb - Sa)) * 1000, 1), dz_mm=round(float(Sb[2] - Sa[2]) * 1000, 1),
                    from_="마커 2개 (두 점을 잇는 선)")
        # 참고: 법선으로 잰 방향과의 차이
        nm = (nrm[a] + nrm[b]) / 2.0
        info["normal_yaw_deg"] = round(math.degrees(math.atan2(nm[1], nm[0])), 2)
    else:
        i = next(iter(pts))
        n = nrm[i]
        ex = np.array([n[0], n[1]]) / max(1e-9, math.hypot(n[0], n[1]))
        ey = np.array([-ex[1], ex[0], 0.0])
        c = pts[i] - along.get(i, 0.0) * ey
        info.update(from_=f"마커 1개 (ID {i} 법선 — 방향 덜 정확)")
    yaw = math.atan2(ex[1], ex[0])
    return {"c": np.asarray(c, float), "yaw": float(yaw), "info": info}, None


def collect(detect, img, K, cam_p, cam_R, size=None, ids=None, max_err_px=2.0):
    """영상 한 장 -> {id: (P, Rb, 재투영오차, 픽셀 크기)} (ids 에 있는 것만)"""
    size = MARKER_M if size is None else size
    ids = IDS if ids is None else ids
    out = {}
    for i, cor in detect(img):
        if ids and i not in ids:
            continue
        R, t, err = marker_pose(cor, K, size)
        if err > max_err_px or t[2] <= 0.05:
            continue
        P, Rb = to_body(R, t, cam_p, cam_R)
        side = float(np.mean(np.linalg.norm(np.roll(cor, -1, 0) - cor, axis=1)))
        out[i] = (P, Rb, err, side)
    return out


# ── 마커를 잘 보는 팔 자세 ───────────────────────────────────────────────
def view_pose(arm, pts, c=None, yaw=0.0, K=(418.26, 418.26, 326.03, 199.9), wh=(640, 400), q1=0.0,
              rmin=0.17, rmax=0.65, margin_px=45):
    """pts (N,3) 몸통 기준 마커 가운데들을 모두 화면 안에 넣는 3·4번 관절. 지그(c, yaw)와 안 부딪히는 것만.
    -> (q3, q4, 점수) 또는 None"""
    fx, fy, cx, cy = K
    g3 = np.arange(W.Q_LO[1], W.Q_HI[1], 0.04)
    g4 = np.arange(W.Q_LO[2], W.Q_HI[2], 0.04)
    G3, G4 = np.meshgrid(g3, g4, indexing="ij")
    Q = np.stack([G3.ravel(), G4.ravel()], 1)
    q5 = np.zeros((len(Q), 5))
    q5[:, 0], q5[:, 2], q5[:, 3] = q1, Q[:, 0], Q[:, 1]
    f = arm.frames(q5)
    cp = f["p4"] + np.einsum("nij,j->ni", f["R4"], arm.cam_p)
    cR = f["R4"] @ arm.cam_R
    v = np.asarray(pts, float)[None] - cp[:, None]
    pc = np.einsum("nkj,nji->nki", v, cR)
    r = np.linalg.norm(v, axis=2)
    z = np.maximum(pc[..., 2], 1e-6)
    u = fx * pc[..., 0] / z + cx
    w = fy * pc[..., 1] / z + cy
    m = np.minimum.reduce([u - margin_px, wh[0] - margin_px - u, w - margin_px, wh[1] - margin_px - w])
    ok = (pc[..., 2] > 0.05).all(1) & (m > 0).all(1) & (r > rmin).all(1) & (r < rmax).all(1)
    score = np.where(ok, m.min(1) - 200.0 * np.abs(r.mean(1) - 0.30), -np.inf)
    for k in np.argsort(-score)[:200]:
        if not np.isfinite(score[k]):
            break
        q3 = np.array([q1, Q[k, 0], Q[k, 1]])
        if c is not None and W.collision(arm, q3, np.asarray(c, float), yaw, margin=0.025)[0]:
            continue
        return float(Q[k, 0]), float(Q[k, 1]), float(score[k])
    return None


def marker_points(c, yaw, along=None, rise=None, up=(0, 0, 1)):
    """골 가운데 c·방향 yaw 에서 예상되는 마커 가운데들 (몸통 기준), ID 순서"""
    along = ALONG if along is None else along
    ex, ey = W.est_frame(yaw)
    up = np.asarray(up, float)
    return np.array([c + along[i] * ey + rise_of(i, rise) * up for i in sorted(along)])
