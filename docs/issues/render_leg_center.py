"""leg_center STL 을 PIL 만으로 그린다 (matplotlib 없음). 왼쪽: leg_center_LF 단독, 오른쪽: 몸통 + 실제 다리 링크와 겹쳐 보기."""
import math
import struct
import sys

from PIL import Image, ImageDraw, ImageFont

MESH = sys.argv[1]
OUT = sys.argv[2]


def load(name):
    d = open(f'{MESH}/{name}.STL', 'rb').read()
    n = struct.unpack('<I', d[80:84])[0]
    return [struct.unpack_from('<12f', d, 84 + 50 * i)[3:] for i in range(n)]


def rpy_mat(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr]]


def apply(tris, R, t):
    out = []
    for tr in tris:
        v = []
        for k in range(3):
            x, y, z = tr[3 * k:3 * k + 3]
            v += [R[i][0] * x + R[i][1] * y + R[i][2] * z + t[i] for i in range(3)]
        out.append(v)
    return out


I3 = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]


def mul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def render(groups, size, az, el, title, label_font):
    """groups: [(tris, rgb)]. 정사영 + 화가 알고리즘 + 평면 음영."""
    ca, sa, ce, se = math.cos(az), math.sin(az), math.cos(el), math.sin(el)

    def view(x, y, z):
        u = -sa * x + ca * y
        w = -ca * x - sa * y
        return u, ce * z - se * w, se * z + ce * w   # (화면 x, 화면 y, 깊이)
    faces = []
    for tris, col in groups:
        for tr in tris:
            p = [view(*tr[3 * k:3 * k + 3]) for k in range(3)]
            ax, ay, az_ = (p[1][i] - p[0][i] for i in range(3))
            bx, by, bz = (p[2][i] - p[0][i] for i in range(3))
            nx, ny, nz = ay * bz - az_ * by, az_ * bx - ax * bz, ax * by - ay * bx
            ln = math.sqrt(nx * nx + ny * ny + nz * nz) or 1
            shade = 0.35 + 0.65 * abs(nz / ln * 0.8 + ny / ln * 0.45)
            faces.append((sum(q[2] for q in p) / 3, p, tuple(min(255, int(c * shade)) for c in col)))
    xs = [q[0] for f in faces for q in f[1]]
    ys = [q[1] for f in faces for q in f[1]]
    W, H = size
    s = 0.86 * min(W / (max(xs) - min(xs)), (H - 60) / (max(ys) - min(ys)))
    cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
    img = Image.new('RGB', size, (250, 250, 250))
    dr = ImageDraw.Draw(img)
    for _, p, col in sorted(faces, key=lambda f: f[0]):
        dr.polygon([(W / 2 + (q[0] - cx) * s, (H + 40) / 2 - (q[1] - cy) * s) for q in p], fill=col)
    dr.text((14, 10), title, fill=(20, 20, 20), font=label_font)
    return img, s


font = ImageFont.truetype('/usr/share/fonts/truetype/nanum/NanumGothic.ttf', 20) \
    if __import__('os').path.exists('/usr/share/fonts/truetype/nanum/NanumGothic.ttf') else ImageFont.load_default()

# 공식 URDF 조인트 (rospider_real.urdf 와 같은 값)
LC_T = [0.10463, 0.050629, 0.016552]           # base -> leg_center_LF
COXA_R = rpy_mat(-0.0010803, -0.0010787, 0.78612)  # leg_center -> coxa (zero 자세)

ORANGE, GREY, BLUE = (235, 120, 40), (175, 180, 190), (70, 120, 210)

lc = load('leg_center_LF')
left, _ = render([(lc, ORANGE)], (640, 640), math.radians(-120), math.radians(25),
                 'leg_center_LF.STL 단독 (86,034 삼각형)', font)

# 오른쪽: 몸통 회색 + leg_center 6개 주황 + 실제 coxa_LF 파랑
right_groups = [(load('base_link'), GREY)]
LEGS = {'LF': (0.10463, 0.050629), 'LM': (0.011327, 0.073537), 'LR': (-0.082126, 0.050982),
        'RF': (0.10463, -0.050623), 'RM': (0.011327, -0.073531), 'RR': (-0.082126, -0.050977)}
for leg, (x, y) in LEGS.items():
    right_groups.append((apply(load(f'leg_center_{leg}'), I3, [x, y, 0.016552]), ORANGE))
right_groups.append((apply(load('coxa_LF'), COXA_R, LC_T), BLUE))
right, _ = render(right_groups, (760, 640), math.radians(-135), math.radians(35),
                  '몸통(회색) + leg_center 6개(주황) + 실제 coxa_LF 링크(파랑)', font)

img = Image.new('RGB', (1400, 700), (250, 250, 250))
img.paste(left, (0, 0))
img.paste(right, (640, 0))
d = ImageDraw.Draw(img)
d.text((14, 655), 'leg_center 질량 70.703 g = coxa 8.009 + femur 30.408 + tibla 32.286 g (공식 URDF, 다리 CAD 합과 정확히 같음)',
       fill=(150, 40, 20), font=font)
img.save(OUT)
print('saved', OUT)
