#!/usr/bin/env python3
"""계단 오르기 한 단계 (12/21 통합, mission.py 가 부름).

대시보드 웹 API 만 씁니다(rospider-rl mapping/real_1221/tools/go_stairs.py 와 같은 방식):
  GET  /state                 모드(ctl.mode), 배터리(battery.v/pct), IMU(imu.roll/pitch/yaw, 도), 나이(age.imu, 초)
  POST /mode {"do": ...}      walk_flat = r1i 강화학습 보행, stand = 기본자세 (기본자세에서만 walk_flat 가능)
  POST /cmd  {"vx","vy","wz"} 대시보드가 cmd_timeout 0.5 s 동안만 유지 -> 0.1 s 마다 다시 보냄

할 일: 기본자세에서 walk_flat 으로 바꾸고, 앞으로 --speed 로 걸으며 IMU yaw 를 시작 방향에 묶어 둡니다
(wz = kp × 방향 오차, ±0.3 rad/s). final-plan 7.3: 계단 모드 = 전진 + IMU 방향 유지, 계단 위에서는 스캔 안 씀.
final-plan 8.29(12/13): 실물이 0.07 m/s, 회전 0 으로 5~6 cm 세 단을 올랐지만 계단 위에서 왼쪽 35° 돌았음
-> 이번에 방향 유지를 붙임. 방향 유지 이득과 아래 종료 값들은 모두 실물 미확인.

yaw 는 /state 의 imu.yaw 를 씁니다(dashboard_node._imu 가 IMU 쿼터니언을 roll/pitch/yaw 도로 내놓음).
그래서 rclpy 구독이 필요 없고 컨테이너 밖에서도 돕니다.

끝내기(먼저 오는 것):
  1) 추정 거리(보낸 vx × 시간) >= --dist. odom 은 /state 에 없어 명령 적분만 씀(계단에서 미끄러지면
     실제는 덜 감 -> 더 안쪽으로 가는 쪽이라 안전 쪽).
  2) 피치가 오르막(|pitch - 시작 pitch| > --slope)을 거친 뒤 다시 평평(< --slope/2)해지고 --after-level 만큼 더 감.
     --min-dist 전에는 안 봄(단 사이 평평한 판에서 일찍 서지 않게).
멈춤(0 아닌 값 3): 기울기 --tilt-stop, IMU 1 s 끊김, yaw 오차 --yaw-stop, --timeout, Ctrl-C, 웹에서 모드 바꿈, HTTP 오류.
어떤 경우든 끝에는 0 명령을 보내고 기본자세(stand)로 둡니다.

돌려주는 값: 0 성공, 1 시작 점검에서 거부, 3 도중 멈춤.

--down: r1i 가 실물에서 내려간 기록이 문서에 없음(final-plan 의 '계단 내려와' 는 시뮬 nav 정책 task1~3/r1b,
rospider-rl README 의 4단 내려옴은 리플 정책 시뮬). 그래서 실물 미검증 -> --i-know 없으면 거부.

예:  python3 tools/jetson/climb_stairs.py --dry-run
     python3 tools/jetson/climb_stairs.py --yes --log /tmp/climb.csv
"""
import argparse
import csv
import json
import sys
import time
import urllib.error
import urllib.request

# 계단 세트장(rospider-rl mapping/real_1221 README, maps/stairs_1221.json): 판 0.30 m × 8 = 2.40 m,
# 아래 3 단(0.90 m) + 꼭대기 판 1.50 m. go_stairs.py 는 앞발 끝을 첫 모서리 0.20 m 앞(--gap)에 두고,
# 앞발 끝은 몸 중심보다 0.19 m 앞(--front)이라 출발 때 몸 중심은 첫 모서리 0.39 m 앞.
# 기본 거리 = 0.39 (출발 ~ 첫 모서리) + 0.90 (아래 3 단) + 0.40 (꼭대기 판 안쪽) = 1.69 -> 1.7 m.
# 꼭대기 판이 1.50 m 라 0.40 m 안쪽이면 뒷다리까지 판 위이고 앞쪽 끝까지 1.1 m 남음.
START_TO_EDGE = 0.20 + 0.19
STEPS_LEN = 3 * 0.30
INTO_TOP = 0.40
DEFAULT_DIST = round(START_TO_EDGE + STEPS_LEN + INTO_TOP, 1)

ap = argparse.ArgumentParser(description="대시보드 API 로 r1i 보행을 켜고 IMU 방향 유지로 계단을 오른다(끝나면 기본자세).")
ap.add_argument("--speed", type=float, default=0.07, help="전진 m/s (12/13 실물 3 단 오를 때 값)")
ap.add_argument("--dist", type=float, default=DEFAULT_DIST,
                help=f"추정 거리(명령×시간) 이만큼 가면 멈춤, m (기본 {DEFAULT_DIST} = 출발~첫 모서리 0.39 + 3 단 0.9 + 꼭대기 0.4)")
ap.add_argument("--timeout", type=float, default=60.0, help="걷기 최대 초")
ap.add_argument("--down", action="store_true", help="뒤로(내려가기) — 실물 미검증, --i-know 필요")
ap.add_argument("--i-know", action="store_true", help="--down 을 실물 미검증인 줄 알고 쓴다")
ap.add_argument("--dry-run", action="store_true", help="HTTP 를 보내지 않고 할 일만 출력")
ap.add_argument("--yes", action="store_true", help="확인 질문 생략")
ap.add_argument("--url", default="http://127.0.0.1:8080")
ap.add_argument("--log", default=None, help="CSV 로그 경로 (0.2 s 마다 t,vx,wz,yaw,pitch,roll,dist)")
ap.add_argument("--kp", type=float, default=1.0, help="방향 유지 이득 wz = kp × 오차(rad) (실물 미확인)")
ap.add_argument("--wz-max", type=float, default=0.3, help="wz 한계 rad/s")
ap.add_argument("--period", type=float, default=0.1, help="명령 주기 s (cmd_timeout 0.5 보다 짧게)")
ap.add_argument("--min-volt", type=float, default=11.1, help="배터리 이보다 낮으면 거부 (10.9 V 에서 보드 멈춘 기록)")
ap.add_argument("--tilt-stop", type=float, default=25.0, help="roll/pitch 이 넘으면 멈춤 도")
ap.add_argument("--yaw-stop", type=float, default=20.0, help="yaw 오차 이 넘으면 멈춤 도")
ap.add_argument("--slope", type=float, default=5.0, help="오르막으로 볼 pitch 변화 도 (실물 미확인)")
ap.add_argument("--min-dist", type=float, default=START_TO_EDGE + STEPS_LEN,
                help="피치 종료를 보기 시작하는 추정 거리 m (기본 1.29: 아래 3 단 끝)")
ap.add_argument("--after-level", type=float, default=0.25, help="평평해진 뒤 더 갈 거리 m (실물 미확인)")
a = ap.parse_args()

if a.down and not a.i_know:
    print("[거부] --down: r1i 가 실물에서 계단을 내려간 기록이 없음(실물 미검증). 알고 쓰려면 --i-know")
    sys.exit(1)
if not 0.0 < a.speed <= 0.15:
    print(f"[거부] --speed {a.speed}: 0 < speed <= 0.15 만 받음")
    sys.exit(1)
if a.period >= 0.5:
    print("[거부] --period 는 cmd_timeout 0.5 s 보다 짧아야 함")
    sys.exit(1)

VX = -a.speed if a.down else a.speed
LOG_DT = 0.2


def wrap(d):
    return (d + 180.0) % 360.0 - 180.0


class HttpFail(Exception):
    pass


def http(path, body=None):
    req = urllib.request.Request(a.url + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="GET" if body is None else "POST")
    try:
        with urllib.request.urlopen(req, timeout=2) as r:
            return json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:            # 409 등: 본문에 ok/why
        try:
            return json.loads(e.read() or b"{}")
        except ValueError:
            raise HttpFail(f"{path}: HTTP {e.code}")
    except (urllib.error.URLError, OSError, ValueError) as e:
        raise HttpFail(f"{path}: {e}")


def state():
    return http("/state")


def cmd(vx, wz):
    r = http("/cmd", {"vx": vx, "vy": 0.0, "wz": wz})
    if not r.get("ok"):
        raise HttpFail("/cmd 거절 (비상 정지?)")


def set_mode(do, wait_s):
    r = http("/mode", {"do": do})
    if not r.get("ok"):
        if state()["ctl"]["mode"] == do:
            return True
        print(f"  [{do}] 거절: {r.get('why')}")
        return False
    t0 = time.time()
    while time.time() - t0 < wait_s:
        if state()["ctl"]["mode"] == do:
            return True
        time.sleep(0.2)
    print(f"  [{do}] {wait_s:.0f} 초 안에 안 됨")
    return False


def finish(code, msg):
    """0 명령 -> 기본자세. 어떤 끝이든 여기로"""
    print(msg, flush=True)
    if a.dry_run:
        print("  (dry-run) 0 명령 5 번, POST /mode stand")
        sys.exit(code)
    for _ in range(5):
        try:
            cmd(0.0, 0.0)
        except HttpFail:
            pass
        time.sleep(0.05)
    try:
        m = state()["ctl"]["mode"]
        if m != "stand":
            ok = set_mode("stand", 15)
            print("  기본자세로 …", "됨" if ok else "확인 필요 (웹에서 기본자세)")
            if not ok and code == 0:
                code = 3
    except HttpFail as e:
        print(f"  기본자세 못 보냄 ({e}) — 웹에서 기본자세 / 비상 정지")
        code = code or 3
    sys.exit(code)


def ask(q):
    if a.yes:
        return True
    try:
        return input(q + " ").strip().lower() in ("y", "yes")
    except EOFError:
        return False


# ---------- dry-run ----------
if a.dry_run:
    print(f"(dry-run) {a.url}")
    print(f"  1) GET /state: 응답, 비상 정지 아님, IMU 나이 <= 1 s, 배터리 >= {a.min_volt} V, 모드 stand")
    print("  2) POST /mode walk_flat (r1i), 시작 yaw/pitch 기록")
    print(f"  3) {a.period:.2f} s 마다 POST /cmd vx={VX:+.3f} wz=clip({a.kp}×yaw오차, ±{a.wz_max})")
    print(f"     멈춤: 기울기 {a.tilt_stop}°, IMU 1 s 끊김, yaw 오차 {a.yaw_stop}°, {a.timeout:.0f} s, Ctrl-C, 모드 바뀜, HTTP 오류")
    print(f"     끝: 추정 거리 {a.dist} m, 또는 {a.min_dist:.2f} m 뒤 피치 오르막({a.slope}°)->평평 + {a.after_level} m")
    t_need = a.dist / a.speed
    print(f"     예상 {t_need:.0f} s" + (f"  ⚠️ --timeout {a.timeout:.0f} s 보다 김" if t_need > a.timeout else ""))
    print(f"  4) 0 명령 -> POST /mode stand" + (f", 로그 {a.log}" if a.log else ""))
    sys.exit(0)

# ---------- 1) 시작 점검 ----------
try:
    s = state()
except HttpFail as e:
    print(f"[거부] 대시보드 /state 응답 없음: {e}")
    sys.exit(1)
mode = s["ctl"]["mode"]
bat = s.get("battery") or {}
imu = s.get("imu") or {}
print(f"모드 {mode} | 배터리 {bat} | IMU {imu} | 비상정지 {s.get('estop')}")
if s.get("estop"):
    print("[거부] 비상 정지 중 — 웹에서 풀 것"); sys.exit(1)
if s["age"].get("imu") is None or s["age"]["imu"] > 1.0 or "yaw" not in imu:
    print(f"[거부] IMU 값이 안 들어옴 (나이 {s['age'].get('imu')})"); sys.exit(1)
if bat.get("v") is None or s["age"].get("battery", 99) > 5.0:
    print("[거부] 배터리 전압을 모름"); sys.exit(1)
if bat["v"] < a.min_volt:
    print(f"[거부] 배터리 {bat['v']} V < {a.min_volt} V (10.9 V/39 % 에서 보드 멈춘 기록) — 충전"); sys.exit(1)
if mode != "stand":
    print(f"[거부] 기본자세가 아님 ({mode}) — 웹에서 기본자세 뒤 다시"); sys.exit(1)
if abs(imu.get("roll", 0)) > 10 or abs(imu.get("pitch", 0)) > 10:
    print(f"[거부] 출발 자세가 기울어 있음 (roll {imu.get('roll')}, pitch {imu.get('pitch')})"); sys.exit(1)
if not ask(f"⚠️  r1i 보행으로 {'뒤로 내려간다' if a.down else '계단을 오른다'} ({a.dist} m, {a.speed} m/s). 주변 비었으면 y:"):
    print("취소"); sys.exit(1)

# ---------- 2) walk_flat ----------
try:
    if not set_mode("walk_flat", 10):
        finish(1, "[거부] walk_flat 이 안 됨")
    s = state()
except HttpFail as e:
    finish(3, f"[멈춤] HTTP 오류: {e}")
except KeyboardInterrupt:
    finish(3, "[멈춤] Ctrl-C")
yaw0, pitch0 = s["imu"]["yaw"], s["imu"]["pitch"]
print(f"시작 yaw {yaw0:+.1f}°, pitch {pitch0:+.1f}° — 걷기 시작", flush=True)

# ---------- 3) 걷기 ----------
logf = open(a.log, "w", newline="") if a.log else None
logw = csv.writer(logf) if logf else None
if logw:
    logw.writerow(["t", "vx", "wz", "yaw", "pitch", "roll", "dist"])
t0 = last = time.monotonic()
last_log = last_print = -1e9
dist = 0.0
phase, phase_t, level_at = "flat", None, None     # flat -> slope -> level
vx = wz = 0.0
code, msg = 3, "[멈춤] ?"
try:
    while True:
        now = time.monotonic()
        dist += abs(vx) * (now - last)
        last = now
        el = now - t0
        s = state()
        imu = s.get("imu") or {}
        if s["ctl"]["mode"] != "walk_flat":
            msg = f"[멈춤] 모드가 바뀜 ({s['ctl']['mode']}) — 웹에서 누른 것?"; break
        if s["age"].get("imu", 99) > 1.0 or "yaw" not in imu:
            msg = "[멈춤] IMU 1 s 끊김"; break
        yaw, pitch, roll = imu["yaw"], imu["pitch"], imu["roll"]
        if max(abs(roll), abs(pitch)) > a.tilt_stop:
            msg = f"[멈춤] 기울기 {a.tilt_stop:.0f}° 넘음 (roll {roll:+.0f}, pitch {pitch:+.0f})"; break
        err = wrap(yaw0 - yaw)
        if abs(err) > a.yaw_stop:
            msg = f"[멈춤] yaw 오차 {err:+.0f}° > {a.yaw_stop:.0f}°"; break
        if el > a.timeout:
            msg = f"[멈춤] {a.timeout:.0f} 초 넘음 (추정 {dist:.2f} m)"; break
        # 종료 1: 거리
        if dist >= a.dist:
            code, msg = 0, f"[끝] 추정 거리 {dist:.2f} m 도착 ({el:.0f} s)"; break
        # 종료 2: 피치 오르막 -> 평평 -> 조금 더 (0.5 s 계속될 때만 바꿈; 실물 미확인)
        dp = abs(pitch - pitch0)
        if phase == "flat" and dp > a.slope:
            phase_t = phase_t or now
            if now - phase_t > 0.5:
                phase, phase_t = "slope", None
                print(f"  {el:5.1f} s 오르막 시작 (pitch {pitch:+.1f}, {dist:.2f} m)", flush=True)
        elif phase == "slope" and dp < a.slope / 2 and dist >= a.min_dist:
            phase_t = phase_t or now
            if now - phase_t > 0.5:
                phase, level_at = "level", dist
                print(f"  {el:5.1f} s 평평해짐 ({dist:.2f} m) -> {a.after_level} m 더", flush=True)
        else:
            phase_t = None
        if phase == "level" and dist - level_at >= a.after_level:
            code, msg = 0, f"[끝] 꼭대기 평평 + {a.after_level} m ({dist:.2f} m, {el:.0f} s)"; break
        # 방향 유지 P 제어 (뒤로 갈 때도 같은 부호: wz 는 몸 회전)
        wz = max(-a.wz_max, min(a.wz_max, a.kp * err * 3.141592653589793 / 180.0))
        vx = VX
        cmd(vx, wz)
        if logw and now - last_log >= LOG_DT:
            last_log = now
            logw.writerow([f"{el:.2f}", f"{vx:.3f}", f"{wz:.3f}", yaw, pitch, roll, f"{dist:.3f}"])
        if now - last_print >= 1.0:
            last_print = now
            print(f"  {el:5.1f} s  {dist:4.2f} m  yaw오차 {err:+5.1f}°  wz {wz:+.2f}  pitch {pitch:+5.1f}  roll {roll:+5.1f}  [{phase}]",
                  flush=True)
        time.sleep(max(0.0, a.period - (time.monotonic() - now)))
except HttpFail as e:
    msg = f"[멈춤] HTTP 오류: {e}"
except KeyboardInterrupt:
    msg = "[멈춤] Ctrl-C"
finally:
    if logf:
        logf.close()
finish(code, msg)
