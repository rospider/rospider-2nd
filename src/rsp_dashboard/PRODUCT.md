# Product

The ROSpider control page (`rsp_dashboard`): the web page served by the robot itself (Jetson, port 8080)
from which the team stands the robot up, walks it on flat ground and on stairs, and watches its sensors.
Context for design work on this page (Impeccable skill, 2026-12-06). Facts confirmed by the user on 12/06
are marked (confirmed); the rest comes from the repository and the work so far.

## Platform

Desktop web browser on a laptop (1280 to 1440 px wide), opened over the lab Wi-Fi or Tailscale
(confirmed: indoor lab, laptop). Below 1000 px it falls back to one scrolling column.

## Stack

One static HTML file with inline CSS and JS (`web/index.html`), no external scripts, fonts or images: the
Jetson may have no internet. Served by `dashboard_node.py` (Python standard-library HTTP server), which also
provides `GET /state` (JSON, 5 Hz), `/camera.jpg`, `/depth.jpg`, `POST /cmd`, `/estop`, `/mode`.

## Users

- The team (2 to 3 students) driving and testing the robot: stand, walk, stairs, torque off, read sensors,
  find why something failed (battery, hot servo, servo error).
- Onlookers during demos (professors, reviewers, visitors) standing next to the laptop (confirmed). They must
  understand at a glance what the robot is doing and that it is safe.

## Product Purpose

Run a learned hexapod walking policy on the real robot safely and see what the robot senses while it does.
Later stages add navigation, seam tracking with the arm, voice and an LLM agent (docs/ARCHITECTURE.md
decision 14).

## Operating Context

- Indoor lab under ceiling light; the robot is on a stand or on the floor next to the desk.
- Sessions of 10 to 60 minutes; the battery (3S, 12.6 V full, 10.2 V empty) runs down within one session.
- One person drives with the keyboard (W A S D Q E held, 1 2 3 speed, Space stop, Esc emergency stop).
- Network latency over Tailscale ~20 to 40 ms.

## Capabilities and Constraints

Must stay (confirmed: "기능은 들어가 있어야 하고 이외에는 알아서 잘 변경"):
- Everything on one screen without scrolling at 1280 x 720 and up.
- Emergency stop always visible. Mode buttons: 기본자세 (5 s), 토크 해제 (confirm), 평지 보행, 계단 보행
  (same policy, lower speed limits); buttons that cannot act now show why.
- Hold-to-move driving pad and keys, speed 1/2/3, command meters; the pad is visibly locked while the
  walking policy is off.
- Status: link and round-trip ms, battery V and %, who drives the legs, tilt, nearest obstacle.
- Plain-Korean alerts with what to do, three levels (info, warning, danger).
- Arm colour camera and depth camera (side by side or one), depth colour scale, centre and nearest distance.
- Lidar map (front up) with the nearest obstacle; motor map of 18 leg + 5 arm servos (load / temperature /
  table); log.
- Korean copy.

## Accessibility & Inclusion

Readable from a standing onlooker's distance (~1 m) for the top status and the robot's mode; state never
by colour alone (text with every state colour).

## Open decisions

- Visual world: on 12/06 a "Seoul Metro route map" redesign was built and reviewed (design_alt/metro/), then
  reverted at the user's word ("이전 버전이 더 나은듯"). The live page is the earlier dark operator layout;
  it has no DESIGN.md. Ask before replacing it again.
