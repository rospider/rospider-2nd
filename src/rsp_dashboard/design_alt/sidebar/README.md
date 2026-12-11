# Demo view, glass sidebar layout (mock-up, 12/09)

A redesign of `web/demo.html` (the `/demo` page): the full-screen arm camera stays, and the information panels move into a
docked glass sidebar. **12/11 (user: "개선판으로 올려줘"): copied to `web/demo.html` + `web/assets/` and made the main page at `/`;** this folder keeps the mock server and the record.

Run it with made-up data (no robot, no ROS):

    python3 mock_server.py --bind <tailscale ip> --port 8090

The mock server gives `/state`, `/camera.jpg`, `/depth.jpg` and accepts `/cmd`, `/mode`, `/estop` like `dashboard_node.py`.
The camera frames are Isaac site frames, and the depth image is faked from them. Some servos are made warm or loaded on
purpose, so that every state colour shows.

## Decisions (with the user, 12/09)

| Decision | Why |
|---|---|
| Docked sidebar on the right (about 28% of the width), not panels floating in the four corners | User 12/09: the corner panels were too small. Panels that float over the camera can't grow without hiding it. |
| Four tabs: 센서 / 다리 / 진단 / 기록 | User's choice. STOP, the status, the mode buttons and the driving keys stay on screen whatever the tab. |
| The tab rail sits on the outer edge, with STOP at the top of it | STOP stays in the top-right corner even when the sidebar is folded (` key, or click the open tab). |
| Mode buttons are four plain buttons (기본자세 / 평지 보행 / 계단 보행 / 토크 해제), not numbered steps | User 12/09: "단계별 파이프라인이 아니라 그냥 누르면 되게". The current mode is marked green; a button that can't act now shows a lock and the reason; none is singled out as "next", so Enter no longer runs a step (it still confirms dialogs). |
| Depth or lidar can be swapped into the main view and back | User's choice, e.g. to look at the depth picture in front of stairs. The swap is animated with a View Transition where the browser has one. |
| The camera is shown whole (`contain`), with a blurred copy of the same picture behind everything | The sidebar narrows the main view, and filling it (`cover`) would crop about a third of the camera's width. The blurred copy also gives the glass panels their colour. Fold the sidebar and the picture fills the screen again. |
| Glassmorphism, as one recipe for every panel (tint, 22 px blur, top-edge highlight, soft drop shadow) | User 12/09: "글래스모피즘 적용". Panels over the sharp picture get a darker tint so text stays readable over bright walls. |
| Status chips joined into one capsule; hint, mode buttons and keys joined into one control dock | Before, there were seven separate floating pieces, and the eye had to go to five places. |
| The browser's `confirm`/`alert` replaced by a glass dialog and toasts | Dialogs that match the page, Enter to confirm. Robot log lines also show up as toasts. Esc is still the emergency stop everywhere, dialogs included. |
| Warm servo (60 to 67 °C) is amber, hot (68 °C and up) is red, the same in the map, the list and the alerts | Before, warm showed red on the map and as a warning in the alerts. |
| Font: Pretendard (OFL), self-hosted; icons: a Lucide subset (ISC) in `assets/icons.svg`, plus a drawn hexapod | The Jetson may have no internet, so nothing is loaded from outside. |
| Sizes follow the window (the root font scales from 14 to 19 px); below 1000 px, one column with a tab bar fixed to the bottom that holds STOP | User: "범용적으로". Laptop first, big monitor and tablet or phone should work too. |

Extra features: 전체 화면 (F), 지금 화면 저장 (P), 단축키 창 (?), a log filter, and on the 진단 tab, when each sensor
value last arrived. Hovering a row in the 다리 list highlights that joint in the drawing, and the other way round.
Links can open a given view: `?tab=legs|diag|log|sense`, `&main=depth|lidar`, `&fold=1`.

## Files

- `index.html`: markup only.
- `assets/app.css`: tokens (glass recipe, colours, motion), layout, states.
- `assets/app.js`: state polling, steps, driving, sidebar, feeds, lidar, legs. Same endpoints and keys as `web/demo.html`.
- `assets/ui.js`: icons, toasts, confirm dialog, motion helpers.
- `assets/fonts/`: Pretendard variable woff2 + `OFL.txt`. `assets/LUCIDE_LICENSE.txt`.

## Before it replaces web/demo.html (done 12/11)

`dashboard_node.py` serves only fixed paths today. It would need to serve `assets/` (CSS, JS, SVG, woff2 types; refuse
paths outside the folder, as `mock_server.py` does), and `setup.py` would need to install `web/assets/`.

Done 12/11: `dashboard_node.py` serves `/assets/<file>` from `web/assets/` (no `..` or absolute paths), `setup.py`
installs `web/assets/` and `web/assets/fonts/`. `/` is this page, `/demo` the same, the old control page `/control`.
