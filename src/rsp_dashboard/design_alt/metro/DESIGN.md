---
name: ROSpider 조종 (rsp_dashboard)
description: The robot's control page drawn as Seoul Metro wayfinding; its modes are stations on one line.
colors:
  navy: "#1d2b44"
  navy-rule: "#2a3a57"
  on-navy: "#ffffff"
  on-navy-muted: "#b8c4d8"
  ink: "#1d2b44"
  ink-2: "#44536a"
  ink-3: "#5f6b7e"
  wall: "#ffffff"
  rule: "#d3dae3"
  rule-2: "#b9c3cf"
  well: "#f3f5f8"
  screen: "#0f1828"
  line-1-blue: "#0052a4"
  line-2-green: "#00a84d"
  line-2-soft: "#a8dcbd"
  line-4-sky: "#00a5de"
  line-4-ink: "#00759f"
  line-5-purple: "#996cac"
  ok: "#00773a"
  warn: "#8a5800"
  bad: "#c21f18"
  warn-fill: "#f2a900"
  bad-fill: "#d7261e"
  ok-on-navy: "#63d993"
  warn-on-navy: "#ffc94d"
  bad-on-navy: "#ff8a7f"
typography:
  estop:
    fontFamily: "system-ui, Noto Sans KR, Apple SD Gothic Neo, Malgun Gothic, sans-serif"
    fontSize: "21px"
    fontWeight: 800
    letterSpacing: "0.02em"
  station-here:
    fontFamily: "system-ui, Noto Sans KR, Apple SD Gothic Neo, Malgun Gothic, sans-serif"
    fontSize: "20px"
    fontWeight: 700
    letterSpacing: "-0.01em"
  station:
    fontFamily: "system-ui, Noto Sans KR, Apple SD Gothic Neo, Malgun Gothic, sans-serif"
    fontSize: "18px"
    fontWeight: 700
    letterSpacing: "-0.01em"
  tile-value:
    fontFamily: "system-ui, Noto Sans KR, Apple SD Gothic Neo, Malgun Gothic, sans-serif"
    fontSize: "16px"
    fontWeight: 700
    fontFeature: "tnum"
  plate:
    fontFamily: "system-ui, Noto Sans KR, Apple SD Gothic Neo, Malgun Gothic, sans-serif"
    fontSize: "14px"
    fontWeight: 700
  body:
    fontFamily: "system-ui, Noto Sans KR, Apple SD Gothic Neo, Malgun Gothic, sans-serif"
    fontSize: "13px"
    fontWeight: 400
    lineHeight: 1.4
    fontFeature: "tnum"
  small:
    fontFamily: "system-ui, Noto Sans KR, Apple SD Gothic Neo, Malgun Gothic, sans-serif"
    fontSize: "12px"
    fontWeight: 500
    lineHeight: 1.3
  label:
    fontFamily: "system-ui, Noto Sans KR, Apple SD Gothic Neo, Malgun Gothic, sans-serif"
    fontSize: "11px"
    fontWeight: 400
  log:
    fontFamily: "ui-monospace, D2Coding, monospace"
    fontSize: "11px"
    lineHeight: 1.5
rounded:
  tag: "4px"
  control: "5px"
  key: "6px"
  pill: "99px"
  dot: "50%"
spacing:
  xs: "3px"
  sm: "6px"
  md: "8px"
  lg: "12px"
  band-edge: "16px"
components:
  sign-band:
    backgroundColor: "{colors.navy}"
    textColor: "{colors.on-navy}"
  sign-tile:
    backgroundColor: "{colors.navy}"
    textColor: "{colors.on-navy}"
    typography: "{typography.tile-value}"
    padding: "7px 14px"
    width: "118px"
  estop:
    backgroundColor: "{colors.bad-fill}"
    textColor: "{colors.on-navy}"
    typography: "{typography.estop}"
    padding: "6px 20px"
    width: "178px"
  estop-on:
    backgroundColor: "{colors.wall}"
    textColor: "{colors.bad}"
  status-pill:
    backgroundColor: "{colors.wall}"
    textColor: "{colors.ink}"
    rounded: "{rounded.pill}"
    padding: "2px 10px 2px 8px"
  status-pill-bad:
    backgroundColor: "{colors.bad-fill}"
    textColor: "{colors.on-navy}"
    rounded: "{rounded.pill}"
  station:
    textColor: "{colors.ink}"
    typography: "{typography.station}"
    rounded: "{rounded.key}"
    padding: "0 6px 3px"
  station-here:
    textColor: "{colors.ink}"
    typography: "{typography.station-here}"
  station-closed:
    textColor: "{colors.ink-3}"
  badge-here:
    backgroundColor: "{colors.navy}"
    textColor: "{colors.on-navy}"
    rounded: "{rounded.tag}"
    padding: "1px 6px"
  badge-next:
    textColor: "{colors.line-1-blue}"
    rounded: "{rounded.tag}"
    padding: "0 5px"
  sign-plate:
    backgroundColor: "{colors.wall}"
    textColor: "{colors.ink}"
    typography: "{typography.plate}"
    padding: "7px 12px 6px"
  switch-option:
    backgroundColor: "{colors.wall}"
    textColor: "{colors.ink-2}"
    rounded: "{rounded.control}"
    padding: "2px 10px"
  switch-option-selected:
    backgroundColor: "{colors.navy}"
    textColor: "{colors.on-navy}"
  drive-key:
    backgroundColor: "{colors.wall}"
    textColor: "{colors.ink}"
    rounded: "{rounded.key}"
    height: "44px"
  drive-key-down:
    backgroundColor: "{colors.line-1-blue}"
    textColor: "{colors.on-navy}"
  alert:
    backgroundColor: "{colors.wall}"
    textColor: "{colors.ink-2}"
    typography: "{typography.small}"
    rounded: "{rounded.control}"
    padding: "5px 10px"
  mode-strip:
    backgroundColor: "{colors.well}"
    textColor: "{colors.ink-2}"
    rounded: "{rounded.control}"
    padding: "5px 10px"
  camera-screen:
    backgroundColor: "{colors.screen}"
    textColor: "{colors.on-navy}"
    rounded: "{rounded.tag}"
  camera-tag:
    backgroundColor: "{colors.wall}"
    textColor: "{colors.ink}"
    rounded: "{rounded.tag}"
    padding: "1px 8px"
---

# Design System: ROSpider 조종 (rsp_dashboard)

## Overview

**Creative North Star: "The Station Platform"**

The control page is a subway platform for the robot. A deep navy sign band runs across the top, like the overhead sign at a station: name, overall state, the live numbers, and the emergency stop at the far right. Under it the robot's modes are drawn as a metro line with four stations (힘 빠짐, 기본자세, 평지 보행, 계단 보행). The current station is ringed, the next one carries a "다음 역" badge, and a closed one is dimmed with a short reason under its name ("먼저 기본자세"). You go to a mode by clicking its station. Everything else (cameras, lidar, motor map, alerts, driving pad, log) sits below on a white station wall in flush regions, each headed by a small sign plate in its subsystem's line colour.

The world is Seoul Metro wayfinding: white ground, navy sign band with white type, one line colour per subsystem, a plain sans in a tight scale, tabular numerals. It replaced a dark GitHub-style dashboard of equal grey panels with a button bar. The page is dense (one screen at 1280 x 720, no scrolling) because it is an operating surface. It must also read from about one metre away for an onlooker at a demo, which is why the sign band and the route line carry the largest type.

State colours (red, amber) appear only where they mean something, and always next to words. Colour is never the only carrier of state.

**Key Characteristics:**
- Navy sign band on top, route line under it, white wall below.
- One line colour per subsystem, used as a ring badge and a rule: legs = line 2 green, sensors = line 4 sky blue, arm = line 5 purple, primary action and driving = line 1 blue.
- Flat, flush regions separated by 1 px rules; no cards, no shadows except the drive keys' slight lift.
- Korean copy in short plain sentences; every state has a word.
- The only ambient motion is the moving dashed segment on the route line.

## Colors

A white wall and a navy sign, with four saturated metro line colours and two state colours held in reserve.

### Primary
- **Line 1 Blue** (line-1-blue): the action colour. Focus outlines, the "다음 역" badge outline, station hover, held drive keys, the selected speed, command meters, the driving region's plate. If it acts or is being acted on, it is line 1 blue.
- **Line 2 Green** (line-2-green): legs. The route line itself, the station rings, the motor region's plate, the "정상" dot in the status pill. Its soft tint (line-2-soft) is only the gap colour in the moving dashed segment.

### Secondary
- **Line 4 Sky** (line-4-sky): sensors. The plates of the camera and lidar regions. Its darker ink (line-4-ink) draws lidar points on white, where the bright sky blue is too light.

### Tertiary
- **Line 5 Purple** (line-5-purple): the arm. Reserved for the arm's own region and badges when the arm gets one. Today only a pale tint of it (#cdb9d6) draws the arm's spine in the motor map.

### Neutral
- **Sign Navy** (navy): the sign band, the "이번 역" badge, the ring around the current station, selected switch options, the robot marker on the lidar map. Body ink uses the same value (ink), so the page reads as one sign system.
- **Band Rule** (navy-rule): the 1 px dividers between tiles inside the sign band.
- **White on Navy** (on-navy) and **Muted on Navy** (on-navy-muted): values and labels inside the band.
- **Ink 2** (ink-2) and **Ink 3** (ink-3): secondary text and closed-station text.
- **Station Wall** (wall): the page ground and every region. Regions are not tinted.
- **Rule** (rule) and **Rule 2** (rule-2): region dividers and control borders; rule-2 is also the "no data" grey (closed station rings, stopped line, log plate, missing servo values).
- **Well** (well): recessed fills: the mode strip, the locked drive pad, switch hover.
- **Screen** (screen): the dark camera screens set into the white wall.

### State
- **Danger** (bad-fill for fills, bad for text on white, bad-on-navy for text in the band): emergency stop, lost link, "위험" pill, danger alerts.
- **Caution** (warn-fill for fills and rings, warn for text on white, warn-on-navy in the band): warnings, the caution ring on the 힘 빠짐 station.
- **Fine** (ok for text on white, ok-on-navy in the band): good values and live ages.

Alert backgrounds are pale tints with a matching border: danger #fdeceb / #eba6a0, caution #fff5dc / #e6c16a, info #ebf2fa / #aac5e6, fine #e7f5ec / #9dd4b2.

### Data scales (canvas and images)
- Servo load and temperature: green #00a84d to amber #f2a900 to red #d7261e, linear in two halves (`colour()` in the page). No value = #dfe4ea with a rule-2 outline.
- Depth: the camera's own colour map, near = red to far = dark violet (#7a0403, #e4460a, #fbb938, #a4fc3c, #1ae4b6, #4686fb, #30123b), shown as a strip in the depth view's footer with the near and far distances.
- Lidar: grid rings in rule, points in line-4-ink (rule-2 when stale), a 40 cm danger disc in bad-fill at 10 % opacity, the nearest-obstacle ray dashed in caution amber (danger red under 40 cm).

### Named Rules
**The One Line, One Subsystem Rule.** Each subsystem owns exactly one metro line colour. A line colour never decorates something outside its subsystem, and a new subsystem takes a new line colour (line 3 orange, line 6 brown, ...) rather than reusing one.

**The Words With Colour Rule.** Red and amber appear only on a state that is actually bad or cautionary, and always beside text that says so ("위험", "배터리 낮음 10.9 V", "먼저 기본자세"). A coloured dot without a word is not a state.

**The Three Inks For State Rule.** Each state colour has a fill value, a text-on-white value and a text-on-navy value. Use the one made for the ground it sits on; do not put bad-fill text on white or bad text on navy.

## Typography

**Body Font:** the platform Korean sans: `system-ui, "Noto Sans KR", "Apple SD Gothic Neo", "Malgun Gothic", sans-serif`.
**Mono Font:** `ui-monospace, "D2Coding", monospace`, only for the log.

**Character:** one plain sans for everything, bold for names and values, regular for explanations. It is the platform font because the page must work offline as one HTML file with no external fonts (the Jetson may have no internet). A later step may embed a subset of Seoul Metro's own face, 서울남산체, as base64 in the file; until then the platform Korean sans stands in for it.

### Hierarchy
- **E-stop** (800, 21px, +0.02em): the emergency stop label only.
- **Station, current** (700, 20px, -0.01em): the name of the station the robot is at. Brand name in the band uses the same size.
- **Station** (700, 18px, -0.01em): other station names.
- **Tile value** (700, 16px, tabular): the live numbers in the sign band.
- **Plate** (700, 14px): region headings (sign plates); also the drive pad's locked message.
- **Body** (400, 13px, 1.4, tabular): base text, alert titles, mode strip title, route notes.
- **Small** (500, 12px, 1.3): station sub-lines, alert explanations, plate right-hand info, switch options, camera tags.
- **Label** (400 to 700, 11px): tile labels, table, legend, key captions, badges, command meters, hints.
- **Log** (11px mono, 1.5): log lines, timestamps in ink-3.

The ramp is tight, about 1.2 between steps (11, 13, 16, 18 to 20). Numbers are tabular everywhere (`font-variant-numeric: tabular-nums` on body) so live values do not jitter.

### Named Rules
**The Distance Reading Rule.** The sizes above 14px are spent only on what an onlooker must read from a metre away: the robot's name, the live state numbers, the station names and the emergency stop. Regions below stay at 11 to 14px.

**The No Uppercase Rule.** Korean copy has no case; Latin labels (Esc, Space, LF, RM) stay as written. Do not add letter-spaced uppercase labels or kicker lines above headings.

## Layout

The page is a column of three bands filling the viewport with `overflow: hidden`:

1. **Sign band** (navy, full width): brand block with the status pill, then label/value tiles (연결, 배터리, 다리를 움직이는 것, 자세, 가장 가까운 장애물, 보행 정책) divided by 1 px navy-rule lines, a flexible gap, and the emergency stop flush to the right edge and full band height.
2. **Route line** (white, full width, rule below): four equal columns, one station centred in each; segments of 8px run between the station centres at the dot height.
3. **Main grid**: columns `1fr 1fr 336px`, rows `1.12fr 1fr`. The arm cameras span the two left columns in the first row; lidar and motor map sit side by side in the second row; the right rail spans both rows and stacks alerts (at most 30 % of the rail, scrolling), the driving region (natural height) and the log (the rest).

Regions are flush: no gap between them, only a 1 px rule on their right and bottom. Inside, the rhythm is 12px horizontal padding, 8px between controls, 5 to 6px inside small groups. Canvases fill their region and redraw at device pixel ratio on resize.

Below 1000px the page becomes one scrolling column: the band wraps, the emergency stop becomes a full-width bar at least 54px tall, station badges and route notes hide, the cameras take 60vw of height, lidar and motor regions 300px, the log 160px.

## Elevation & Depth

Flat. Depth comes from the navy band over the white wall, the dark camera screens set into the wall, and recessed wells (well fill) for the mode strip and the locked pad. Regions have no shadow and no radius.

### Shadow Vocabulary
- **Key lift** (`box-shadow: 0 1px 2px rgba(29,43,68,.12)`): drive keys at rest, so they read as pressable keys. Removed when held or locked.
- **Current-station ring** (`box-shadow: 0 0 0 3px #1d2b44`): the navy ring around the current station's dot. A ring, not a shadow.

### Named Rules
**The Flush Wall Rule.** Regions are areas of one white wall divided by rules, not cards floating on a background. Do not give a region a background tint, a radius or a shadow.

## Shapes

Circles and straight lines, as on a metro map. Station dots are white circles with a thick line-colour border (24px with a 5px border; the current station 32px with a 7px border and a navy ring). Region plates repeat the same mark small (14px circle, 4px border) before the heading text, and a 3px rule in the line colour under the plate. Line segments are square-ended bars.

Corners elsewhere are small and functional: 4px for tags and camera screens, 5px for alerts, switches and the mode strip, 6px for drive keys and station hover, a full pill for the status pill. Regions and the sign band have square corners.

## Components

### Sign band
- **Tiles:** label (11px, muted on navy), value (16px bold), sub-line (11px, muted). Values carry state through the on-navy state inks, with the word in the value itself ("연결됨 · 31 ms", "10.9 V · 29%", "6° 기울어짐"). Missing values show "—" in muted ink.
- **Battery bar:** 4px track at 18 % white under the value, filled in the value's state colour.
- **Status pill:** white pill with a 9px dot and one word: "정상" (green dot), "주의" (amber dot), "위험" (whole pill danger red, white dot), "연결 중" (grey dot).
- **Trial tag:** outlined 11px tag "시험 모드 · 서보 안 움직임" when the policy runs without moving servos.

### Emergency stop
- **Rest:** danger red block at the band's right edge, white "비상 정지" (21px, 800) with "Esc" below. Hover darkens to #b81d16. Focus: 3px white outline inset 5px.
- **Engaged:** white block with red text "비상 정지 중 / 눌러서 해제", pulsing to #ffe0dc once a second. Releasing asks for confirmation.

### Route line (signature component)
- **Stations:** buttons with the dot, name and a 12px sub-line. Sub-line says what the station does ("5초에 걸쳐 천천히", "느리게, 옆·회전 줄임") or, at the current station, what the robot is doing ("서 있음", "W 키로 걷기").
- **이번 역 / 다음 역 badges:** "이번 역" is white on navy; "다음 역" is line 1 blue outlined. Only the current and the suggested next station carry one.
- **Closed stations:** ink-3 name at 600, grey ring, sub-line gives the short reason; the full server reason is in the tooltip.
- **Caution station:** 힘 빠짐 has an amber ring; pressing it asks for confirmation first.
- **Hover:** pale blue (#eef4fb) background, dot grows to 1.18x and turns line 1 blue.
- **Segments:** line 2 green between station centres. While the robot moves between modes (standing up, settling), the segment it travels becomes a dashed green/soft-green bar that runs at 0.7 s per 28px toward the destination (reversed when settling). Emergency stop or lost link turns the whole line and all rings grey.
- **Route note:** a two-line centred note on the line ("기본자세로 가는 중 / 3초 남음", "운행 중지 / 비상 정지 중 · 해제해야 움직입니다"), red when it reports danger.
- **Flash:** pressing a drive key while walking is off pings the stations that would turn it on (border to line 1 blue, scale 1.3, three times).

### Region with sign plate
- **Plate:** 14px bold heading, the line-colour circle before it, a 3px line-colour rule under it across the region's full width. Right-hand info (12px, ink-2) and a segmented switch may sit on the plate. Line colours: cameras and lidar line 4, motors line 2, driving line 1, log rule-2 grey.
- **Body:** flush white, 12px side padding.

### Segmented switch
- **Style:** 1px rule-2 border, 5px radius, white options in 12px ink-2, divided by rule-2 lines.
- **Selected:** navy fill, white bold text (the speed switch uses line 1 blue for its selection). Hover: well fill.

### Alerts
- **Style:** stacked boxes, 5px radius, pale tint and border by level, bold 13px title in the level's text ink, 12px explanation saying what to do. Levels: danger, caution, info (line 1 blue), fine ("문제 없음").

### Drive pad
- **Mode strip:** well-filled line above the pad: bold state word in its state ink ("조종 가능", "보행 꺼짐", "비상 정지 중") and a plain explanation.
- **Keys:** 3 x 2 grid of 44px white keys (Q W E / A S D) plus a full-width 30px Space key; letter 17px bold, Korean caption 11px. Hover: line 1 blue border. Held: line 1 blue fill, white text.
- **Locked:** when the walking policy is off, keys go to well fill with hidden labels and a gate message covers the pad ("보행이 꺼져 있습니다 / 위 노선에서 평지 보행 역을 누르세요").
- **Meters:** 6px tracks with a centre tick; the command fills from the centre in line 1 blue; value right-aligned in tabular figures.
- **Hint:** 11px line with `kbd` keycaps (white, 1px rule-2 border, 2px bottom border).

### Camera screens
- **Screen:** dark (screen) inset with 4px radius, image contained. White tag top-left ("컬러", "깊이") with the age word ("실시간" green, "3초 전" amber, "없음" red).
- **Depth overlay:** white crosshair ring at the centre with the centre distance in a white label; a translucent navy footer with the colour scale, near and far distances and "가장 가까운 것".

### Motor map and table
- **Map:** body outline in well with a rule-2 border, legs as rule-2 polylines, joints as 17px circles filled on the load/temperature scale with a white outline; arm as a vertical chain of five numbered joints. Labels in ink, "앞" and "팔" in ink-2.
- **Table:** 11px, right-aligned numbers, sticky ink-2 header, rule lines; "—" in ink-3 for missing values; temperature cells in caution/danger ink past 60 / 68 °C.

## Do's and Don'ts

### Do:
- **Do** show the robot's modes as stations on the route line; add a new mode as a new station, not as a button elsewhere.
- **Do** give every closed station its reason in a few words under the name, with the full reason in the tooltip.
- **Do** use the subsystem's line colour for its region plate (circle plus 3px rule) and nothing else.
- **Do** pair every red or amber with words, and pick the state ink made for the ground (fill, on white, on navy).
- **Do** keep the emergency stop at the right end of the sign band, full band height, visible at every width.
- **Do** keep numbers tabular and units explicit (V, %, ms, m, cm, °, °C, m/s, °/s).
- **Do** stop all motion under `prefers-reduced-motion: reduce`.

### Don't:
- **Don't** build regions as tinted or shadowed cards on a grey ground; regions are flush areas of the white wall.
- **Don't** return to a dark theme of equal grey panels with a row of mode buttons.
- **Don't** animate anything for decoration. The moving dashed segment shows a mode change in progress; the engaged emergency stop pulses; the station ping answers a key press. Nothing else moves.
- **Don't** reuse a line colour for a second subsystem or as a generic accent.
- **Don't** load external fonts, scripts or images; the page is one offline HTML file.
- **Don't** add uppercase letter-spaced labels or kicker lines above headings.
