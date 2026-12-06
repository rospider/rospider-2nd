# Surface brief: control page (`web/index.html`)

Scope: the whole control page. Visitor mode: Operate. Audience: the team driving and testing the robot,
plus onlookers at demos (PRODUCT.md). Constraints: one screen at 1280 x 720 and up, single offline HTML
file, every function listed in PRODUCT.md kept, Korean copy.

## Direction contract

THESIS: The robot's modes are a line you travel, not a row of buttons. The page owns one idea: where the
robot is on its route (limp, stand, flat walk, stairs) and which stop it can go to next. It refuses the
category default of a dark grid of equal grey panels with a button bar.

OWN-WORLD: Seoul Metro wayfinding. White ground, deep navy (#1d2b44) sign band carrying white type, one
line colour per subsystem used as a badge and a line: legs = line-2 green, sensors = line-4 sky blue,
arm = line-5 purple, primary action = line-1 blue. System sans in a tight 1.2 scale, tabular numerals.
State colours (danger red, caution amber) only where they mean something, always with words.

STORY: At a glance the operator and an onlooker see whether the robot is safe, where it is on the route
and why a stop is closed ("먼저 기본자세"). The operator clicks the next station, holds W to walk, and
reads distance, tilt, battery and servo load without leaving the screen.

FIRST VIEWPORT: navy sign band (name, overall state, link, battery, tilt, nearest obstacle, emergency stop
at the far right). Under it the route line across the full width with four stations, the current one
ringed, closed ones dimmed with their reason. Below: colour + depth cameras (top, two columns), lidar and
motor map (bottom), right rail with alerts, the hold-to-move pad, the log.

FORM: Seoul Metro wayfinding, position 1 of 7 on the derived list (others: industrial safety signage,
KS technical drawing, weld inspection report, lab notebook grid, topographic trail map, departure board).
seed: none (unavailable)

FINISH: unreviewed and undocumented is unfinished; this build ends with the finish review, the verdict,
DESIGN.md, and every shipping raster carrying its provenance
