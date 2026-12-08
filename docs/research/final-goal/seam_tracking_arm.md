# Imitating weld seam tracking with a low-cost 5-DOF bus-servo arm and an RGB-D camera (as of November 2026)

Reading notes for the report writer:

- Items marked **(snippet)** come from a search-result summary only. The page itself was not opened, so treat the wording as unverified.
- Items without that mark were read from the page or PDF itself.
- Camera naming: the assignment calls the camera "Angstrong Aurora930". The Hiwonder wiki calls it "Deptrum Aurora 930 Series", and one search summary called it "Orbbec". I did not resolve this; the specs below are from the Hiwonder Aurora930 Pro wiki.

## 1. How industrial seam tracking works, and what an RGB-D camera can imitate

### Takeaway
Industrial seam tracking is dominated by a single laser line plus one camera (triangulation), which gives sub-millimetre profiles at close range. The ROSpider's camera is specified at 3 mm precision at 0.5 m and 8 mm accuracy at 1 m, so it can imitate the "scan first, then follow" workflow at millimetre-to-centimetre level, not real-time sub-millimetre correction.

### Cited Findings
- Visual sensing for robotic welding is divided into passive methods (camera only) and active methods (structured light combined with one or two cameras). Active methods are described as accurate and robust because the projected pattern resists welding interference; passive methods are described as having very low accuracy under welding interference. — [Wang, arXiv 2405.00685](https://arxiv.org/pdf/2405.00685)
- "The single laser line based SL method has been the most widely used method for seam tracking ... because of its high accuracy, low cost and simplicity of implementation." Existing methods track robustly only for simple shapes or single-layer, single-pass seams because they use one tracking point. — [Wang, arXiv 2405.00685](https://arxiv.org/pdf/2405.00685)
- The review's comparison table rates online seam tracking with a single laser line as: hardware 1 laser generator + 1 camera, low cost, 1 projection, high efficiency, low resolution, high accuracy. Offline path planning with active stereo (1 projector + 2 cameras) is rated medium to high accuracy. The table gives ratings, not millimetre values. — [Wang, arXiv 2405.00685](https://arxiv.org/pdf/2405.00685)
- Offline welding path planning reconstructs the whole weldment as a point cloud and then extracts the seam, which the review calls time-consuming and therefore offline only. — [Wang, arXiv 2405.00685](https://arxiv.org/pdf/2405.00685)
- A ±0.1 mm dimensional error is cited for line laser triangulation sensors; study conditions were not visible. **(snippet)** — [Search result set incl. MDPI Sensors 23(24) 9700](https://mdpi.com/1424-8220/23/24/9700)
- A 2025 review argues tracking performance is set mainly by sensing and actuation hardware rather than signal processing. **(snippet)** — [Int. J. Adv. Manuf. Technol. 2025](https://link.springer.com/article/10.1007/s00170-025-15357-6)
- Aurora 930 series specs: 3D structured light, working distance 30 to 300 cm, depth 640x400 (or 320x240) at 5 to 15 fps, depth accuracy 8 mm at 1 m, depth precision 3 mm at 0.5 m and 7 mm at 1 m, FOV 71 x 46 degrees, baseline 40 mm, RGB 640x400, USB 2.0, under 1.6 W average. — [Hiwonder Aurora930 Pro wiki](https://wiki.hiwonder.com/projects/Aurora930-Pro/en/latest/docs/1.Introduction_to_Depth_Camera.html)
- For comparison, a short-range consumer stereo camera (RealSense D405) is listed at +/-1.4% at 20 cm over a 7 to 50 cm range; a forum answer gives under 2% at 50 cm. It has no IR projector and works best on textured surfaces. **(snippet)** — [Framos](https://www.framos.com/en/intel-realsense); [RealSense community](https://support.realsenseai.com/hc/en-us/community/posts/9930103272467-D405-and-D435i)
- An RGB-D pipeline on a UR5 reached seam path RMSE of 0.37 mm (linear, 2 welds), 0.54 mm (linear, 10 welds) and 0.56 mm (curved); the camera model is not named. — [arXiv 2408.10710](https://arxiv.org/html/2408.10710v1)

### Inferences
- Pixel footprint at the 0.3 m minimum range: 71 degree horizontal FOV gives about 0.43 m width over 640 pixels, roughly 0.67 mm per pixel. Lateral (image-plane) localisation of a visible line is therefore better than depth localisation.
- Depth noise of triangulation sensors grows roughly with distance squared. Scaling 3 mm at 0.5 m gives roughly 1 mm at 0.3 m. This is an estimate, not a specification, and it applies to smooth surfaces; a narrow groove or butt gap will be smoothed out.
- Parts that can be imitated: (a) scan-then-plan offline path generation from a point cloud; (b) slow online lateral correction from the RGB image at 12 to 15 fps; (c) standoff control from depth. Parts that cannot: through-arc sensing (needs a welding arc and current measurement) and sub-millimetre groove profiling.
- A practical stand-in for the laser line is a high-contrast seam (tape line, marker line, or the dark gap between two plates) detected in RGB, with depth used only for the surface plane and standoff.
- Because the camera cannot measure closer than 0.3 m, the camera must look ahead of the tip or the scan must be taken from a retracted pose before the tip approaches.

### Gaps
- No source was found that tests the Aurora930 on seam-like features at 0.3 m. Precision at that distance needs a bench test.
- Millimetre accuracy figures for commercial laser seam trackers and for through-arc sensing were not read from a primary source. The ±0.1 mm figure is snippet-only.
- Through-arc sensing was not covered by any source I opened.

## 2. Open-source projects and papers for seam, line and edge extraction

### Takeaway
No ready-made ROS 2 Humble seam-extraction package was found. The usable material is ROS 1 or Jazzy code and papers whose pipelines (crop, voxel downsample, plane fit, plane intersection or edge points, line fit) are simple to re-implement with PCL or Open3D.

### Cited Findings

| Project | What it does | ROS | Licence | Notes |
|---|---|---|---|---|
| [thillRobot/seam_detection](https://github.com/thillRobot/seam_detection) | Crop, voxel downsample, RANSAC plane or tube fit, seam origin from the intersection of three planes or ICP to CAD; experimental TEASER registration | ROS 1 Noetic/Melodic, catkin | GPL-3.0 | Tested with RPLiDAR A2 on Aubo i5/i10 and a D435i; latest dated release v1.7, June 2023; 31 stars |
| [romi-lab/robotic-welding-demo](https://github.com/romi-lab/robotic-welding-demo) | ROS-to-Open3D conversion, groove detection by an asymmetry geometric feature, centreline ordering into a trajectory, multilayer planning for V grooves | ROS 1 Kinetic, Open3D 0.9 | Not stated | 13 commits; linked to the RA-L paper "Path Planning with Automatic Seam Extraction over Point Cloud Models for Robotic Arc Welding" |
| [CroboticSolutions/seam_ros2_pkg](https://github.com/CroboticSolutions/seam_ros2_pkg) | Welding cell with FANUC CRX-10iA, RealSense D435 or OAK-D, MoveIt 2, hand-eye calibration | ROS 2 Jazzy | Not stated | 8 commits, 2 stars; seam algorithm not described on the page |
| [hyeonukim/weld_planner](https://github.com/hyeonukim/weld_planner) | Reconstructs a workpiece from photos and finds a joint; ROS 2 bridge optional **(snippet)** | Optional | Not checked | |
| [PatilVrush/3D_Weld_Seam_Detection_and_Tracking_using_PCL_ROS_ANN](https://github.com/PatilVrush/3D_Weld_Seam_Detection_and_Tracking_using_PCL_ROS_ANN) | PCL seam detection with a neural network tracer **(snippet)** | Not confirmed | Not checked | Related: [indraneelpatil/3D-Weld-Seam-Tracking-using-PCL](https://github.com/indraneelpatil/3D-Weld-Seam-Tracking-using-PCL) |
| [pratch/weld-seam-3dgs](https://github.com/pratch/weld-seam-3dgs) | Appeared in search results; not opened **(snippet)** | Unknown | Not checked | |

- Coarse-to-fine multi-seam detection: FastSAM on the RGB image with keypoint prompts localises seams and crops the cloud; then pass-through filter, 3 mm voxel grid, KD-tree, region growing by curvature and angle, least-squares edge fit, and a 6-DOF path. Cropping cut processing from 33.51 s (81,730 points) to 10.54 s (10,356 points). No code released; video only. Assumes seams between C2-continuous surfaces. — [arXiv 2408.10710](https://arxiv.org/html/2408.10710v1)
- Point-cloud V-groove detection and 6-DOF trajectory generation from an RGB-D sensor; the abstract reports only "acceptable error" and links no code. — [arXiv 2004.12281](https://arxiv.org/abs/2004.12281)
- Edge and corner detectors for unorganised point clouds were proposed and applied to weld seam detection, compared against Harris 3D. **(snippet)** — [Search result set](https://arxiv.org/abs/2408.10710v1)
- Multi-view seam extraction that filters 3D points using edge cues from RGB images. **(snippet)** — [Multimedia Tools and Applications](https://link.springer.com/doi/10.1007/s11042-020-10138-7)
- Line-following stand-ins exist only for wheeled robots: OpenCV thresholding plus perspective correction on a camera image. **(snippet)** — [Isa1asN/line_following_robot_ros2](https://github.com/Isa1asN/line_following_robot_ros2); [chrisdalke/ros-line-follower-robot](https://github.com/chrisdalke/ros-line-follower-robot)
- The ROSpider course already contains "6.9 Autonomous Line Following" (ROS + OpenCV) and an app line-following mode; these are for the walking base, not the arm tip. — [ROSpider user manual](https://wiki.hiwonder.com/projects/ROSpider/en/jetson-nano-version/docs/1_ROSpider_User_Manual.html)

### Inferences
- The most transferable pipeline for a fillet (T) joint is two-plane RANSAC plus the plane-intersection line (thillRobot approach). For a butt joint or tape line the depth is nearly flat, so detect in RGB (threshold, skeletonise, order pixels) and project each pixel to 3D with the depth image and camera intrinsics.
- GPL-3.0 (thillRobot) and unlicensed repositories (romi-lab, CroboticSolutions) should be used as references for the method, not copied into the baseline repository, unless the licence terms are acceptable. A repository with no licence grants no reuse rights by default.
- FastSAM-style learned localisation is optional. On an 8 GB Orin Nano it competes for memory with the rest of the stack; classical colour or edge detection is enough for a tape or marker seam.
- The 10 s processing time reported for the coarse-to-fine method confirms that point-cloud seam extraction is a pre-scan step, not a per-frame step.

### Gaps
- No ROS 2 Humble seam-extraction package was found. Whether any exists under other keywords is unknown.
- PCL and Open3D documentation pages (boundary estimation, RANSAC, region growing) were not opened, so no doc URLs or version constraints for Humble/JetPack 6.2 are recorded.
- Licences of hyeonukim/weld_planner, PatilVrush, indraneelpatil and pratch repositories were not checked.
- No learned seam-detection model with released weights was verified.

## 3. From a 3D seam polyline to an arm trajectory

### Takeaway
Three MoveIt 2 routes exist in Humble: `computeCartesianPath` (offline waypoints), Pilz LIN/CIRC sequences (industrial-style constant-speed lines), and MoveIt Servo (real-time twist commands). For a 5-DOF arm, orientation must be relaxed: position-only IK for planning, or Servo's drift dimensions for servoing.

### Cited Findings
**Cartesian paths**
- `computeCartesianPath(waypoints, eef_step, jump_threshold, trajectory)` returns the fraction of the path achieved; the tutorial uses `eef_step` 0.01 (1 cm) and warns that `jump_threshold` 0.0 disables jump checking and can cause large unpredictable joint motion on real hardware. — [MoveIt Humble move_group tutorial](https://moveit.picknik.ai/humble/doc/examples/move_group_interface/move_group_interface_tutorial.html)
- "The speed of Cartesian plans cannot currently be set through the maxVelocityScalingFactor"; slowing them requires manual time parameterisation. — [MoveIt Humble move_group tutorial](https://moveit.picknik.ai/humble/doc/examples/move_group_interface/move_group_interface_tutorial.html)

**Pilz industrial motion planner**
- LIN interpolates translation linearly and rotation by slerp with a trapezoidal Cartesian velocity profile; CIRC makes an arc from a centre or interim point; PTP uses synchronised trapezoidal joint profiles. — [MoveIt Humble Pilz docs](https://moveit.picknik.ai/humble/doc/examples/pilz_industrial_motion_planner/pilz_industrial_motion_planner.html)
- It needs joint acceleration limits in `joint_limits.yaml` (not settable in the URDF) and Cartesian limits in `pilz_cartesian_limits.yaml`. — [MoveIt Humble Pilz docs](https://moveit.picknik.ai/humble/doc/examples/pilz_industrial_motion_planner/pilz_industrial_motion_planner.html)
- A `MotionSequenceRequest` chains segments with a `blend_radius` so the robot does not stop at intermediate points; action `/sequence_move_group`, service `plan_sequence_path`. If any segment fails, nothing executes. LIN and CIRC require zero start velocity. — [MoveIt Humble Pilz docs](https://moveit.picknik.ai/humble/doc/examples/pilz_industrial_motion_planner/pilz_industrial_motion_planner.html)

**MoveIt Servo**
- Inputs are `TwistStamped` (end-effector velocity) and `JointJog`, with fresh timestamps required; it must be started with `/servo_node/start_servo`. It works with JointTrajectoryController or JointGroupPosition/Velocity controllers and includes singularity and collision checking. — [MoveIt Humble Servo tutorial](https://moveit.picknik.ai/humble/doc/examples/realtime_servo/realtime_servo_tutorial.html)
- Servo is an inverse-Jacobian solver using an SVD pseudo-inverse, so non-square Jacobians (joint count other than 6) work. **(snippet)** — [moveit2 servo_tutorial.md](https://github.com/moveit/moveit2/blob/f2bb6967b1031d1264429a8c588717285c72305b/moveit_ros/moveit_servo/doc/servo_tutorial.md)
- For under-actuated robots Servo can give up one or more Cartesian dimensions ("drift dimensions") through a `ChangeDriftDimensions` service, keeping the arm near its path without jerky motion. — [PickNik white paper](https://picknik.ai/white-papers/2021-01-21-fast-visual-servoing-with-moveit.html)
- In the Humble source, `removeDriftDimensions` deletes the Jacobian rows of flagged dimensions; `drift_dimensions_` and `control_dimensions_` are ordered [x, y, z, roll, pitch, yaw]. **(snippet)** — [Humble servo_calcs.cpp](https://moveit.picknik.ai/humble/api/html/servo__calcs_8cpp_source.html)
- Pose tracking: plan large approach motions, then switch to Servo, which tracks a continuously updated target pose using three translation PIDs and one rotation PID; the example vision system runs at about 10 Hz. Servo decelerates near singularities and works best for small motions away from joint limits. — [PickNik white paper](https://picknik.ai/white-papers/2021-01-21-fast-visual-servoing-with-moveit.html)
- Users report Servo stalling near singularities and joint limits. **(snippet)** — [ROS Discourse](https://discourse.openrobotics.org/t/introducing-moveit-servo-in-ros-2/16411)

**5-DOF arms**
- A 5-DOF arm can specify at most 5 end-effector parameters; the KDL plugin's `position_only_ik: True` ignores orientation and can increase planning time. **(snippet)** — [ROS Answers 304964](https://answers.ros.org/question/304964/solved-5-dof-and-moveit-ik)
- A 5-DOF SO101 integration keeps the tool Z-axis direction, frees roll, and falls back to position-only moves; it is a custom layer, not a MoveIt feature. **(snippet)** — [openEuler embedded docs](https://pages.openeuler.openatom.cn/embedded/docs/build/html/master/features/embodied_ai/motion_planning/dof_kinematic_constraints.html)

**Hand-eye calibration and visual servoing libraries**
- easy_handeye2: samples robot and tracker poses from tf, solves with OpenCV hand-eye methods (Tsai-Lenz named), saves and republishes the result as tf; supports eye-in-hand with a fixed marker such as ArUco. Licence LGPL-3.0. The MoveIt-driven robot-movement GUI is work in progress and limited to Iron. Good results need large end-effector rotations, up to 90 degrees about each axis. — [easy_handeye2](https://github.com/marcoesposito1988/easy_handeye2)
- ViSP's ROS 2 interface has a `humble` branch (`visp_tk`, replacing the deprecated `vision_visp`); `visp_ros` and ViSP are listed as GPL-2.0. **(snippet)** — [lagadic/visp_tk](https://github.com/lagadic/visp_tk); [ROS index visp](https://index.ros.org/r/visp/)

**Vendor baseline**
- Hiwonder's ROSpider arm demos do not use MoveIt or a formal hand-eye calibration. They call `/arm_kinematics/set_pose_target`, publish `ServosPosition` to `/servo_controller` with a duration, and close the loop with image-space PIDs in a 20 ms cycle; depth-camera X/Y/Z offsets are tuned by hand. MoveIt 2 appears only as simulation (chapter 10.4). — [ROSpider chapter 8](https://wiki.hiwonder.com/projects/ROSpider/en/jetson-nano-version/docs/8_Robotic_Arm_Vision_Applications.html); [ROSpider user manual](https://wiki.hiwonder.com/projects/ROSpider/en/jetson-nano-version/docs/1_ROSpider_User_Manual.html)

### Inferences
- A seam on a surface needs position (3) plus tool-axis direction (2) = 5 constraints; roll about the tool axis is free. This matches a 5-DOF arm in principle, but a typical hobby arm (base yaw, three pitch joints, wrist roll) can only point the tool within the vertical plane through the base axis. Lateral torch tilt is therefore not controllable; expect to control position plus pitch only.
- The 90-degree rotation requirement of hand-eye calibration is hard to meet with a 5-DOF arm, so calibration quality will be limited. A fallback is to start from the CAD mounting transform and refine it by touching known points, as the vendor does with manual offsets.
- Recommended order of attempts: (1) scan, extract polyline, resample at 2 to 5 mm, solve position-only IK per waypoint with seeded continuity, time-parameterise at constant tip speed, send as one joint trajectory; (2) Pilz LIN sequence if its IK accepts the reduced-orientation goals; (3) Servo with roll/yaw drift dimensions for online correction.
- An IBVS loop like Hiwonder's colour tracking (PID on pixel error) is the cheapest online correction and already exists in the vendor code; it can be layered on a feed-forward path along the seam.
- GPL-2.0 (ViSP) and LGPL-3.0 (easy_handeye2) carry copyleft obligations to record before adopting them.

### Gaps
- Whether Pilz LIN works with a position-only or 5-DOF IK solver in Humble was not confirmed; the docs page does not say.
- The exact Humble service name for drift dimensions (the white paper says `ChangeDriftDimensions`) and Servo's default publish period were not read from the Humble docs.
- easy_handeye2's Humble compatibility is not stated in its README.
- ViSP documentation for IBVS/PBVS on reduced-DOF arms was not opened.
- No ros2_control hardware interface for Hiwonder bus servos was researched; MoveIt execution on the real arm depends on one. Any real-arm test is also outside the current no-motion rule for this robot.

## 4. Path-tracking accuracy and speed of hobby bus-servo arms

### Takeaway
I found no measured path-tracking data for Hiwonder bus-servo arms. Available evidence suggests millimetre-level error (roughly 1 to 2 mm or worse at the tip), dominated by backlash and encoder resolution rather than by perception.

### Cited Findings
- A research-grade low-cost arm (LoCoBot, Dynamixel-based) measured 0.33 to 0.58 mm repeatability under ISO 9283, with higher error at workspace extremes and gear backlash named as an error source. **(snippet)** — [PyRobot, arXiv 1906.08236](https://arxiv.org/pdf/1906.08236)
- A general guide states educational hobby-servo arms achieve about ±1 to 2 mm versus ±0.05 mm for industrial arms; no methodology given. **(snippet)** — [ThinkRobotics blog](https://thinkrobotics.com/blogs/indepths/robotic-arm-essentials-complete-guide-to-servo-based-manipulators-and-industrial-applications)
- A vendor guide estimates that 0.5 degrees of elbow backlash gives more than 2 mm tip error at 200 mm reach; a calculation, not a measurement. **(snippet)** — [Kpower](https://www.kpower.com/insight_bldc/7366.html)
- A hobbyist report says dead band and backlash usually exceed what calibration can correct in RC servos. **(snippet, anecdotal)** — [Parallax forum](https://forums.parallax.com/discussion/159868/the-rc-servo-position-accuracy-and-dead-band-blues)
- Budget positional servos are said to have 2 to 5 degrees of gear backlash; this is about PWM hobby servos, not bus servos. **(snippet)** — [Industrial Monitor Direct](https://industrialmonitordirect.com/blogs/knowledgebase/servo-robotic-arm-potentiometer-control-math-and-mechanical-design)
- SO-100 uses Feetech STS3215 bus servos with a 360-degree magnetic encoder and half-duplex serial bus; calibration checks the midpoint at 2048 ±50 counts. **(snippet)** — [Waveshare SO-ARM100 wiki](https://www.waveshare.com/wiki/SO-ARM100/101); [SO-ARM100 repo](https://github.com/TheRobotStudio/SO-ARM100)
- Hiwonder's own loops command the arm every 20 ms with a per-command duration, and the manual provides a servo deviation calibration procedure (read, adjust, download deviation). — [ROSpider chapter 8](https://wiki.hiwonder.com/projects/ROSpider/en/jetson-nano-version/docs/8_Robotic_Arm_Vision_Applications.html)

### Inferences
- Resolution floor: 0.24 degrees is 0.0042 rad, so one count moves the tip about 0.8 mm at 200 mm reach and about 1.3 mm at 300 mm. Straight lines will show staircase steps of this size before backlash is added.
- With several joints in series plus backlash, a realistic expectation is a few millimetres of path deviation. That is comparable to or worse than the camera's lateral resolution at 0.3 m, so the arm, not the camera, is likely the limiting factor.
- Techniques likely to help, in order of cost: send densely interpolated joint targets with matching move durations instead of sparse goals; move slowly at constant tip speed (order of 5 to 20 mm/s); traverse the seam in one direction and approach from a consistent side so backlash stays loaded; keep the elbow away from full extension; calibrate servo offsets; use the camera for closed-loop lateral correction.
- With the camera at 12 to 15 fps and bus position read-back sharing the same serial bus, a closed-loop bandwidth above a few hertz is unrealistic.

### Gaps
- No datasheet values were retrieved for HX-35H, HTS-20H or HX-12H (backlash, speed, baud rate, read-back rate). The 0.24 degree figure comes from the assignment.
- No published ISO 9283-style measurement of any Hiwonder arm or of the SO-100/SO-101 was found.
- Achievable command and read-back rate on the ROSpider's STM32 board is unknown and needs a read-only bench measurement.

## 5. Coordinating a six-legged base with the arm

### Takeaway
Research hexapods with arms use hierarchical whole-body controllers that adjust torso posture to enlarge the arm workspace. The ROSpider already exposes body height, pitch and twist through leg IK, so the simple options are to stand still on six legs while the arm tracks, or to shift body pose in steps between arm passes.

### Cited Findings
- A hexapod with a folding arm and a serial-parallel manipulator uses a hierarchical optimisation-based whole-body controller to coordinate legs and arms for wall, ceiling and floor installation tasks. **(snippet)** — [arXiv 2509.13595](https://arxiv.org/pdf/2509.13595)
- A leg-arm multiplexing hexapod uses online motion planning with a hierarchical-optimisation whole-body controller, performs operational-space end-effector control while walking, and optimises torso posture to enlarge the arm workspace. **(snippet)** — [ResearchGate 356207708](https://www.researchgate.net/publication/356207708_Design_and_Control_of_A_Novel_Leg-Arm_Multiplexing_Mobile_Operational_Hexapod_Robot)
- When two hexapod legs manipulate, the four supporting legs adjust body posture by bending and stretching; this enlarges workspace at the expense of accuracy and stability. **(snippet)** — [ResearchGate 272008001](https://www.researchgate.net/publication/272008001_Study_on_hexapod_robot_manipulation_using_legs)
- Posture adjustment should be done during the six-leg support phase. **(snippet)** — [Biomimetics 11(11) 795](https://doi.org/10.3390/biomimetics11110795)
- A learned controller on a non-hexapod platform uses torso height, roll and pitch as extra arm degrees of freedom to expand reach. **(snippet)** — [PAKE, arXiv 2607.11041](https://arxiv.org/pdf/2607.11041)
- HeLoM is hierarchical RL for hexapod loco-manipulation by pushing with body and limbs, not a dedicated arm. **(snippet)** — [arXiv 2509.23651](https://arxiv.org/html/2509.23651v2)
- ROSpider supports adjustable chassis height, body pitch and twist from the app and controller, a self-balancing mode, and course sections on leg inverse kinematics, walking height adjustment, trunk posture adjustment and body twisting (2.16 to 2.23). Walking posture is commanded on `/step_controller/cmd_param` and velocity on `/controller/cmd_vel`. — [ROSpider user manual](https://wiki.hiwonder.com/projects/ROSpider/en/jetson-nano-version/docs/1_ROSpider_User_Manual.html); [ROSpider chapter 8](https://wiki.hiwonder.com/projects/ROSpider/en/jetson-nano-version/docs/8_Robotic_Arm_Vision_Applications.html)

### Inferences
- Three coordination levels, in increasing difficulty: (1) stand on six legs, body fixed, arm tracks a seam within its reach; (2) "stop and shift": finish a segment, translate or tilt the body through leg IK with all feet planted, re-detect the seam, continue; (3) continuous body translation as a virtual prismatic joint while the arm tracks. Level 3 needs the body pose in the kinematic chain and synchronised timing, which the vendor stack does not provide.
- Walking while tracking is unrealistic for this hardware: gait-induced body oscillation is far larger than the millimetre tolerances involved, and the camera sits on the arm.
- With feet planted, body pose from leg IK is a kinematic estimate. Re-detecting the seam with the arm camera after each shift removes the need for accurate base odometry.
- Leg servos share the resolution and backlash limits of the arm, so body motion during a pass adds error; level 2 keeps the two error sources separate.

### Gaps
- All hexapod-with-arm research items are snippet-only; none was opened, and no quantitative workspace gain was found.
- No example of a hobby-class hexapod with an arm doing path tracking was found.
- ROSpider body translation range (how many centimetres the body can shift with feet planted) is not documented in the pages read.

## 6. Existing "welding simulation" or seam tracking demos on educational arms

### Takeaway
I found no public seam-tracking or welding-imitation demo for Hiwonder, Elephant Robotics, UFactory or LeRobot SO-100 arms. Hiwonder's nearest examples are colour tracking with the arm and line following with the base.

### Cited Findings
- ROSpider arm vision demos: colour tracking (`ros2 launch example color_track_node.launch.py`), ball kicking, navigation and transport, fall prevention, bridge crossing, object grasping (`track_and_grab.launch.py`), plus shape recognition and volume measurement sections. None follows a line with the arm tip. — [ROSpider chapter 8](https://wiki.hiwonder.com/projects/ROSpider/en/jetson-nano-version/docs/8_Robotic_Arm_Vision_Applications.html)
- In the colour tracking demo the arm continuously tracks a moving red block using `pid_y` and `pid_z` to centre it in the image. — [ROSpider chapter 8](https://wiki.hiwonder.com/projects/ROSpider/en/jetson-nano-version/docs/8_Robotic_Arm_Vision_Applications.html)
- Sibling Hiwonder arms (JetArm, ArmPi Ultra) have depth-camera application and MoveIt chapters. **(snippet)** — [JetArm docs](https://docs.hiwonder.com/projects/JetArm/en/jetarm-orin-nano/docs/17.ROS2_Robot_Arm_Depth_Camera_Application.html); [ArmPi Ultra docs](https://wiki.hiwonder.com/projects/ArmPi-Ultra/en/latest/docs/9.Robotic_Arm_Depth_Camera_Application.html)
- A teaching study had students program a Mitsubishi RV-2F-D to touch predetermined points as a welding-motion exercise. **(snippet)** — [UTHM PEAT](https://publisher.uthm.edu.my/periodicals/index.php/peat/article/download/21089/6579/124842)
- Commercial training: Seabery's augmented-reality welding simulator tracks torch angle, distance and speed, and Comau pairs it with the e.DO educational robot. **(snippet)** — [The Manufacturer](https://www.themanufacturer.com/articles/comau-and-seabery-unveil-cutting-edge-robotic-welding-training-to-expand-opportunities-and-promote-an-increasingly-skilled-workforce/)
- Low-cost ROS 2 + MoveIt 2 arm projects exist (G-ARM at EUR 171; a 6-DOF Jazzy arm with OpenCV sorting) but are pick-and-place, not line tracing. **(snippet)** — [G-ARM paper](https://link.springer.com/article/10.1007/s11042-025-20748-8); [EyadMzed/6-DOF-Robotic-Arm-using-ROS2](https://github.com/EyadMzed/6-DOF-Robotic-Arm-using-ROS2)

### Inferences
- The absence of public demos suggests the task is novel at this hardware class; the Seabery metrics (torch angle, standoff distance, travel speed) are a ready-made scoring scheme for an imitation demo.
- The vendor colour-tracking node is the closest starting point for online correction, and its topic and service names give the interface a seam-following node would need to reproduce.

### Gaps
- Searches for myCobot, UFactory xArm/Lite and SO-100 seam or welding demos returned nothing relevant; a video-platform search was not done, so demos may exist there.
- The last third of ROSpider chapter 8 (sections 8.8 and 8.9) and chapter 10.4 (MoveIt 2 simulation) were not read.
