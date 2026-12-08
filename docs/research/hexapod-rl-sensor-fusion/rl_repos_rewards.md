# 육족 RL 공개 저장소·보상·행동 구조 조사 (2026-11-15)

대상: ROSpider v4 (Isaac Lab 2.3.1 manager-based, rsl_rl 3.0.1 PPO, 18 Hz, 삼각보행 사전 + 잔차 0.5 rad).
목적: 열린 문제 4개(전방향 추종, 카메라/블라인드 균형과 미세조정 흔들림, 서보 발열, 몸 흔들림)에 바로 쓸 수 있는 근거를 모은다.

표시 규칙:
- **[열어 읽음]** = 저장소 파일이나 논문 본문을 직접 열어 확인한 내용. 가중치는 설정 파일 값을 그대로 옮겼다.
- **[초록/2차]** = 논문 초록, 검색 요약, README 주장만 본 내용. 수치는 검증하지 않았다.
- **[추정]** = 이 문서에서 계산하거나 추론한 것. 실험으로 확인하지 않았다.

저장소 메타데이터(라이선스, 마지막 push)는 2026-11-15에 GitHub API로 읽었다. "license=없음"은 저장소에 라이선스 파일이 없다는 뜻이고, 이 경우 코드를 가져다 쓸 권리가 없다(아이디어 참고만).

---

## 0. 결론 먼저

1. **문제 1(뒤·옆·호 주행)의 가장 유력한 구조 원인은 사전 보행이 명령 방향을 모른다는 점이다.** [열어 읽음: `walk_v3.py`]
   - 지금 사전 보행은 coxa 진폭만 `vx ∓ wz·0.25`로 바꾼다. **vy는 사전 보행에 전혀 들어가지 않는다.** 옆걸음은 전부 잔차가 만들어야 한다.
   - 잔차에는 `residual_l2 −0.05‖a‖²`와 `action_smoothness −1·‖Δa‖`가 걸려 있다. 사전 보행이 못 하는 동작을 잔차로 하면 그만큼 세금을 낸다. [추정] 옆걸음을 잔차로 만들 때 드는 벌점(대략 −1/s 안팎)이 옆 속도를 끝까지 맞췄을 때 얻는 추종 보상 증가분(약 +1.2/s)과 비슷한 크기다. 그래서 68 %에서 멈춘다고 본다.
   - 해결: 사전 보행을 **명령 조건부 발끝 궤적 + IK**로 바꾼다(2절 B-1). 행동 차원·관측 배치가 그대로라 v4 체크포인트를 이어 받을 수 있다.
   - 그 전에 1시간짜리 진단: **잔차 0(a=0)으로 사전 보행만** 7개 평지 명령에서 잰다. 사전 보행만으로도 호 주행이 앞으로 가면 원인은 보상/잔차 쪽, 아니면 사전 보행 쪽이다.
2. **공개 육족 RL 저장소 중 "명령 조건부 사전 보행 + 잔차"로 전방향을 한 것은 찾지 못했다.** 사전 보행을 쓰는 저장소(chenpeiting/spider, eigenbot, ShauryaSen, psu-LiBR)는 모두 전진(또는 전후)만 명령한다. 전방향을 시뮬에서 맞춘 저장소(Z.O.E., qorhvma/RLForHexapod, lrse PhantomX)는 사전 보행 없이 관절 절대 위치를 낸다.
   - 사족보행 쪽 근거: Lee et al. 2020 (Science Robotics)은 발끝 궤적 생성기가 **수직 들기만** 하고 수평 발 위치는 정책이 잔차로 낸다. 그래서 명령 방향과 무관하게 전방향이 된다. [열어 읽음: 논문 PDF S3절]
   - CPG-RL (Bellegarda & Ijspeert 2022)은 다리마다 방향 상태 φ를 두고 발끝 x, y를 `cos φ`, `sin φ`로 나눠 전방향을 만든다. [열어 읽음: arXiv HTML]
3. **문제 2(카메라/블라인드 균형)에 가장 직접 쓸 수 있는 것은 "두 선생 → 한 학생" 증류다.** qorhvma/RLForHexapod가 걷기 선생과 계단 선생을 env 표시로 골라 GRU 학생에 증류한다(rsl_rl Distillation). ROSpider에는 이미 선생 두 개가 있다: 3단계 `model_21578`(카메라 계단 0.92)과 1단계 `model_19580`(블라인드 56 mm 0.80). [열어 읽음]
4. **미세조정 흔들림의 한 원인: "lr 1e-5"는 실제 보폭을 묶지 못한다.** rsl_rl 3.0.1 adaptive 스케줄은 미니배치마다 lr을 ×1.5 / ÷1.5 하고 범위는 [1e-5, 1e-2]다. 5 epoch × 4 미니배치 = iteration당 20번 바뀌므로 1e-5에서 시작해도 KL이 작으면 한 iteration 안에 1e-2 근처까지 오를 수 있다(1.5^17 ≈ 990). 보폭을 정하는 것은 `desired_kl 0.01`이다. [열어 읽음: `rsl_rl/algorithms/ppo.py` v3.0.1]
   - 그리고 128대 평가의 표준오차가 ±0.04이므로 0.74~0.82의 흔들림 중 상당 부분은 측정 잡음이다(실험 문서에도 적혀 있음).
5. **발열: 지금 토크 벌점은 사실상 0이다.** Isaac Lab Spot의 `joint_torques_penalty`는 Σ τ²가 아니라 ‖τ‖(L2 노름)이고, 가중치 −5e-4다. 설계 문서 표의 "Σ τ²"는 잘못 적혀 있다. 평균 크기 −0.002/s로 추종 보상(약 +5/s)의 0.04 %다. [열어 읽음: Isaac Lab v2.3.1 `spot/mdp/rewards.py`, `docs/design/stairs-training.md` 12.3]
   - 또 ImplicitActuator의 `applied_torque`는 PhysX가 실제로 낸 토크가 아니라 근사값이다(Isaac Lab 소스 docstring). 토크 기반 보상을 키우려면 이 점을 알고 써야 한다.

---

## 1. 공개 육족 RL 저장소 (적용 가능성 순)

### 1.0 Isaac Lab 공식 육족 과제

- Isaac Lab v2.3.1 저장소 트리(1,817 파일)와 v3.0.0 트리(4,578 파일)에서 `hexapod|spider|phantom`을 찾았다. **없다.** v2.3.1의 보행 과제는 a1, anymal_b/c/d, cassie, digit, g1, go1, go2, h1, spot뿐이다. [열어 읽음: GitHub tree API]
- 반(半)공식이라 할 만한 것은 psu-LiBR의 Isaac Lab 포크(1.6)가 `isaaclab_tasks/.../velocity/config/hexapod/`에 넣은 과제 정도다. NVIDIA가 관리하는 것은 아니다.

### 1.1 sim-daas/hexasim + sim-daas/hexapod-noetic (PhantomX Mark IV) — 가장 성숙한 실물 경로

- URL: https://github.com/sim-daas/hexasim , 배포 https://github.com/sim-daas/hexapod-noetic
- license=없음, 마지막 push 2026-11-14 (둘 다). Isaac Sim 6.0.1 / Isaac Lab 3.0, rsl_rl 기반 `S0PPO`/`S1PPO`. [열어 읽음]
- 로봇: PhantomX Mark IV, AX-12A 계열 버스 서보 18개(벤치 기록에는 XL430 모델도 나옴). 우리처럼 위치 제어 버스 서보다.
- 행동: 관절 위치 목표. 슬루 제한 3.5 rad/s(0.07 rad/step) 학습·배포 공통. [열어 읽음: hardware_progress.md]
- 관측(actor 117): q−q₀, q̇, q_cmd−q, a_{t−1}(각 18), IMU 가속(3), 자이로(3), 중력(3), 다리별 클록 sin/cos(12), **읽기 실패 마스크(18)**, V₀(3), 명령(3). critic 151 = actor + 실제 속도, 높이, 다리별 힘, 접촉, DR 값. [열어 읽음: `mdp/symmetry.py` docstring]
- 클록: 처음에는 다리별 클록(CPG 위상)과 클록 위상 보상(`cpg_z_target` 등)을 주고, S1H/S2 단계에서 **학습 전체의 30 % 동안 클록을 지워 나간다(anneal)**. 배포 S1 정책은 클록을 유지하고 f = clamp(vx/0.20, 0.8, 2.5) Hz로 돌린다. [열어 읽음: `hexapod_env_cfg.py`, hardware_progress.md]
- 보상(S0b, 가중치 그대로): track_lin_vel +30, track_yaw +10, swing_clearance +5, stance_rigidity_contact −0.5, standing_contact +5, standing_joint_speed −0.2, swing_radial −2, touchdown_reach −600, standing_pose −3, leg_proximity −400, action_beyond_clip −10, standing_load_share −5. 기본 단계(S0a): forward_velocity +2, lateral_velocity −0.3, stand_still −10, base_height −60, ang_vel_xy −0.5, base_orientation −5, foot_clearance +0.4, joint_motion +0.035, joint_torque_excess −0.05, action_rate −0.01, non_foot_body −30, alive +1, terminating −5. 지형 단계 추가: tilt_ground −35, stance_slip −26, touchdown_speed −47, **joint_power_l1 −0.07**, climb_progress +40. [열어 읽음]
  - `joint_power_l1` = Σ|τ·q̇|. 주석: −0.07은 걷기 보상의 약 3.4 %가 되도록 "보상 경제" 스크립트로 정한 값. [열어 읽음]
  - `standing_load_share` = 서 있을 때 Σ|F_n − W/6|/W. 여섯 발에 무게를 고르게 싣게 한다. **서 있을 때의 발열을 줄이는 데 그대로 쓸 수 있다.** [열어 읽음]
- 명령: vx 0.05~0.20, vy ±0.05, wz ±0.4 (거의 전진). 전방향 근거로는 약하다.
- 기타: 좌우 거울 데이터 증강(rsl_rl symmetry), 서보 읽기 실패 모델, 5 시드 짝 비교와 사전 등록 판정 규칙(oracle 높이 지도 vs 블라인드). [열어 읽음: README]
  - 그 결과: 계단 11.3 cm 통과 oracle 0.68 vs 블라인드 0.52, 13.3 cm 0.56 vs 0.20. 내려가는 계단·요철·평지는 차이 없음. 높이 지도 이득은 "확실하지만 작다". [열어 읽음: README, 수치는 저자 측정]
- 실물: 2026-11-13 평지 보행, 기록상 0.05 m/s 명령만(다리 주행 거리 0.043 m/s). 0.10 m/s 이상과 회전은 아직 없음. 실물 서보가 부하에서 45~50 % 덜 따라감. [열어 읽음: hardware_progress.md]
- ROSpider에 쓸 것: 읽기 실패 마스크 관측, 서기 하중 고르기 보상, Σ|τq̇| 가중치를 "걷기 보상의 몇 %"로 정하는 방식, 클록 anneal, 5 시드 짝 비교.

### 1.2 qorhvma/RLForHexapod — 두 선생 증류 (문제 2에 직접)

- URL: https://github.com/qorhvma/RLForHexapod , license=BSD-3-Clause, push 2026-11-13. 한국어 문서. Isaac Lab manager-based, 신형 rsl_rl API(`RslRlMLPModelCfg`, `RslRlRNNModelCfg` → rsl_rl 3.0.1보다 새 버전). [열어 읽음]
- 행동: 관절 절대 위치, scale coxa 0.5 / femur 1.0 / tibia 1.0, 사전 보행 없음. 50 Hz (dt 1/200, decimation 4).
- 명령: vx ±0.2, vy ±0.2, wz ±0.5 + 몸 높이 명령 0.17~0.24 m. **전방향.**
- 걷기 보상(가중치 그대로): alive +0.01, track_lin_vel_xy_exp +1 (std 0.1), track_ang_vel_z_exp +0.5 (std 0.25), track_base_height_exp +1 (std 0.02), tibia_vertical +0.5 (std 30°), feet_air_time_error −0.05 (목표 0.3 s, std 0.1), lin_vel_z_l2 −2, ang_vel_xy_l2 −0.05, flat_orientation_l2 −1, action_rate_l2 −0.01, joint_acc_l2 −2.5e-7, joint_torques_l2 −1e-7. [열어 읽음: `env_cfg.py`]
  - 주석이 좋다: "0.2 m/s 명령에 서 있으면 0.02" — std를 명령 크기에 맞춰 정했다.
- 증류: `DualTeacherModel`이 env별 표시(`is_stair`)로 걷기 선생과 계단 선생 중 하나의 행동을 정답으로 준다. 학생은 GRU(hidden 256, [256,128]), gradient_length 64, lr 1e-3, epoch 2, 128 step/env. 단계 분류 보조 출력(phase_aux, 계수 0.1)도 있다. [열어 읽음: `agents/dual_teacher.py`, `rsl_rl_distillation_cfg.py`]
- 결과(저자 시뮬): 계단 꼭대기 92.7 %, 걷기 20 s 유지 100 %, 속도 오차 xy 0.048 m/s. 단계 참값을 주면 계단 98.9 % (선생 98.8 %). [열어 읽음: `deploy/mixed_phase_v1/README.md`]
- 실물: 없음. PWM 서보라 관절각을 못 읽는다. 저자가 "관절각 자리에 목표각을 넣으면 계단 0 %"를 시뮬에서 확인했다 → 관측 정의를 실물에 맞춰 다시 학습해야 한다는 좋은 반례. [열어 읽음]
- DR: 관절 범위 설정 외에는 거의 없음.

### 1.3 Rithwik-Ravi/Z.O.E.-Hexapod — 사전 보행 없이 전방향 (시뮬)

- URL: https://github.com/Rithwik-Ravi/Z.O.E.-Hexapod-Isaac-Lab-Reinforced-Learning , README는 BSD-3라 하나 GitHub 라이선스 파일 없음, push 2026-11-12. Isaac Sim 4.5, manager-based `zoe_deploy`, rsl_rl. [열어 읽음]
- 로봇: Waveshare ST3215 버스 서보 18개(정지 2.94 N·m, 시뮬 한계 2.50 N·m, Kp 16, Kd 1.6), 5 kg. 우리와 같은 급.
- 행동: 기본 자세 + 0.5·a rad, **0~2 step 지연 + 6°/step 슬루 제한**. 50 Hz.
- 관측(actor 63): 각속도(잡음 0.2), 중력(0.05), 명령, q−q₀(0.01), q̇(1.5), a_{t−1}. critic 92: + 선속도, 발 접촉, 토크, 지면 위 높이, 배 접촉.
- 명령: vx −0.25~0.30, vy ±0.20, wz ±0.6, 서 있기 10 %, **yaw 위주 env 30 %**(|wz| 0.3~0.6, |v| < 0.05), **재샘플 3~5 s**. 지형 단계는 env를 50/50으로 나눠 절반은 전진 주행, 절반은 전방향 "기술 유지" 그룹(지형 3단계까지만). [열어 읽음: `params.py`, README]
- 보상(가중치 그대로, `params.py`): track_lin_vel_xy_exp +2.0 (std 0.13), track_ang_vel_z_exp +1.0 (std 0.25), base_height_shaped +1.0 (std 0.015), termination −200, dof_torques_l2 **−5e-3**, action_rate_l2 −0.05, dof_acc_l2 −1e-7, dof_pos_limits −1, feet_air_time +0.25 (0.15 s), fewer_than_3_feet −0.5, fewer_than_4_feet −0.05, undesired_contacts −1, flat_orientation_l2 −0.5 (지형 0), lin_vel_z_l2 −2 (지형 −0.5), ang_vel_xy_l2 −0.05, foot_tip_slip −0.1, foot_tip_clearance +0.1, stand_still_posture −0.5, stand_still_feet_grounded +1.0, joint_vel_limit −0.01, **torque_limit −0.5 (2.10 N·m 넘는 부분의 제곱)**. [열어 읽음]
  - 주석: torque_limit −1.0에서 속도가 0.094 m/s로 떨어져 −0.5로 되돌림. 토크 벌점과 속도 추종의 균형점에 대한 실제 기록이다.
- DR: 마찰 0.4~1.2 / 0.3~1.0, 질량 ×0.8~1.1(본체·링크), CoM ±1.5 cm, Kp/Kd ±30 %, 토크 한계 ±15 %, 관절 영점 오차 ±3°, 밀기 ±0.3 m/s(8~15 s).
- 결과(저자 시뮬, 16조건 게이트): 전진 0.15 → 0.154 (103 %), 제자리 회전 0.40 → 0.417 (104 %), 옆 0.12 → 0.108 (90 %), **후진 −0.12 → −0.103 (86 %)**. 토크 2.45 N·m 이상 포화 시간 전진 14 %. 지형 단계는 "NOT READY". [열어 읽음: README]
- 실물: 없음(NOT_FOR_HARDWARE).
- ROSpider에 쓸 것: 명령 분포(yaw 위주 30 %, 3~5 s 재샘플, 기술 유지 그룹), std를 "서 있으면 25 % 이하"로 정하는 규칙, 토크 한계 장벽 항.
- 주의: 사전 보행 없이 평지 전방향은 되지만, ROSpider 기록상 사전 보행 없는 v1/v2는 계단에서 멈췄다. 계단까지 이 방식이 되는지는 Z.O.E.도 보여주지 못했다(지형 단계 실패).

### 1.4 chenpeiting/spider (Hiwonder SpiderPi) — 같은 회사 로봇, 실물 계단

- URL: https://github.com/chenpeiting/spider , license=없음, push 2026-09-29. Isaac Lab manager-based, skrl PPO. ARIS 2026 논문. [열어 읽음]
- 로봇: Hiwonder SpiderPi, LX-224 버스 서보 18개, MPU6050, Arduino + 서보 보드, PC에서 USB 시리얼.
- 행동(하이브리드): 목표 = 사전(위상) + 0.1·a. 실제 학습 cfg의 사전은 관절 공간 사인(hip 0.3, femur 0.6, tibia −0.4×femur, 2 Hz). 별도 `spider_ik_cpg.py`에 발끝 궤적 + IK 버전도 있다(step_len 0.02 m, 높이 0.01 m, **x 방향 고정**). 30 Hz (dt 1/120, decimation 4). [열어 읽음]
- 관측(선생): 관절 위치·속도, base_lin_vel, base_ang_vel, up 투영, 명령, heading 오차, 위상, 높이 스캔 1.0×1.0 m. 학생(실물용): up 투영(1), 이전 행동(18), 위상(2), heading 오차(2) = 23차원 × H 이력. **관절 읽기를 쓰지 않는다.** [열어 읽음: `deploy_student.py`]
- 보상(가중치 그대로): track_lin_vel_xy_exp +2.0 (std 0.15), track_ang_vel_z_exp +0.5 (std 0.25), flat_orientation_l2 −1.0, ang_vel_xy_l2 −0.05, base_height_l2 −0.5 (목표 0.16), undesired_contacts −2.0 (base), action_rate_l2 −0.01, joint_vel_l2 −2e-5, joint_acc_l2 −1e-7, lin_vel_z_l2 −0.2, joint_torques_l2 −1e-5, feet_air_time +0.1 (0.3 s), joint_deviation_l1 −0.2 (tibia만). [열어 읽음]
- 명령: vx 0.15~0.35, vy 0, wz 0. **전진만.**
- DR: 하이브리드 cfg에는 리셋 외 DR 없음.
- 증류: 선생(높이 스캔) → 학생 BC + DAgger (`collect_teacher_data.py`, `train_student.py`, `dagger_label.py`).
- 결과: 시뮬 자세 RMS 0.136 → 0.082 rad(순수 RL 대비 하이브리드), CoT 30.6 → 25.5. 실물 계단 GIF. [README 주장, 수치 미검증]
- ROSpider에 쓸 것: IK 사전 보행 코드 구조(`IKCPGAction`)를 명령 조건부로 확장하는 출발점(코드 복사는 라이선스상 불가, 구조만 참고). 관절 읽기 없는 학생 관측이 실물에서 돈 사례.

### 1.5 ShauryaSen/hexapod-locomotion (Cornell CUPI) — 스크립트 보행 복제 후 PPO

- URL: https://github.com/ShauryaSen/hexapod-locomotion , license=없음, push 2026-11-12. Isaac Lab 3.0 direct. 예전 rospider 저장소가 이미 조사한 것. [열어 읽음]
- 핵심 주장: "맨바닥 PPO는 서기만 배운다. 스크립트 삼각보행을 BC + DAgger로 MLP에 복제하고 PPO로 미세조정하면 0.12 m/s, heading 오차 5°, 넘어짐 없이 걷는다." 실행 시 사전 보행이 없다. [README, 시뮬]
- 스크립트 보행: coxa 스윕 진폭 = |cmd_y| 비례, femur 0.35 / tibia −0.30 들기. **명령 한 축(전후)만.** [열어 읽음: `scripted_tripod.py`]
- 50 Hz (dt 1/400, decimation 8), action_scale 0.35. DR: 마찰 0.5~1.25, 질량 ±0.75 kg, 모터 세기 0.8~1.2.
- 보상: lin_vel +1.0, yaw +0.5, z_vel −2.0, ang_vel −0.05, **joint_torque −1.25e-2 (ANYmal −2.5e-5를 토크 크기 비율로 환산)**, joint_accel −2.5e-9, action_rate −0.01, feet_air_time +0.5, undesired_contact −1, flat_orientation −5, termination −200. RMA 코드(`rma.py`, `tools/rma_distill.py`)도 있다. [열어 읽음: `hexapod_env_cfg.py`]
- 실물: 없음.

### 1.6 psu-LiBR/IsaacLab-LiBRHexapod — 개루프 보행 CSV 모방 후 RL

- URL: https://github.com/psu-LiBR/IsaacLab-LiBRHexapod , BSD-3-Clause, push 2026-11-12. Isaac Lab 포크, manager-based, rsl_rl. [열어 읽음]
- 모방 단계: `joint_pos_imitation` 보상(가중치 3.0, 관절별 σ 0.4 rad)을 800 iteration 주고, `modify_reward_weight` 커리큘럼으로 0으로 내린다. 그 뒤 일반 RL 보상만 남는다. 관측이 같아 평지 과제로 이어 학습. [열어 읽음: `hexapod_mimic_env_cfg.py`]
- 참조 데이터: `hexapod-assets/Sim Gaits/*.csv` (forward3_lleg30_amp65 등, 개루프 관절각 기록). **공개된 육족 보행 궤적 데이터는 사실상 이것 정도다.** 단 자기 로봇 전용, 전진만.
- 명령: vx 0.2 고정, vy 0, wz 0. 평지 보상(덮어쓴 값): track_lin_vel +1.0 (std 0.1), track_ang_vel_z +0.45 (EMA 버전), dof_torques_l2 −5e-8, feet_air_time +0.25, dof_pos_limits −1, undesired_contacts −1, action_rate_l2 −2.5e-6.

### 1.7 lrse/hexapod-locomotion-isaac-sim (PhantomX, 블라인드 험지)

- URL: https://github.com/lrse/hexapod-locomotion-isaac-sim , license=없음, push 2025-08-14, 별 14. Isaac Lab manager-based. [열어 읽음]
- Anymal 기본 보상 그대로(track_lin_vel +1, track_ang_vel +0.5, lin_vel_z −2, ang_vel_xy −0.05, torques −1e-5, acc −2.5e-7, action_rate −0.01, flat_orientation 0). 명령 ±1.0 (전방향).
- `rsl_rl_modified/`에 **DreamWaQ, HIM(HIMLoco) PPO 구현**이 있다. 블라인드 정책에 암묵적 지형/속도 추정을 넣는 비교 실험. 실물 없음.

### 1.8 biorobotics/eigenbot_isaaclab (CMU EigenBot) — CPG 변조 7차원

- URL: https://github.com/biorobotics/eigenbot_isaaclab , license=없음, push 2026-10-08. Isaac Lab direct. [열어 읽음]
- CPG+RL 변형: Hopf 진동자 6개(삼각 결합) → 관절 공간 사상. 정책 행동은 **7차원(회전 바이어스 θ 1 + 다리별 이득 b_i 6)**, 선택적으로 잔차 18 추가(scale 0.1). Li, Wei & Qiu 2023 (MDPI Actuators 12(4):157) 구현.
- 명령: 전진 0.2~0.4 m/s. 회전은 θ로 좌우 보폭 차이만. **전방향 아님.** 실물 RL 배포 기록 못 찾음.

### 1.9 그 밖 (짧게)

- tardigraderesearch/hexapod-rl (MIT, push 2026-10-28): 시뮬 전용. 관측 72차원(IMU, 이전 명령, 보행 클록, 발 스위치 6). 실물은 스크립트 보행만. [열어 읽음: README]
- riderman10000/hexapod-reinforcement-learning-isaac (license=없음): Isaac Lab 2.3.2 / Sim 5.1, direct, 전진 0.5 m/s 고정, 초기 단계. `skrl_amp_cfg.yaml`은 템플릿 잔재로 모션 데이터 없음. [열어 읽음]
- Hiwonder 공식 ROSpider 스택: `/controller/cmd_vel`(vx, vy, wz)을 받는 **전방향 개루프 보행**(`controller/move.py` `CmdVelGenerator`). 발 궤적 계산은 닫힌 aarch64 `.so`(kinematics). [열어 읽음: `step_controller.py`, `move.py`] → 전방향 참조 궤적의 원천이 될 수 있지만 계산부가 바이너리다.
- Spiderbot (arXiv 2609.26989, mjlab, 2-DOF 다리 + 스프링 중력 보상, 서 있기 1.5 W): 다리 구조가 달라 보상 참고 가치는 낮다. 코드 https://erc-bpgc.github.io/SpiderBot/ [초록/2차]

### 1.10 저장소 요약 표

| 저장소 | 라이선스 | 프레임워크 | 행동 | 사전 보행 | 명령 | Hz | 실물 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| sim-daas/hexasim | 없음 | Isaac Lab 3.0 MB | 관절 위치 + 슬루 | 클록(점점 제거) | 거의 전진 | 50 | 평지 0.05 m/s (11/13) |
| qorhvma/RLForHexapod | BSD-3 | Isaac Lab MB | 관절 절대 | 없음 | 전방향 ±0.2 | 50 | 없음 |
| Z.O.E. | (README BSD-3) | Isaac Lab 4.5 MB | 관절 절대 + 지연·슬루 | 없음 | 전방향 | 50 | 없음 |
| chenpeiting/spider | 없음 | Isaac Lab MB, skrl | 사전 + 0.1 a | 관절 사인 / IK(x만) | 전진만 | 30 | SpiderPi 계단 GIF |
| ShauryaSen | 없음 | Isaac Lab 3.0 direct | 관절 | BC로 복제 후 제거 | 전후 | 50 | 없음 |
| psu-LiBR | BSD-3 | Isaac Lab 포크 MB | 관절 | 모방 보상 후 제거 | 전진 고정 | – | 확인 못 함 |
| lrse PhantomX | 없음 | Isaac Lab MB | 관절 | 없음 | 전방향 ±1 | 50 | 없음 |
| eigenbot | 없음 | Isaac Lab direct | CPG 7 (+18) | Hopf CPG | 전진 | 50 | RL 배포 확인 못 함 |

(MB = manager-based)

---

## 2. 문제 1: 사전 보행이 있는 전방향 추종

### 2.0 ROSpider 코드에서 확인한 사실 [열어 읽음: `walk_v3.py`, `walk_v4.py`, `walk_v2.py`]

- 사전 보행: `speed_side = vx ∓ wz·0.25`, `amp = clamp(speed·2.0, ±0.4)`, coxa만 `−cos(θ)·amp`로 스윙, femur 0.5 / tibia 0.3 들기. **vy 항이 없다.** 앞·가운데·뒷다리 모두 같은 coxa 스윙을 쓰므로, 제자리 회전 때 앞·뒷다리에 필요한 옆 방향 발 이동은 coxa 원호로만 근사된다.
- 호 주행 예: vx 0.15, wz 0.3 → 왼쪽 0.075 m/s(amp 0.15), 오른쪽 0.225 m/s → amp 0.45가 0.4로 잘림.
- 명령 분포 [추정 계산]: 평지 열 20 %에서만 전방향. 평지 vx ∈ [−0.10, 0.22] → 후진 몫 31 % → 전체 env의 약 6 %. 호(vx ≥ 0.1이고 |wz| ≥ 0.2) → 평지의 약 25 % → 전체의 약 5 %. 나머지 80 %는 heading hold 전진.
- 속도 보상: Spot `base_linear_velocity_reward` = exp(−‖v_cmd − v‖/0.1)(2차원 노름, abs-exp). [열어 읽음: Isaac Lab spot rewards] vy 0.08 명령에 서 있기만 해도 exp(−0.8) = 0.45를 받는다.
- 잔차 세금 [추정]: 옆걸음을 잔차로 만들려면 1 Hz로 출렁이는 잔차가 필요하다. 진폭 a ≈ 0.8, 관절 12개라 하면 18 Hz에서 ‖Δa‖ ≈ 0.28·√12 ≈ 1.0 → action_smoothness 약 −1/s, residual_l2 약 −0.2~−0.4/s. 옆 0.054 → 0.08 m/s로 올렸을 때 추종 보상 증가는 5 × (1 − 0.76) ≈ +1.2/s. 비슷한 크기라 정책이 굳이 더 맞추지 않는 것으로 본다.

### 2.1 먼저 할 진단 (코드 변경 없음, 1~2시간)

1. `gait_probe.py`나 `eval_flat.py`로 **잔차 0(a = 0) 정책**을 평지 7개 명령(전진 0.10/0.15/0.22, 후진 0.10, 옆 0.08, 제자리 회전, 호)에서 잰다.
   - 사전 보행만으로 호 주행 전진이 0.1 m/s 근처면 → 학습된 잔차/보상이 망가뜨리는 것. 2.3(보상·명령 분포)을 먼저.
   - 사전 보행만으로도 전진이 0 근처면 → 사전 보행 구조 문제. 2.2를 먼저.
2. 같은 명령에서 학습된 정책의 보상 항별 에피소드 합을 찍는다. "호 주행을 포기했을 때 무엇을 얻는지"가 보인다.

### 2.2 행동 구조 대안 (적용 쉬운 순)

**B-1. 명령 조건부 발끝 궤적 + IK 사전 보행 (추천 1순위)** [추정 설계, 근거는 아래]
- 바꾸는 곳: `ResidualTripodAction.process_actions`의 `self.prior` 계산만. 행동 18, 관측(위상 sin/cos 포함) 그대로 → v4 체크포인트 로드 가능. 단 사전이 바뀌므로 평지 라운드부터 다시 돌려야 한다.
- 다리 i의 기립 발끝 위치 p_i(몸 좌표, 기립 자세 FK로 한 번 계산).
- 발끝 지면 속도: v_i = (vx − wz·p_iy, vy + wz·p_ix). 몸이 v로 갈 때 디딘 발은 몸 기준으로 −v_i로 움직인다.
- 보폭: s_i = v_i · T_st (T_st = 0.5 / f, f = 1 Hz면 0.5 s). |s_i| ≤ s_max로 자른다. s_max는 인접 다리 발끝 간격의 60 %(hexasim이 쓴 규칙) 또는 IK 도달 범위.
- 위상 u ∈ [0, 1): 디딤 구간 발끝 = p_i + s_i·(0.5 − u), 스윙 구간 = p_i + s_i·(u − 0.5) + ẑ·h·sin(πu). h는 지금 들기 높이와 맞춘다(계단용으로 커야 함).
- IK: coxa = atan2(발끝 y, 발끝 x)(다리 장착각 보정), femur/tibia는 평면 2링크 코사인 법칙. chenpeiting/spider의 `IKCPGAction`, hexasim `leg_kinematics.py`가 같은 구조다(코드 복사 대신 직접 구현, FK 왕복 오차로 검증).
- 효과: 옆·후진·호가 사전에 들어가 잔차 세금이 사라진다. 제자리 회전에서 앞·뒷다리가 정확히 접선 방향으로 움직인다.
- 근거:
  - Hiwonder 공식 보행도 cmd_vel(vx, vy, wz)로 발끝 궤적을 만든다. [열어 읽음: `move.py` `CmdVelGenerator`]
  - Interbotix PhantomX 공식 보행 `tripod_gait()`도 x_inc, y_inc를 따로 둔다(hexasim `cpg_gait.py`가 원문을 인용). [열어 읽음]
  - WTW의 Raibert 발 위치 보상이 같은 식(발 위치 = 기준 + 위상·v_cmd·(0.5/f), yaw는 앞뒤 다리 y 오프셋 부호 반대)을 보상으로 쓴다. [열어 읽음: `corl_rewards.py`]
  - 육족에서 "명령 조건부 IK 사전 + RL 잔차"로 전방향을 보인 공개 코드는 **찾지 못했다**. 이 조합 자체의 성능 근거는 없다.

**B-2. Lee et al. 2020 방식: 사전은 수직 들기만, 수평 발 위치는 정책이** [열어 읽음: 논문 PDF]
- FTG F(φ)는 스윙 구간에 큐빅 Hermite로 z만 만든다(h = 0.2 m, f₀ = 1.25 Hz). 정책 출력 = 다리별 주파수 오프셋 f_i + 발끝 위치 잔차 Δr(다리 좌표 H_i, yaw만 몸을 따름). 발끝 목표 = F(φ_i) + Δr → 해석적 IK.
- 명령 방향과 무관해서 전방향이 기본으로 된다(논문 Fig. 3G가 방향별 heading 오차를 보인다). 수평 방향에 탐색 잡음을 더 크게 줬다고 쓴다.
- ROSpider에 적용: 행동을 "발끝 잔차 18(다리당 xyz) + 위상 오프셋 6"으로 바꾸는 새 action term. **행동 의미가 바뀌어 v4 체크포인트를 못 쓴다.** 18 Hz에서 주파수 오프셋은 위험(스윙 반주기가 9 tick)하므로 처음엔 f 고정, 발끝 잔차만.
- B-1보다 큰 변경이지만, 명령 조건부 궤적을 손으로 짜는 부분이 없다.

**B-3. CPG-RL (Bellegarda & Ijspeert, RA-L 2022)** [열어 읽음: arXiv HTML 2211.00458]
- 다리마다 진동자 진폭 r_i(목표 μ_i), 위상 θ_i(θ̇ = ω_i), 방향 φ_i(φ̇ = ψ_i). 발끝 x = −d_step(r−1)cos θ cos φ, y = −d_step(r−1)cos θ sin φ, z = 스윙 g_c sin θ / 디딤 g_p sin θ → IK. 정책 행동 = [μ, ω, ψ] (μ ∈ [1,2], ω ∈ [0,4.5] Hz, ψ ∈ [−1.5,1.5] Hz). 정책 100 Hz, CPG 1 kHz.
- 보상: vx·vy 추종 각 0.75, yaw 0.5 (f(x)=exp(−‖x‖²/0.25)), vz² −2, 롤·피치 각속도 −0.05, 일 |τ·Δq̇| −0.001.
- 공개 코드 링크는 논문에서 못 찾음.
- ROSpider 적용: φ_i를 정책이 아니라 **명령에서 계산**(φ_i = atan2(v_i))하면 B-1과 같은 것이 된다. ω를 정책에 맡기는 것은 18 Hz에서 권하지 않는다(진동자 적분은 물리 스텝에서 해야 하고, 정책이 55 ms마다만 바꾼다).

**B-4. PMTG (Iscen et al. 2018)** [초록/2차]
- 정책이 궤적 생성기(TG)의 주파수·진폭 등을 바꾸고 잔차를 더하며, TG 위상을 관측으로 받는다. Lee 2020이 이 구조를 쓴다. ROSpider v3/v4가 이미 "고정 TG + 잔차 + 위상 관측"이므로 PMTG의 절반은 이미 있다. 빠진 것은 "TG 파라미터를 정책이 고르기"인데, 전방향 문제는 TG 파라미터보다 TG 방향성 문제라 B-1이 더 직접적이다.

**B-5. Walk These Ways (Margolis & Agrawal 2022) — 관절 사전 없이 접촉 일정 보상** [열어 읽음: `go1_gym/envs/rewards/corl_rewards.py`, `scripts/train.py`]
- 관절 사전이 없다. 위상 클록을 관측에 넣고, 원하는 접촉 상태(위상에서 계산, Normal CDF κ = 0.07로 부드럽게)에 대해:
  - `tracking_contacts_shaped_force` +4.0: 스윙이어야 할 발의 접촉력 벌점 (1 − exp(−F²/100)).
  - `tracking_contacts_shaped_vel` +4.0: 디딤이어야 할 발의 속도 벌점 (1 − exp(−v²/10)).
  - `raibert_heuristic` −10.0: 발 위치가 Raibert 목표(위상·v_cmd·0.5/f, yaw 항 포함)에서 벗어난 제곱.
  - `feet_clearance_cmd_linear` −30.0: 스윙 중 발 높이 목표(명령 높이 × 위상 + 0.02) 제곱 오차.
  - 나머지: feet_slip −0.04, action_smoothness_1 −0.1, action_smoothness_2 −0.1, dof_vel −1e-4, orientation_control −5.0, lin_vel_z −0.02, ang_vel_xy −0.001, collision −5.0, jump +10, 음수 보상 묶기(`only_positive_rewards_ji22_style`, sigma_rew_neg 0.02). 기본 추종: tracking_lin_vel +1.0, tracking_ang_vel +0.5, exp(−err²/0.25) (legged_gym 기본과 같음).
  - 명령 15개(속도 3, 몸 높이, 주파수, 위상 오프셋 3, 지속, 발 높이, 몸 피치/롤, 자세 폭/길이).
- ROSpider 적용: v1/v2(사전 없음)는 계단에서 멈췄으므로 WTW처럼 사전을 아예 빼는 것은 위험. 대신 **WTW의 접촉 일정 보상 두 개 + Raibert 보상**을 지금의 Spot `TripodGaitReward`(접촉 시간 동기화) 대신/옆에 쓸 수 있다. Raibert 보상은 명령 방향을 보상에 직접 넣으므로, 사전 보행을 B-1로 바꾸지 않아도 방향 신호를 준다.
  - 스케일 주의: Go1(다리 0.2 m급, 1 m/s) 값이라 ROSpider(발 이동 cm급)에선 Raibert 오차 제곱이 1e-4 m² 수준이다. 정규화(오차/보폭)해서 쓰는 것이 낫다 [추정].

**B-6. 육족 전용 CPG+RL 논문 (전방향 근거는 약함)**
- Li, Wei & Qiu 2023 (MDPI Actuators 12(4):157): RL이 CPG 사상 이득을 정함. eigenbot이 구현. 전진·회전 바이어스만. [eigenbot 코드로 간접 확인]
- Yang, Gao, Li 2023 (arXiv 2310.07744): Isaac Gym, Hopf 6개 → 발끝 사상 함수 파라미터를 RL로, IK. 시뮬만, 명령 조건 언급 없음, 코드 없음. [초록/2차]
- DeepCPG (Deshpande et al., IEEE TCDS, arXiv 2302.13191): CPG를 신경망 층으로. 곤충형 로봇, 실물 이전 주장. 코드 못 찾음. [초록/2차]
- arXiv 2511.03167 (AMP 육족, 25.5 kg): 아래 5절. 전방향 명령으로 실물. [초록/2차, 본문 HTML 요약]

### 2.3 명령 분포와 추종 보상 (구조 변경과 같이 하거나 먼저)

| 바꿀 것 | 지금 | 제안 | 근거 |
| --- | --- | --- | --- |
| 전방향 env 비율 | 평지 열 20 %만 | 험지·경사에도 전방향(낮은 단계만), 또는 Z.O.E.처럼 env 절반을 "기술 유지" 그룹 | Z.O.E. `ZoeTerrainTwoGroupCommand` [열어 읽음] |
| 호·회전 명령 | 독립 균등 샘플 | yaw 위주 30 %, 호(vx ≥ 0.1, |wz| ≥ 0.2) 명시 몫 20 % | Z.O.E. rel_yaw_envs 0.30 [열어 읽음]. 호 몫은 [추정] |
| 재샘플 | 평지 8~12 s | 3~5 s | Z.O.E. 3~5 s, CPG-RL 5 s [열어 읽음] |
| 선속도 추종 커널 | abs-exp ‖Δv‖, std 0.1 | 축별 분리 또는 std를 명령 크기에 맞춤: "서 있으면 20 % 이하" → vy 0.08 기준 std ≈ 0.05 | RLForHexapod 주석, Z.O.E. 주석("서 있으면 25 % 이하"), CPG-RL은 x·y 분리 [열어 읽음] |
| 좌우 대칭 | 계획만(stairs-training.md) | `RslRlSymmetryCfg(use_data_augmentation=True)` | Isaac Lab 2.3.1에 있음, rsl_rl 3.0.1 `modules/symmetry.py` [열어 읽음]. hexasim이 같은 방식 |
| 잔차 벌점 | residual_l2 −0.05 전 관절 | 사전을 B-1로 바꾸면 유지. 안 바꾸면 coxa만 약하게 | [추정] |

대칭 주의: 팔·카메라는 앞뒤 비대칭이지만 좌우는 대칭(로봇 중심선에 있음)이므로 좌우 거울은 유효하다. 거울 변환은 hexasim 규칙 그대로: 다리 좌우 교환, coxa 부호 반전, femur/tibia 유지, 명령 (vx, −vy, −wz), 각속도 (−ωx, ωy, −ωz), 위상은 두 삼각 교환(= π 이동). 앞 높이 지도는 y축 뒤집기.

---

## 3. 문제 2: 카메라/블라인드 균형, 미세조정 흔들림

### 3.1 흔들림 원인부터

- **adaptive lr** [열어 읽음: rsl_rl v3.0.1 `ppo.py` 276~285행]: 미니배치마다 `kl > 2·desired_kl → lr /= 1.5 (최소 1e-5)`, `kl < desired_kl/2 → lr *= 1.5 (최대 1e-2)`. 설정 lr 1e-5는 시작값일 뿐이다. 12.2절의 "첫 갱신이 커서 무너짐" 문제는 고쳤지만, 라운드 안의 갱신 크기는 여전히 `desired_kl = 0.01`이 정한다.
  - 제안: 미세조정 라운드는 `desired_kl 0.003~0.005` 또는 `schedule="fixed"` + 작은 lr(예: 1e-4)로 비교한다. 로그의 `Loss/learning_rate` 곡선을 먼저 확인한다. [추정, 실험 필요]
  - 잡음 std가 라운드 안에서 0.04로 줄어드는 기록이 있다. 같은 평균 이동에도 KL ∝ (Δμ/σ)²라 σ가 작으면 KL이 커져 lr이 바닥(1e-5)에 붙는다. 즉 라운드 후반에는 사실상 학습이 멈추고 초반에만 크게 움직일 수 있다. `Policy/mean_noise_std`와 lr을 같이 본다. [추정]
- **평가 잡음**: 128대에서 0.5 근처 표준오차 ±0.04(실험 문서). 0.74~0.82는 ±2 SE 안팎이다. 512대 × 시드 3으로 고정 평가를 하고, 라운드 선택은 평균으로 한다. hexasim은 5 시드 짝 비교 + 95 % CI + 사전 등록 판정 규칙을 쓴다. [열어 읽음]

### 3.2 한 정책으로 카메라/블라인드 둘 다

**D-1. 두 선생 → 한 학생 증류 (추천 1순위, 지금 자산을 그대로 씀)** [열어 읽음: qorhvma `dual_teacher.py`, rsl_rl v3.0.1 `algorithms/distillation.py`]
- 선생 A = 3단계 `model_21578`(카메라 시야 56 mm 0.92), 선생 B = 1단계 `model_19580`(지도 없음 56 mm 0.80, 토크 0.65 N·m). 둘 다 같은 관측 배치(730)라 같은 학생 입력을 공유할 수 있다.
- 에피소드마다 지도 상태(정상/가림)에 따라 정답 선생을 고른다: 가림 에피소드 → B, 정상 → A. RLForHexapod는 `torch.where(selector > 0.5, stair, walk)`로 한다.
- 학생: GRU(rsl_rl `StudentTeacherRecurrent`, Isaac Lab 2.3.1 `RslRlDistillationStudentTeacherRecurrentCfg`). rsl_rl Distillation은 **학생이 행동하고 선생이 그 상태에 정답을 다는** DAgger 방식이다(`transition.actions = policy.act`, `privileged_actions = policy.evaluate`). [열어 읽음]
- 주의: rsl_rl 3.0.1 증류는 선생 하나만 받는다. RLForHexapod처럼 두 선생을 묶은 nn.Module을 선생 클래스로 넣어야 한다(rsl_rl 3.0.1 API에 맞춰 다시 작성 필요 — RLForHexapod는 더 새 API).
- 그 뒤 학생을 PPO로 짧게 미세조정할지는 선택. 증류만으로 선생 성능의 몇 %가 나오는지는 RLForHexapod 기록(계단 92.7 % vs 선생 98.8 %, 단계 정보 없이)이 참고가 된다.

**D-2. 특권 선생 하나 → 잡음 지도 학생 (Miki et al. 2022 방식)** [열어 읽음: arXiv HTML 2201.08117 요약]
- 선생: 잡음 없는 높이 지도 + 접촉 상태·힘·마찰·외력 등 특권 정보.
- 학생: GRU 신념 인코더 + 주의 게이트 α = σ(g_a(b′))가 외부 감각(지도)을 얼마나 통과시킬지 학습. 손실 = BC + 0.5 × 재구성(잡음 없는 지도·특권 정보).
- 지도 잡음 모델: 에피소드마다 정상 60 % / 큰 오프셋 30 % / 큰 잡음(사실상 지도 없음) 10 %, 칸별·발별·스텝별 잡음과 에피소드 고정 오프셋, 잡음 크기를 학습 진행에 따라 선형 증가.
- ROSpider 적용: 지금 "칸 20 % 지움 + 에피소드 20 % 전체 가림"을 이 3모드로 바꾸고, 카메라 시야 밖은 "보임" 표시(final-plan 6.2 계획)를 넣는다. 게이트는 rsl_rl에 없으므로 직접 모듈을 만들어야 한다. D-1보다 일이 많다.

**D-3. 비대칭 actor-critic** — 이미 한다(critic에 base_lin_vel, 전체 높이 스캔, 발 접촉). [열어 읽음: `walk_v2.py`]

**D-4. RMA / DreamWaQ / HIMLoco** [초록/2차, 구현 존재만 열어 확인]
- 공통: 관측 이력에서 속도·지형 잠재 변수를 추정하는 인코더. 블라인드 성능을 올리는 방법이지 카메라/블라인드 전환 방법은 아니다.
- 구현: lrse PhantomX 저장소의 `rsl_rl_modified/algorithms/dreamwaq_ppo.py`, `him_ppo.py` [열어 확인], HIMLoco 원본 https://github.com/InternRobotics/HIMLoco (legged_gym, push 2024-05). ShauryaSen `rma.py`.
- ROSpider는 지금 5 step 이력(18 Hz에서 0.27 s)을 MLP에 넣는다. 블라인드 쪽을 더 올리고 싶으면 HIM/DreamWaQ식 속도 추정 보조 손실이 가장 작은 변경이다(critic의 base_lin_vel을 정답으로).

**D-5. 높이 지도 이득의 크기 (기대치 조정)** — hexasim 5 시드 결과: 블라인드와 oracle의 차이는 큰 계단에서만 나고(11.3 cm 0.52 vs 0.68), 평지·요철·내려가기는 차이 없음. [열어 읽음] ROSpider 56 mm는 다리 길이 대비 중간 높이라, 블라인드 0.80과 카메라 0.92 차이가 크게 줄지 않을 수 있다.

---

## 4. 문제 3·4: 발열과 몸 흔들림 보상

### 4.1 위치 제어 서보에서 토크/에너지 항

| 항 | 식 | 저장소 | 가중치 | 비고 |
| --- | --- | --- | --- | --- |
| joint_torques_l2 | Σ τ² | legged_gym 기본 / Isaac Lab velocity 기본 | −1e-5 | 30 kg급 기준 [열어 읽음] |
| | | Isaac Lab Go2 rough | −2e-4 | [열어 읽음] |
| | | WTW go1_config | −1e-4 | [열어 읽음] |
| | | chenpeiting/spider (SpiderPi) | −1e-5 | [열어 읽음] |
| | | Z.O.E. (ST3215, 5 kg) | **−5e-3** | "전기 발열 줄이기" 명시 [열어 읽음] |
| | | ShauryaSen | −1.25e-2 | ANYmal 값을 토크 크기 비율(약 500배)로 환산 [열어 읽음] |
| Spot joint_torques_penalty | ‖τ‖ (노름, 제곱 아님) | Isaac Lab Spot, ROSpider v2~v4 | −5e-4 | ROSpider에서 −0.002/s [열어 읽음] |
| torque_limit | Σ max(|τ| − 2.10, 0)² | Z.O.E. | −0.5 | −1.0이면 속도 0.094로 떨어짐 [열어 읽음] |
| joint_power_l1 | Σ |τ q̇| | hexasim | −0.07 | 걷기 보상의 3.4 %로 맞춤 [열어 읽음] |
| 일(work) | |τ·(q̇_t − q̇_{t−1})| | CPG-RL | −0.001 | [열어 읽음: 논문] |
| standing_load_share | 서 있을 때 Σ|F_n − W/6|/W | hexasim | −5 | 서기 발열에 직접 [열어 읽음] |
| stand_still_posture | 정지 명령 때 Σ(q − q₀)² + 뜬 발 | Z.O.E. | −0.5 | [열어 읽음] |
| stand_still_feet_grounded | 정지 명령 때 닿은 발 비율 | Z.O.E. | +1.0 | [열어 읽음] |
| 운반 비용 (CoT) | P / (m g v) | chenpeiting/spider `metrics.py` | 평가 지표로만 | 보상 아님 [열어 읽음: README] |

ROSpider 제안 [추정 계산]:
- 발열은 대략 코일 저항 손실 ∝ 전류² ∝ 토크²이므로 **Σ τ²** 가 물리적으로 맞는 대리 지표다. 지금 평지 토크 제곱평균 0.65 N·m → Σ τ² ≈ 18 × 0.65² ≈ 7.6 (N·m)². 이 항이 걷기 양의 보상(약 +10/s)의 3 % 정도(−0.3/s)가 되게 하면 가중치 ≈ −0.04 /(N·m)². 정지 토크(3.43 N·m)로 정규화해 Σ(τ/τ_stall)²을 쓰면 가중치 ≈ −0.5. hexasim처럼 "보상 경제"를 재서 정한다.
- Spot의 ‖τ‖ 항(−5e-4)은 Σ τ² 항으로 바꾼다. 관측·행동이 안 바뀌므로 이어 학습 가능.
- 서 있을 때(명령 0, 평지 10 %): standing_load_share(−5)와 낮은 기립 자세(femur 하중 모멘트 감소)를 같이. 설계 문서 6.4의 "쉬는 자세(바닥에 내려놓기)"가 더 큰 효과일 것이다.
- **토크 신뢰도**: ROSpider는 `ImplicitActuatorCfg`(Kp 100, Kd 2)다. Isaac Lab 소스: "PhysX does not expose this quantity explicitly", applied_torque는 근사값. [열어 읽음: `actuator_pd.py` v2.3.1] hexasim은 "implicit drive에서 약 2배 덜 읽힌다"고 적었다(저자 주장). 서보 이동 시간 램프(`RSP_SERVO_RAMP`)도 PD 목표를 보간하므로 근사 토크 계산에 반영되는지 확인이 필요하다. 토크 보상을 키우기 전에 `IdealPDActuatorCfg`(명시적 PD, 같은 Kp/Kd)로 몇 스텝 비교해 두 토크가 얼마나 다른지 잰다. [추정]
- 실물 검증: HX-35H는 전류를 못 읽지만 온도·전압은 읽는다. 시뮬 Σ τ² 순위와 실물 3분 기립 온도 상승 순위가 같은지(정책 2~3개)로 검증한다(로봇 움직임은 사용자 승인 후).

### 4.2 몸 흔들림 (라이다 SLAM)

| 항 | 식 | 저장소 | 가중치 |
| --- | --- | --- | --- |
| ang_vel_xy_l2 | ωx² + ωy² | legged_gym, Isaac Lab, Z.O.E., spider, RLForHexapod | −0.05 |
| | | hexasim S0a | −0.5 |
| | | WTW | −0.001 |
| lin_vel_z_l2 | vz² | 대부분 | −2.0 (spider −0.2, WTW −0.02) |
| flat_orientation_l2 | ‖g_xy‖² | spider −1.0, Z.O.E. −0.5(평지)/0(지형), RLForHexapod −1.0, ShauryaSen −5, hexasim base_orientation −5 | |
| Spot base_motion | 0.8 vz² + 0.2(|ωx| + |ωy|) | ROSpider 지금 | −2.0 |
| Spot base_orientation | ‖g_xy‖ | ROSpider 지금 | −1 (Spot −3) |
| base_height | (h − h*)² 또는 exp | spider −0.5 (l2), Z.O.E. +1 (exp, std 0.015), RLForHexapod +1 (exp, std 0.02), hexasim −60 | |
| tilt_ground | 지면 기울기 대비 몸 기울기 | hexasim 지형 단계 | −35 |
| orientation_control | 명령 자세 대비 | WTW | −5.0 |

(모두 [열어 읽음])

ROSpider 제안 [추정]:
- 라이다에 해로운 것은 롤·피치 **각도** 흔들림(먼 빔이 바닥/천장을 침)이다. 지금 각도 항은 ‖g_xy‖(노름, −1)이고 각속도 항은 base_motion 안의 0.2 가중 L1뿐이다. 평지·험지 env에서 flat_orientation_l2(제곱)를 −2~−5로 추가하고, 경사·계단 env에서는 hexasim처럼 지면 기울기 대비로 바꾸거나 0으로 둔다(Z.O.E.가 지형에서 0으로 둠).
- 위상 주기(1 Hz) 흔들림이 문제이면 "에피소드 창의 롤·피치 분산"보다 ωx² + ωy² −0.05~−0.5가 구현이 쉽다.
- 측정: 평지 0.15 m/s에서 롤·피치 RMS와 최대값을 eval_flat.py에 추가하고, final-plan 7.2의 5° 버림 기준과 비교한다.

---

## 5. E: 참조 동작 데이터, AMP, 개루프 보행 모방

- **공개 육족 동작 데이터셋은 찾지 못했다.** 가장 가까운 것은 psu-LiBR 저장소의 개루프 관절각 CSV(자기 로봇, 전진만). [열어 읽음]
- **개루프 보행 모방 → RL 전환**을 육족에서 한 사례:
  - psu-LiBR: 모방 보상 가중치 3.0, σ 0.4 rad, 800 iteration 뒤 0으로. [열어 읽음]
  - ShauryaSen: 스크립트 삼각보행을 BC + DAgger로 복제 → PPO. 실행 시 사전 없음. [열어 읽음]
  - hexasim: 클록과 클록 위상 보상으로 시작해 학습 30 % 동안 클록 제거. [열어 읽음]
  - 세 곳 모두 전진(또는 전후)만이라, 전방향 근거는 아니다.
- **AMP 육족**: arXiv 2511.03167 — 25.5 kg 육족, Isaac Gym 4096 env, 50 Hz. 참조 동작은 평지 궤적 최적화로 만든 8.6 s 클립들(전진·후진·옆·회전·조합). 판별기 입력 (s_t, s_{t+1}) 61차원(관절, 몸 속도, 지면 위 높이, 몸 기준 발 높이), LSGAN + gradient penalty. 보상: 선속도 1.0, 각속도 0.5, 스타일 1.0, vz −1, 롤·피치 −0.08, 토크 −2e-6, 가속 −1.5e-7, action_rate −0.01, 충돌 −0.05, 토크 한계 −0.05, 속도 한계 −0.5, 접촉력 −0.1. 실물 계단 3~20 cm, 경사 5~30°. 코드·데이터 공개 없음. [초록/2차 — HTML 요약만, 수치 미검증]
- ROSpider에 맞는 길 [추정]: 데이터를 직접 만든다. 2.2 B-1의 명령 조건부 IK 보행을 명령 격자(vx, vy, wz)로 돌려 관절·발 궤적을 기록하면 (a) 사전 보행 그 자체, (b) psu-LiBR식 감쇠 모방 보상, (c) AMP 참조 데이터 세 가지로 쓸 수 있다. 셋 중 (a)가 가장 단순하고 지금 구조와 맞다. AMP는 rsl_rl 3.0.1에 없어 따로 구현해야 한다(Isaac Lab 2.3.1에는 skrl AMP가 direct 과제용으로 있음).
- Hiwonder 공식 `CmdVelGenerator`가 전방향 참조를 만들 수 있지만 계산부가 Jetson용 닫힌 `.so`다. Jetson에서 계산만 돌려 궤적을 받는 것도 로봇 조작이므로 사용자 승인이 필요하다.

---

## 6. 적용 순서 제안 (이 저장소 기준)

| 순서 | 할 일 | 바뀌는 것 | 체크포인트 이어받기 | 근거 수준 |
| --- | --- | --- | --- | --- |
| 1 | 잔차 0 사전 보행만 7개 명령 측정, 호 주행 보상 항 분해 | 없음(평가) | – | 진단 |
| 2 | 토크 항을 Spot ‖τ‖ → Σ τ²(정규화)로, 가중치는 보상 경제로 | 보상 | 가능 | 저장소 값 다수 |
| 3 | 명령 분포: 전방향 비율↑, yaw 위주 30 %, 호 몫, 3~5 s 재샘플; 추종 std 재설정 | 명령·보상 | 가능 | Z.O.E., RLForHexapod |
| 4 | 좌우 대칭 증강 (`RslRlSymmetryCfg`) | 학습 설정 | 가능 | Isaac Lab 2.3.1 내장, hexasim |
| 5 | 명령 조건부 IK 사전 보행 (B-1) | action term 내부 | 가능(관측·행동 차원 같음) | 공식 보행 2종 + WTW Raibert, 육족 RL 직접 사례 없음 |
| 6 | 미세조정: desired_kl 0.003~0.005 또는 fixed lr 비교, 512대 × 3 시드 평가 | 학습 설정 | 가능 | rsl_rl 코드 |
| 7 | 두 선생(3단계·1단계) → GRU 학생 증류 | 새 runner | 학생 새로 | RLForHexapod, rsl_rl Distillation |
| 8 | (선택) B-2 Lee식 발끝 잔차 행동 | 행동 의미 | 불가 | Lee 2020 |

---

## 7. 확인하지 못한 것

- 육족에서 "명령 조건부 IK 사전 + RL 잔차"로 전방향을 낸 공개 코드나 논문 수치. 찾지 못했다.
- CPG-RL, PMTG, DeepCPG, Yang 2023의 공개 코드. 논문/검색에서 링크를 못 찾았다.
- chenpeiting/spider의 실물 정량 결과(README의 표는 시뮬 수치, 실물은 GIF), 실물 배포 코드(`deploy_student.py`는 시뮬에서 도는 코드였다).
- psu-LiBR의 실물 배포 여부(`sim2real_transfer/tools/calibrate_encoders.py`만 봄).
- eigenbot RL 정책의 실물 배포.
- arXiv 2511.03167, Spiderbot 2609.26989, Berkeley EECS-2022-146(SpiderPi, LX-224, 명령 조건부 정책, 실물 이전 주장)의 본문 세부값. 초록·요약만 봤다.
- Isaac Lab ImplicitActuator 근사 토크와 PhysX 실제 토크의 차이 크기(hexasim의 "약 2배"는 저자 주장).
- 2.0의 "잔차 세금" 계산과 4.1의 가중치 계산은 이 문서의 추정이다. 진단(6절 1번)으로 확인해야 한다.

## 출처 (열어 읽은 것)

- https://github.com/sim-daas/hexasim (README, `control/cpg_gait.py`, `tasks/manager_based/hexasim/hexapod_env_cfg.py`, `mdp/rewards.py`, `mdp/symmetry.py`)
- https://github.com/sim-daas/hexapod-noetic (README, `hardware_progress.md`)
- https://github.com/qorhvma/RLForHexapod (README, `env_cfg.py`, `agents/dual_teacher.py`, `agents/rsl_rl_distillation_cfg.py`, `deploy/runtime/README.md`, `deploy/mixed_phase_v1/README.md`)
- https://github.com/Rithwik-Ravi/Z.O.E.-Hexapod-Isaac-Lab-Reinforced-Learning (README, `zoe_deploy/params.py`, `env_cfg_flat.py`, `mdp/rewards.py`, `mdp/commands.py`)
- https://github.com/chenpeiting/spider (README, `spider_env_cfg_hybrid.py`, `spider_ik_cpg.py`, `scripts/skrl/deploy_student.py`)
- https://github.com/ShauryaSen/hexapod-locomotion (README, `scripted_tripod.py`, `hexapod_env_cfg.py`)
- https://github.com/psu-LiBR/IsaacLab-LiBRHexapod (`config/hexapod/README.md`, `hexapod_mimic_env_cfg.py`, `flat_env_cfg.py`)
- https://github.com/lrse/hexapod-locomotion-isaac-sim (README, `velocity_env_cfg.py`, `phantom_x/rough_env_cfg.py`, 파일 목록)
- https://github.com/biorobotics/eigenbot_isaaclab (README, `cpg.py`, `eigenbot_cpg_env_cfg.py`)
- https://github.com/tardigraderesearch/hexapod-rl , https://github.com/riderman10000/hexapod-reinforcement-learning-isaac (README)
- https://github.com/Hiwonder/ROSpider (Jetson_Nano_ROS2: `controller/step_controller.py`, `controller/move.py`)
- https://github.com/isaac-sim/IsaacLab v2.3.1 (트리, `velocity_env_cfg.py`, `spot/flat_env_cfg.py`, `spot/mdp/rewards.py`, `go2/rough_env_cfg.py`, `isaaclab_rl/rsl_rl/symmetry_cfg.py`, `distillation_cfg.py`, `actuators/actuator_pd.py`), v3.0.0 트리
- https://github.com/leggedrobotics/rsl_rl v3.0.1 (`algorithms/ppo.py`, `algorithms/distillation.py`, 모듈 목록)
- https://github.com/leggedrobotics/legged_gym (`legged_robot_config.py`)
- https://github.com/Improbable-AI/walk-these-ways (`scripts/train.py`, `go1_gym/envs/rewards/corl_rewards.py`, `go1_gym/envs/base/legged_robot_config.py`, `legged_robot.py`)
- Lee et al. 2020, arXiv 2010.11251 (PDF 본문 S3, S4)
- Bellegarda & Ijspeert 2022, https://arxiv.org/html/2211.00458
- Miki et al. 2022, https://arxiv.org/html/2201.08117v1 (요약 도구로 읽음)

초록/검색 요약만 본 것: arXiv 2310.07744, 2302.13191, 2511.03167(HTML 요약), 2609.26989, Berkeley EECS-2022-146, PMTG(Iscen et al. 2018), DreamWaQ, RMA.
