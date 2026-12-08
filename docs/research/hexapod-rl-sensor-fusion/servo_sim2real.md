# 저가 위치 서보 보행 정책의 시뮬→실물 전이 조사 (2026-11-15)

대상: ROSpider (HX-35H 버스 서보 18개, 18 Hz 제어, 위치·전압·온도만 되읽음), Isaac Lab 2.3.1 + rsl_rl.
지금 저장소가 모델링한 것(읽고 확인함): `walk_asset.py`의 `ImplicitActuatorCfg`(force drive, kp 100, kd 2, armature 0.01, effort 2.45 N·m, velocity 5.82 rad/s),
`walk_v2.py`의 `randomize_actuator_gains`(kp ×0.6~1.4, kd ×0.5~2.0, reset), 바닥 마찰 0.4~1.0, 몸통 질량 ±0.3 kg, 밀기 ±0.1 m/s,
`walk_v3.py`의 행동 지연 0~d틱(`RSP_ACT_DELAY`), 18 Hz 유지(`RSP_CTRL_HZ`), 이동 시간 램프(`RSP_SERVO_RAMP`), 관측 이력 5,
관측 `joint_vel`에 ±2.0 rad/s 노이즈(실물에는 속도 되읽기가 없음).

표기: **[열어 읽음]** = 원문(저장소 파일, 논문 본문, 문서)을 직접 열어 확인. **[2차]** = 검색 요약이나 다른 글을 거친 것. **[추정]** = 내가 계산하거나 추론한 것.
수치에 출처가 없으면 쓰지 않았다.

---

## 0. 결론 먼저

1. **같은 회사 서보(Hiwonder SpiderPi, LX-224 버스 서보)로 Isaac Gym 정책을 25~30 Hz로 실물에 올린 사례가 있다** (Berkeley 석사 논문 2022). 이 사례는 서보 모델 없이 위치 PD로 학습했고, 관절 되읽기가 느려 관절 위치를 관측에서 뺐으며, **사전 보행(trajectory generator) + 잔차 정책은 실물에서 발 구르기로 무너지고 서보를 뜨겁게 했다**. 지금 v4 구조(삼각보행 사전 + 잔차)와 정확히 같은 위험이다.
2. **위치 되읽기만으로 서보를 식별하는 방법은 성숙해 있다.** BAM(Rhoban)은 진자 시험대 + 위치 로그로 마찰 모델을 맞추고, Feetech STS3215 기록 스크립트는 부하(load)를 읽지 않는다(`load = 0 # TMP`). PACE(ETH, Isaac Lab용)는 공중에 띄운 다리의 인코더 궤적만으로 armature, 감쇠, 쿨롱 마찰, 영점 편차, 명령 지연을 CMA-ES로 맞춘다. 둘 다 구조를 그대로 빌려 HX-35H에 쓸 수 있다. 다만 HX-35H 펌웨어 내부(P 이득, 이동 시간 보간 방식)는 공개 자료가 없어 직접 재야 한다.
3. **Isaac Lab 2.3.1 내장 구동기 중 HX-35H에 맞는 것은 없다.** `DCMotor`는 토크-속도 곡선은 있지만 이동 시간 램프·불감대·전압 의존이 없고, `DelayedPDActuator`는 물리 스텝 단위 지연만 있다. BAM의 전압 제어 서보 식(듀티 = P×오차, 토크 = kt/R·(V·듀티 − kt·q̇))을 `IdealPDActuator` 하위 클래스로 10~20줄에 옮기는 것이 가장 직접적이다.
4. **저주기(≤25 Hz)는 그 자체로 불리하지 않다는 근거가 있다** (ANYmal 8 Hz, LFMC). 저주기 정책이 지연에 더 강했다(5·10 Hz 90 ms, 200 Hz 20 ms). 단, "저수준 제어기가 한 주기 안에 목표를 안정적으로 따라간다"는 전제가 붙는다. ROSpider는 이동 시간 = 한 주기라서 서보가 늘 움직이는 중에 다음 명령을 받으므로, 이 전제가 약하다. 그래서 램프와 지연을 정확히 모델링하는 것이 더 중요해진다.
5. **실물에 없는 관절 속도를 관측에 넣고 있는 것이 지금 가장 큰 불일치다.** Mini Pupper 2(위치만 되읽는 서보, Isaac Lab, 25 Hz) 논문은 25 Hz 유한 차분 속도의 표준편차가 3.17 rad/s여서 사실상 쓸 수 없었다고 보고한다. 시뮬에서도 같은 방식(묵은·양자화된 위치의 차분)으로 만들거나 빼야 한다.

---

## A. 저가 위치 서보에 강화학습 보행을 실제로 올린 사례 (직접성 순)

### A1. Berkeley EECS-2022-146, "Learning to Walk: Legged Hexapod Locomotion from Simulation to the Real World" (Kawawa-Beaudan, 지도 Zakhor) **[열어 읽음, PDF 본문]**
- URL: https://www2.eecs.berkeley.edu/Pubs/TechRpts/2022/EECS-2022-146.pdf
- 로봇: **Hiwonder SpiderPi**, "$19 LX-224 servo motors from the same manufacturer", 18관절, 최대 1.96 N·m, 최고 5.24 rad/s.
- 서보 서술(원문 요지): 내부 마이크로컨트롤러가 PWM으로 전압을 직접 조절하고, PD는 회로 안에 있어 "gains are unknown and cannot be changed". 속도·토크 되읽기가 없어 Hwangbo식 actuator net(토크 라벨 필요)도, Tan식 DC 모터 모델(kt 등 필요)도 못 썼다고 적었다. 그래서 시뮬에서는 위치 PD를 썼다. PD 이득 수치는 본문에 없다(URDF 부록은 `damping="0" friction="0"`).
- 제어 주기: PyBullet 단계 30 Hz, Isaac Gym 단계 25 Hz (sim dt 0.005 s × decimation 8, PhysX 서브스텝 4). "서브스텝 1 → 4가 결정적이었다, 1이면 다리가 몸 무게에 무너졌다."
- 무작위화: 상태에 균일 노이즈, 마찰 0.5~1.25, 8초마다 밀기. 서보 파라미터 무작위화는 없음.
- 관절 되읽기: "한 번 전 관절을 읽는 데 수 초가 걸려" 25 Hz 정책 입력에 못 씀 → 관절 위치 qt를 뺀 학생 정책을 교사(qt 포함)에서 증류(LSTM 인코더 출력과 행동 MSE). qt 없이 처음부터 학습하면 보상이 불안정하고 수렴하지 않았다.
  - ROSpider는 18개 읽기가 약 18 Hz로 된다고 기록돼 있어 이 문제보다는 낫다(공식 SDK 경로 차이로 보임, [추정]).
- 실물 결과에서 **ROSpider에 직접 걸리는 것**:
  - 사전 보행 + 잔차(WP-FT-B) 정책의 "rapid foot tapping"은 실물에서 제자리걸음이 됐고 "heats up the motors significantly". 원인으로 시뮬의 낮은 바닥 마찰에서 발을 끌며 나가던 동작이 실물 고무 발에서는 잡혀 버린 것을 들었다.
  - 험지에서도 사전 없는(PF) 정책이 3개 장애물을 넘었고 사전 있는(WP) 정책은 거의 1개만 넘었다. "methods with motion priors fare worse than methods without priors".
- 의미: v4의 삼각보행 사전 + 잔차는 시뮬 계단 성적은 좋지만, 같은 계열 하드웨어에서 사전 구조가 실물 전이에 불리했다는 기록이 있다. 발 마찰을 시뮬에서 높은 쪽까지(고무 발) 넣고, 발끌기·빠른 탭을 벌점하는 것이 필요하다.

### A2. "Versatile Locomotion Skills for Hexapod Robots" (Qu, Li, Zakhor, Yu, Zhang; arXiv 2412.10628, 2024) **[열어 읽음, HTML]**
- URL: https://arxiv.org/html/2412.10628v1
- 로봇: Hiwonder SpiderPi ("$600", "no real time joint feedback"), L515 깊이 + T265, Raspberry Pi에서 실행. Isaac Gym.
- 교사(높이 지도 + 관절 피드백 특권) → 학생(깊이 영상 320×240 + VIO). 계단 단 높이 커리큘럼 4.5 → 18 cm.
- 제어 주기, PD, 지연, 서보 모델은 본문에 없다(문장 단위로 찾아 확인).
- **배터리**: "failure rate for all three tasks increases when the battery is low … around 10 rather than the nominal 12 volts." 전압 의존 무작위화의 직접 근거.

### A3. "Reinforcement Learning on Cost-Constrained Quadrupedal Hardware" (Weddington, Ölveczky, Baccus; arXiv 2607.26434, 2026-07) **[열어 읽음, HTML]**
- URL: https://arxiv.org/html/2607.26434v2 , 코드 github.com/baccuslab/SpotDMouse (P2-Terrain_Challenge) — 저장소는 열지 않았다.
- 로봇: Mini Pupper 2, 브러시 DC 위치 서보, ESP32 경유 직렬. **위치만 되읽음**(속도·토크는 0에 가까움).
- 지연 측정: 1~10 Hz 사인 명령과 측정 위치의 상호상관 → **76 ms**, 1~6 Hz에서 일정, 3 Hz 위에서 추종 저하.
- 하드웨어 정책 25 Hz, 시뮬 물리 500 Hz. Isaac Lab + rsl_rl.
- 시뮬 구동기: `DelayedPDActuatorCfg`, Kp 70, Kd 1.2, friction 0.03, armature 0.005, effort 5.0 N·m, velocity 10.5 rad/s, 지연 33~43 물리 스텝(약 66~86 ms).
- 25 Hz 유한 차분 속도 σ = 3.17 rad/s, 위치 노이즈 σ = 0.101 rad. LSTM 배치에서는 관절 토크·선속도를 0으로 채웠다.
- 서보 모델 비교: 해석적 PD RMSE 0.1~1.8 rad, 관절별 학습 MLP 서보 0.003~0.03 rad (3회 반복 루프, 관절당 390 샘플).
- 구조 비교(76 ms 지연): MLP와 LSTM 보상 271, GRU 72, Transformer −85.8. +320 ms 추가 관측 지연에서 LSTM이 보행 진폭을 더 유지(0.49 vs 0.16).
- 의미: HX-35H와 가장 비슷한 조건(위치만, 직렬 버스, 25 Hz, Isaac Lab)의 공개 수치. 지연은 측정해서 범위로 넣었고, 속도 관측은 쓸 수 없는 수준이었다.

### A4. Open Duck Mini v2 + BAM (Feetech STS3215 버스 서보, MuJoCo Playground) **[열어 읽음, 저장소 파일]**
- URL: https://github.com/apirrone/Open_Duck_Mini , https://github.com/apirrone/Open_Duck_Playground , https://github.com/apirrone/Open_Duck_Mini_Runtime
- `docs/sim2real.md`(v2 브랜치): 모터 모사가 핵심이며 다르면 "won't work, or at worst, produce chaotic movements". STS3215 7.4 V 식별은 BAM으로 했고 `bam.to_mujoco` 값을 MJCF의 damping, kp, frictionloss, armature, forcerange로 넣는다.
- `xmls/joints_properties.xml` 기본 클래스 `sts3215`: damping 0.60, frictionloss 0.052, armature 0.028, position 액추에이터 kp 17.8, kv 0, forcerange ±3.35.
  (`open_duck_mini_v2_backlash.xml`에서는 hip_yaw 관절이 damping 0.56, frictionloss 0.068, armature 0.027로 조금 다르다.)
- 백래시: 각 관절 옆에 ±0.5°(±0.008727 rad) 범위의 수동 힌지(damping 0.01, armature 0.01). 학습 과제 이름 `flat_terrain_backlash`.
- `joystick.py`: ctrl_dt 0.02(50 Hz), sim_dt 0.002, action_scale 0.25, max_motor_velocity 5.24 rad/s로 목표 변화를 자름, 행동 지연 0~2 스텝, IMU 지연 0~2 스텝, 관측에 지난 행동 3개와 motor_targets 포함, 비대칭 critic(privileged_state).
- `common/randomize.py`: 바닥 마찰 U(0.5,1.0), frictionloss ×U(0.9,1.1), armature ×U(1.0,1.05), 몸통 COM ±0.05, 링크 질량 ×U(0.9,1.1), 몸통 질량 ±0.1, 관절 영점 ±0.03 rad, kp ×U(0.9,1.1). 감쇠는 무작위화하지 않음.
  → 식별을 한 뒤에는 무작위화 폭을 ±10 % 수준으로 좁혔다는 점이 눈에 띈다(지금 ROSpider kp ×0.6~1.4, kd ×0.5~2.0과 대비).
- 런타임 `v2_rl_walk_mujoco.py`: control_freq 50, 서보 P 30, D 0(머리 P 8), 속도 제한 코드는 주석 처리.
- 실물 결과 수치는 공개 문서에 없다(영상만).

### A5. ToddlerBot (Dynamixel XC330 등, MuJoCo/MJX, 50 Hz) **[열어 읽음, arXiv HTML v4]**
- URL: https://arxiv.org/html/2502.00893v4 , 문서 https://hshi74.github.io/toddlerbot/tools/02_sysID.html (문서는 열지 않음)
- 구동기 모델(Grandia et al. 참고): τm = kp(q̂ − q) − (kd_min + kd)q̇, 수동 저항 τf + d·q̇, armature, 속도에 따른 토크 한계(τmax 일정 → q̇_τmax부터 선형 감소 → q̇max에서 0), 감속용 τ_brake 별도.
- "even with kd=0" 전원을 켜면 추가 감쇠가 크다 → kd_min 항. (전압 제어 서보의 역기전력 감쇠 kt²/R과 같은 현상으로 본다, [추정])
- 식별: 처프 명령의 위치 추종 데이터로 9개(damping, frictionloss, armature, τmax, q̇_τmax, q̇max에서의 τ, q̇max, kd_min, τ_brake) 최적화. 평균 추종 오차 1.3°. XC330 예: damping 0.0036, armature 0.0040, frictionloss 0.036, τmax 0.76, kd_min 0.384, τ_brake 1.75.
- "Dynamixel motors of the same model have nearly identical dynamics parameters" → 모델당 한 번 식별로 두 번째 로봇에 그대로 전이.
- 한계로 "does not consider motor temperature and is less accurate when close to the performance limit".

### A6. Petoi Bittle, "Closing the Sim-to-Real Gap for Ultra-Low-Cost, Resource-Constrained, Quadruped Robot Platforms" (Jabbour et al., Sim2Real 워크숍 2022) **[열어 읽음, PDF]**
- URL: https://sim2real.github.io/assets/papers/2022/jabbour.pdf
- 서보에 엔코더가 없음 → 관절 각을 관측에서 뺌(42차원). PyBullet + PPO.
- **시뮬에 1° 불감대**를 넣음("can only be commanded by joint actions changes that are 1° or larger").
- 실물 서보는 이전 명령을 끝내야 다음 명령을 받음 → 시뮬 정책이 도달 못 할 큰 목표를 내서, 실물에서는 후행 이동 평균으로 행동을 다듬음.
- IMU 좌표가 시뮬과 반대(180° 회전)였던 것도 실물 문제로 적음.

### A7. Minitaur, Tan et al. 2018, "Sim-to-Real: Learning Agile Locomotion For Quadruped Robots" **[열어 읽음, PDF]**
- URL: https://arxiv.org/abs/1804.10332
- 위치 제어지만 Bullet의 구속식 위치 제어 대신 이상적 DC 모터 식 τ = Kt·I, I = (Vpwm − Vemf)/R, Vemf = Kt·q̇, Vpwm = V·(kp(q̄ − q) + kd(q̄̇ − q̇)) + 전류-토크 포화를 조각 선형으로.
  "if large gains are used, the motors can remain stable in simulation but oscillate in reality" (구속식 PD의 문제).
- 지연 측정: 한 스텝 PWM 스파이크를 보내 움직임이 보고될 때까지. PD 3 ms, TX2 정책 15~19 ms. 시뮬은 관측 이력을 시간에 맞춰 선형 보간.
- 무작위화 표: 질량 80~120 %, 모터 마찰 0~0.05 N·m, 관성 50~150 %, 모터 세기 80~120 %, 제어 스텝 3~20 ms, 지연 0~40 ms, **배터리 전압 14.0~16.8 V**, 바닥 마찰 0.5~1.25, IMU 편향 ±0.05 rad, IMU 노이즈 0~0.05 rad.
- "both accurate actuator model and latency simulation are important. Without either of them, the learned controllers do not work on the real robot." 기본 시뮬로 학습한 것은 실물에서 바로 넘어짐.

### A8. 기타 (낮은 직접성)
- **spot_mini_mini** (OpenQuadruped) **[열어 읽음, README]**: https://github.com/OpenQuadruped/spot_mini_mini — PyBullet, 베지어 보행 위에 발끝 XYZ 잔차 12 + 높이 2를 학습(스크립트 이름상 ARS). 지형·링크 질량·발 마찰 무작위화. 서보 종류·주기·서보 모델은 README에 없음. 실물 영상만 있음.
- **Hackster "spider bot" (Big Bertha)** **[열어 읽음]**: https://www.hackster.io/team-big-b/spider-bot-ddf11d — MG995 취미 서보 12개, Isaac Lab PPO, 50 Hz. 서보 모델·무작위화 없이 "98% tracking in Isaac vs. 35% in Gazebo". 서보 지연·마찰 무작위화를 다음 할 일로 적음. 서보 모델이 없으면 다른 엔진에서 크게 무너진다는 약한 근거.
- **Pupper v3 (pupperv3-mjx)**: 저장소 첫 화면에 설정 수치가 없어 확인하지 못함. Pupper v3는 위치 서보가 아니라 BLDC 계열로 알고 있음 **[미확인]**.
- **Hiwonder JetHexa / PuppyPi, PhantomX에 RL을 실물로 올린 공개 저장소**: 이번 검색으로 찾지 못함.
- **Berkeley Humanoid Lite**: 서보가 아니라 자체 BLDC 구동기라 제외. 열지 않음.

---

## B. 위치 되읽기만으로 서보 식별하기

### B1. BAM: Better Actuator Models (Rhoban) **[열어 읽음, 문서·소스]**
- URL: https://github.com/Rhoban/bam , https://bam.readthedocs.io , 논문 Duclusaud et al., ICRA 2025, arXiv 2410.08650.
- 지원 서보(README): Dynamixel MX-64, MX-106, XL-320, XL330-M288-T, eRob80:50, eRob80:100, Feetech STS3215. `bam/params`에는 waveshare_st3025도 있음.
- **시험대**: 출력축에 진자(가벼운 팔 + 끝 추). 팔 길이·추 질량을 여러 개, 수직 기준 ±90° 흔들 수 있게. 반드시 기록할 값은 추 질량, 팔 길이, 팔 질량. 논문(MX): 추 0.5/1/1.5 kg × 팔 0.1/0.15/0.2 m × P 이득 4/8/16/32, 액추에이터당 6초 로그 약 100개.
- **궤적 4종, 각 6초** (문서 acquisition): `sin_time_square`(sin(t²), 점점 빨라짐), `lift_and_drop`(2초간 −π/2로 올린 뒤 토크 끔: 점성 마찰과 역기전력 감쇠 분리), `up_and_down`(0 → π/2 → 0.8·π/2, 정지 마찰·부하 의존), `sin_sin`(다중 주파수).
- P 이득: 제조사 기본값과 그 1/6, 1/4, 1/2 등으로 여러 번. XL-330은 50/100/200/300/400.
- 기록 항목: timestamp, position, speed, load, input_volts, goal_position, torque_enable. Feetech `record.py`는 실제로 `load = 0  # TMP`, 온도 0으로 두고 위치·속도·전압만 읽는다.
- 전처리: `bam.process --dt 0.005` (고정 간격으로 재표본).
- **맞춤**: `bam.fit --method cmaes --trials 100000`, 목적함수는 시뮬·측정 위치 MAE. `--validation_kp`로 한 P 이득의 로그를 검증용으로 뺌. `--reset_period`로 N초마다 시뮬을 로그에 다시 맞춤.
- **모델 M1~M6** (theory/models): 마찰 상한 τfm을 계산해 정지 토크를 [−τfm, τfm]으로 자름.
  - M1 쿨롱-점성: τfm = Kv|θ̇| + Kc
  - M2 + Stribeck, M3 + 부하 의존 Kl|τm − τe|, M4 = M2 + M3, M5 방향성 부하 의존, M6 + 2차 항.
  - 논문 결과(검증 MAE, M1 대비 최선 모델 개선 배율): MX-64 2.93, MX-106 2.02, eRob80:100 2.34, eRob80:50 1.51. Dynamixel은 M5까지 개선, M6 추가 이득 없음. 백래시는 다루지 않음. 지연은 분석하지 않았고 온도도 제외.
- **서보 내부 모델** (`bam/actuator.py`, `VoltageControlledActuator`):
  - 듀티 = (q_target − q) × kp × error_gain, [−max_pwm, max_pwm]으로 자름(전류 제한이 있으면 역기전력 중심 창으로 먼저 자름), 전압 = vin × 듀티.
  - 토크 = kt·V/R − kt²·q̇/R (역기전력 포함 DC 모터).
  - 시험대 파라미터: `q_offset`(±0.1 rad), `command_delay`(0~0.05 s, 이웃 표본 선형 보간).
- **STS3215 클래스** (`bam/feetech/actuator.py`): vin 7.4, kp 32, error_gain 0.166(오실로스코프로 측정), max_pwm 0.97. 펌웨어가 목표를 최고 속도로 제한해 P 제어기에 넣으므로 상태가 있는 모델(`q_target_smooth`, `max_velocity` 파라미터). ← HX-35H의 이동 시간 보간과 같은 종류의 펌웨어 동작이다.
- STS3215 m1 식별값(`params/feetech_sts3215_7_4V/m1.json`): R 약 2.48, kt 약 1.18, armature 약 0.026, q_offset 약 −0.051, max_velocity 약 5.29, command_delay 약 0.001, friction_base 약 0.052, friction_viscous 약 0.060.
- **MuJoCo 상수 변환** (`bam/to_mujoco.py`, 폐지 예정 표시): kp = error_gain·kp_fw·vin·max_pwm·kt/R, damping = friction_viscous + kt²/R, frictionloss = friction_base, armature, forcerange = vin·kt/R.
  - [추정] STS3215 m1을 넣으면 kp 18.1, damping 0.62, forcerange 3.52, 무부하 속도 vin/kt 6.3 rad/s. Open Duck의 17.8 / 0.60 / 3.35와 거의 같다. 즉 Open Duck MJCF 값은 BAM M1을 상수로 굳힌 것이다.
  - **역기전력 감쇠 kt²/R(0.56)이 감쇠의 대부분**이고 진짜 점성 마찰(0.06)은 작다. 지금 ROSpider kd 2.0을 정한 근거가 없는 것과 대비된다.
- **MuJoCo 사용** (usage/mujoco_cpu): MJCF 관절을 `motor`로 두고 `MujocoController.update()`를 매 `mj_step` 전에 부름. 매 스텝 `dof_frictionloss`, `dof_damping`, armature를 덮어씀. 배터리 내부 저항 전압 강하 옵션(`vin_drop_resistance`, `vin_min`), 이전 스텝 값을 씀.
- **mjlab (MuJoCo Warp) 사용** (usage/mjlab_gpu): `BamActuatorCfg`에 `vin_range`(환경마다 전압), `vin_drop_resistance_range`, `vin_min`, `friction_scale_range`, `delay_min_lag/max_lag`(시뮬 스텝). 무작위값은 시작 때 한 번 뽑아 리셋 후에도 유지. 같은 배터리 관절은 한 cfg로 묶어야 전압 강하가 맞음.
- **Isaac Lab 이식**: BAM이 Isaac Lab을 지원한다는 문서는 없다. 이식은 두 단계로 나눈다.
  1. M1 수준은 상수로 바뀐다(위 `to_mujoco` 식). 다만 Isaac Lab의 `DCMotor`는 선형 구간에 역기전력 감쇠가 없고 포화 구간에만 토크-속도 경계가 있어 BAM 식과 같지 않다(아래 C1). 정확히 하려면 하위 클래스를 쓴다.
  2. M2~M6의 부하 의존 마찰은 "정지 토크를 마찰 상한으로 자르는" 구속식이라 명시적 토크로 옮기면 정지 상태에서 떨린다. Isaac Sim 5.x의 관절 정지/동마찰(아래 C1)을 매 스텝 갱신하거나, tanh로 다듬은 쿨롱 마찰로 근사해야 한다 [추정]. 처음에는 M1로 충분하다고 본다(Dynamixel에서 M1 대비 개선 2~3배는 위치 MAE 기준이고, 보행 전이에 얼마나 중요한지는 보고가 없다).
- **HX-35H에 BAM을 그대로 쓸 수 있나**: 기록기·액추에이터 클래스를 새로 써야 한다. 기록 형식(JSON의 position, goal_position, input_volts, torque_enable)은 HX-35H가 줄 수 있는 것과 맞다(speed·load는 0으로). 다만 `kp`와 `error_gain`을 모르므로 `error_gain_ratio`처럼 맞춤 파라미터로 열어야 하고, 이동 시간 보간은 STS3215의 `q_target_smooth`처럼 상태 있는 compute_control로 직접 넣어야 한다. BAM의 맞춤이 speed 필드를 쓰는지는 확인하지 못했다 **[미확인]**.

### B2. PACE (ETH RSL, Isaac Lab용) **[열어 읽음, README와 논문 HTML 앞 절반]**
- URL: https://github.com/leggedrobotics/pace-sim2real , 논문 Bjelonic, Tischhauser, Hutter, IJRR 2026, https://arxiv.org/abs/2509.06342 , Apache-2.0.
- 식별 대상(관절마다): armature Ia, 점성 감쇠 d, 쿨롱 마찰 τf, 영점 편차 q̃b + 전역 명령 지연 Td. 모델 Ia·q̈ + d·q̇ = sat(Pτ(q̂ − q + q̃b) − Dτ·q̇ + τcomp) + τf. **PD 이득은 아는 것으로 가정**, 포화는 제조사 값.
- 데이터: 받침대에 고정하고 공중에서, 인코더만. 처프 20~40 s, 0.1 Hz → 10 Hz(구조 한계에 따라 ANYmal 2 Hz, Tytan 8 Hz).
- 목적: 관절 위치 MSE의 시간 평균, 4096 병렬 환경에서 CMA-ES(σ 0.5, [−1,1] 정규화).
- "reliable policy transfer without randomization of dynamic parameters" (식별 후 동역학 무작위화 없이).
- Isaac Sim 5.0 권장(관절 점성·동마찰은 5.0 미만에서 지원 안 됨). `PaceDCMotorCfg` 제공.
- 다른 로봇에 Sony Aibo, NAO가 있다고 적혀 있으나 서보 구동이라는 서술은 본문에서 찾지 못했다.
- 의미: Isaac Lab 2.3.1 + Isaac Sim 5.1 환경에 바로 맞는 도구. HX-35H는 내부 P 이득을 모르므로 PACE 파라미터에 kp_eff(와 이동 시간 보간 방식)를 추가해야 한다.

### B3. Actuator net (Hwangbo et al. 2019, Isaac Lab `ActuatorNetMLP`/`LSTM`)
- Isaac Lab의 actuator net은 **토크를 출력**한다(`torque_scale`, 입력은 위치 오차·속도 이력) **[열어 읽음, actuator_cfg.py]**. 학습에 토크 라벨이 필요하다. HX-35H는 전류·토크를 읽지 못하므로 그대로는 못 쓴다. Berkeley 논문도 같은 이유로 포기했다 **[열어 읽음]**.
- 대안: Mini Pupper 2 논문처럼 "명령 이력 → 다음 위치" 서보 MLP는 위치만으로 학습된다(RMSE 0.003~0.03 rad) **[열어 읽음]**. 하지만 Isaac Lab에 넣으려면 위치를 토크로 바꾸는 단계가 필요해 바로 쓰기 어렵다 [추정].
- SaturnLite 육족(32 kg, 방수 관절 모터) 연구에서 actuator net은 평지는 됐지만 계단은 실패했다(학습 데이터가 평지 후진뿐) **[열어 읽음, arXiv 2503.01255]**.

### B4. ROSpider용 한 다리 받침대 식별 절차 (제안)

전제: 몸통을 받침대에 고정, 한 다리만 공중. 승인 후에만 한다. 온도 60 °C에서 멈춤(지금 기준 65 °C 경고보다 낮게). 단계마다 서보 한 개씩.

**0. 기록 준비**
- 로그 항목: 호스트 단조 시각(쓰기 직전, 읽기 응답 도착), goal(눈금), move_time(ms), position(눈금), 전압, 온도. BAM JSON 형식으로 저장하면 나중에 BAM 도구를 쓸 수 있다.
- 한 서보만 읽으면 주기가 얼마나 빨라지는지 먼저 잰다(읽기 1회 약 1.22 ms는 계산값, 실측 아님). 지터는 `bam.jitter`처럼 간격 분포로 본다.
- 전압은 배터리를 바꿔 가며(만충 약 12.4 V, 중간, 10.4 V 근처) 같은 시험을 되풀이한다. 가능하면 가변 전원 10.2~12.6 V.

**1. 지연 (transport delay)**
- 작은 계단(5~10°, move_time 0)을 보내고 첫 1눈금 이상 변화가 읽힐 때까지 시간. 20회 이상 반복해 분포로.
- 1~6 Hz 사인(진폭 5~10°, move_time = 주기)과 측정 위치의 상호상관 (Mini Pupper 2 방법).
- 읽기 자체의 지연(응답에 담긴 위치가 언제 값인지)은 분리할 수 없으므로 "명령 → 관측" 왕복 지연으로 정의한다. 시뮬에도 그 정의로 넣는다.

**2. 이동 시간 보간 방식**
- 같은 목표를 move_time 0, 55 ms(한 주기), 200 ms, 1000 ms로. 위치 곡선이 직선 램프인지, 시작점이 "현재 실제 위치"인지 "이전 목표"인지 본다.
- 서보가 아직 따라오는 중(이전 램프 중간)에 새 명령을 넣어 시작점을 확인한다. 지금 시뮬 `RSP_SERVO_RAMP`는 "이전 램프 끝값(=이전 목표)에서 시작"을 가정한다.

**3. 최고 속도 vs 전압, 토크-속도**
- 공중, 부하 없이 큰 계단(30~60°, move_time 0). 직선 구간 기울기 = 최고 속도. 전압 3단계.
- 같은 시험을 진자 추(예: 팔 0.1 m에 0.2/0.5 kg)로 올리는 방향·내리는 방향 둘 다. 속도가 부하에 따라 줄면 토크-속도 경계(역기전력), 안 줄면 펌웨어 속도 제한이다(STS3215는 펌웨어 제한이 있었음).
- 사양(RobotShop 판매 페이지) 0.18 s/60° @11.1 V = 5.82 rad/s, 정지 전류 3 A, 정지 토크 35 kg·cm(3.43 N·m) **[2차, 판매처 수치]**.
  [추정] 정지값으로 kt ≈ 3.43/3 = 1.14 N·m/A, R ≈ 11.1/3 = 3.7 Ω이면 무부하 속도 V/kt ≈ 9.7 rad/s로 사양 5.82와 맞지 않는다. 사양 속도가 펌웨어 제한이거나 부하 상태 값일 수 있다. 그래서 이 시험이 필요하다.

**4. 유효 강성(kp_eff), 불감대, 백래시**
- 진자 추를 여러 각도에 두고 고정 목표를 명령. 정상 오차 e와 중력 토크 τ = m·g·l·cosθ로 kp_eff = Δτ/Δe, 그리고 오차가 몇 도에서 포화되는지.
- 목표를 1눈금(0.24°)씩 천천히 올렸다 내리기: 처음 움직이는 눈금 = 불감대, 올릴 때와 내릴 때의 차이 = 불감대 + 백래시. 판매처 정확도 0.3°.
- Bittle은 1° 불감대를 넣었고, Open Duck은 ±0.5° 백래시 관절을 넣었다 **[열어 읽음]**.

**5. 마찰**
- HX 계열에 토크 끄기(언로드) 명령이 있으면 BAM `lift_and_drop`: 올린 뒤 토크를 끄고 떨어지는 곡선 → 쿨롱·점성 마찰과 기어 관성(armature). 공식 SDK에 언로드 명령이 있는지는 이 조사에서 확인하지 않았다 **[미확인]**.
- 없으면 느린 삼각파(0.1 Hz)를 부하별로 → 위치 오차 고리의 폭.

**6. 처프 (맞춤용 주 데이터)**
- 실제 배치와 같은 18 Hz, move_time = 한 주기, 0.1 → 4 Hz, 진폭 5~20°, 20~40 s. 18 Hz 명령의 나이퀴스트가 약 9 Hz라 4 Hz 위는 의미가 적다 [추정].
- 공중, 진자 추 2~3종. coxa·femur·tibia 각각.

**7. 하중 아래 처짐 (승인 필요, 걷지 않음)**
- 바닥에 선 자세에서 관절별 명령-측정 정상 오차. 시뮬에서 같은 자세의 관절 토크를 계산해 kp_eff를 다시 확인. 온도 상승 곡선도 같이 기록(이미 3분 54 °C 기록 있음).

**8. 맞춤**
- Isaac Lab에서 한 다리(고정 몸통) 환경을 4096개 띄우고 PACE식 CMA-ES로 맞춘다. 파라미터: 지연, kp_eff(=error_gain×kp_fw), 정지 토크(V), 속도 제한(V), 불감대, 쿨롱 마찰, 점성 마찰, armature, 영점 편차, 램프 시작점 규칙(이산 선택).
- 검증: BAM처럼 한 부하나 한 전압의 로그를 빼고 맞춘 뒤 그 로그로 MAE를 본다.
- 서보 2~3개로 되풀이해 개체 차이를 잰다. ToddlerBot은 같은 모델 Dynamixel이 거의 같았다고 했지만 HX-35H도 그런지는 모른다.
- 결과로 무작위화 범위를 "맞춘 값 ± (개체 차이 + 맞춤 불확실성)"으로 좁힌다(Open Duck은 ±10 %, PACE는 무작위화 없이).

---

## C. Isaac Lab 2.3.1에서 쓸 수 있는 것 **[열어 읽음, v2.3.1 태그 소스]**

### C1. 구동기 (`source/isaaclab/isaaclab/actuators/actuator_pd.py`, `actuator_cfg.py`, `actuator_net.py`)
- `ImplicitActuator`: PhysX 드라이브가 PD를 계산. compute는 보상용 추정 토크만 계산(`computed_effort = stiffness·err_pos + damping·err_vel + ff`). 지금 ROSpider가 쓰는 것.
- `IdealPDActuator`: τ = kp(q_des − q) + kd(q̇_des − q̇) + τff, effort_limit로 자름. 명시적 구동기는 시뮬에 stiffness·damping 0을 쓰고 토크만 보낸다(`articulation.py`).
- `DCMotor`: `saturation_effort`(정지 토크), `velocity_limit`, `effort_limit`(연속 토크). 상한 = saturation·(1 − q̇/velocity_limit)을 effort_limit로 캡, 하한 = saturation·(−1 − q̇/velocity_limit)을 −effort_limit로 캡. PD 계산 토크를 이 사이로 자른다.
  - [추정] 이 식은 포화된 뒤에만 역기전력처럼 동작하고, 선형 구간(오차가 작을 때)에는 역기전력 감쇠가 없다. BAM 식은 언제나 −(kt²/R)·q̇가 붙는다. 둘을 같게 하려면 DCMotor의 damping에 kt²/R을 넣고 saturation 경계를 q̇ 항 없이 쓰는 하위 클래스가 필요하다.
- `DelayedPDActuator`: `min_delay`, `max_delay` 단위는 **물리 스텝**("Minimum number of physics time-steps…"), 리셋 때 환경마다 정수로 뽑음(상한 포함). 위치·속도·토크 명령 모두 같은 지연 버퍼.
  - ROSpider는 sim dt 5 ms이므로 0~11 스텝이면 0~55 ms(0~1틱). 지금 행동 항의 틱 단위 지연보다 세밀하다.
- `RemotizedPDActuator`: 각도별 토크 한계 표(`joint_parameter_lookup`: 각도, 전달비, 최대 토크). 링크 구조 관절용.
- `ActuatorNetMLP`/`ActuatorNetLSTM`: 토크 출력 네트워크(`network_file`, `pos_scale`, `vel_scale`, `torque_scale`, `input_order`, `input_idx`). 토크 라벨이 없어 HX-35H에는 맞지 않음.
- 공통 cfg: `armature`, `friction`(정지), `dynamic_friction`, `viscous_friction`. `write_joint_friction_coefficient_to_sim` docstring: Isaac Sim 5.0 이상에서 정지·동·점성 마찰을 모두 쓴다. **단위는 docstring에 없다**. actuator_cfg의 friction 설명은 "전달되는 공간 힘의 비율"이라는 표현이 있어 토크 단위가 아닐 수 있다 → 쿨롱 마찰 토크를 정확히 넣으려면 구동기 compute에서 직접 빼는 편이 안전하다 [추정].

### C2. 이벤트 (`source/isaaclab/isaaclab/envs/mdp/events.py`)
- `randomize_actuator_gains(stiffness_distribution_params, damping_distribution_params, operation, distribution)`: 각 구동기의 `stiffness`·`damping` 버퍼를 바꾸고, **암시적일 때만** 시뮬에 씀. 명시적 구동기는 버퍼만 바뀌는데 compute가 그 버퍼를 쓰므로 동작한다(코드에서 추론).
- `randomize_joint_parameters(friction_distribution_params, armature_distribution_params, lower/upper_limit_distribution_params)`: Isaac Sim 5.0+에서 동·점성 마찰도 같이(동마찰은 정지 마찰 이하로 캡). armature는 `write_joint_armature_to_sim`.
- `randomize_rigid_body_mass`(add/scale/abs, `recompute_inertia`), `randomize_rigid_body_com`(초기화 때만 권장, CPU 텐서), `randomize_rigid_body_material`(버킷, 장면 전체 64000 재질 한계), `apply_external_force_torque`, `push_by_setting_velocity`(실제로는 현재 속도에 더함), `randomize_physics_scene_gravity`(전 환경 공통), `randomize_rigid_body_collider_offsets`.
- 전압·이동 시간·불감대 같은 서보 고유 무작위화는 내장 이벤트가 없다 → 구동기 클래스 안에서 reset 때 뽑는다.

### C3. 관측 이력과 지연
- `ObservationTermCfg.history_length`, `flatten_history_dim`, 그룹 단위 `history_length`. 관측 지연 필드는 **없다**(`manager_term_cfg.py`).
- `isaaclab/utils/buffers/`에 `delay_buffer.py`, `circular_buffer.py`, `timestamped_buffer.py`가 있다. 관측 함수 안에서 `DelayBuffer`로 관절별 지연(묵은 값)을 만들 수 있다.
- 다른 사람들의 저주기 모사: decimation으로 정책 주기를 정하고 그 사이 목표를 유지(ZOH)하는 것이 기본. Open Duck은 목표 변화를 max_motor_velocity × dt로 자른다. Mini Pupper 2는 `DelayedPDActuator`로 66~86 ms 지연. 이동 시간처럼 한 주기 동안 보간하는 공개 사례는 찾지 못했다(ROSpider의 `RSP_SERVO_RAMP`가 이것).

---

## D. 지연·저주기·묵은 관절 값에 강한 정책

### D1. 저주기 근거
- **LFMC** (Gangapurwala, Campanaro, Havoutis, ICRA 2023, arXiv 2209.14887) **[열어 읽음, PDF 본문]**: ANYmal C, 정책 5~200 Hz 비교, 8 Hz로 실물 1.5 m/s.
  - 표 I(πb:0가 넘어지기 직전까지 버틴 최대 구동 지연, 5 ms 해상도), PDF 텍스트 추출로 읽은 값: 5 Hz 90 ms, 10 Hz 90 ms, 25 Hz 65 ms, 50 Hz 50 ms, 100 Hz 30 ms, 200 Hz 20 ms. (표 줄바꿈이 깨져 있어 짝은 다시 확인 필요.)
  - 25 Hz 이하 정책은 실물에서 떨림이 없었고, 200 Hz는 떨림. 5 Hz는 저속만 되고 회복을 못 함.
  - 관절 상태 이력은 고주파 정책에 더 중요. 관절 이력을 10 Hz로 샘플하면 그 항의 기울기가 0에 가까웠고 200 Hz로 샘플해야 의미가 있었다.
  - 지각 정책 표 II(10 Hz): 거친 땅/계단/벽돌 성공률 π(이력0) 0.94/0.86/0.66 → 이력4+DR 0.95/0.94/0.80. "joint state history is not as effective as doing both" (이력 + DR).
  - 감쇠율을 초 단위 반감기로 맞춤: γ = exp(log0.5 / (f × n_half)), n_half 3 s 사용. [추정] ROSpider γ 0.973 @18.2 Hz는 반감기 25 스텝 = 1.4 s.
  - 전제: "the low-level actuation controller stably tracks the generated joint states". 과감쇠·저감쇠면 저주기에서도 정착 상태에 적응해야 한다(그림 5).
- **Peng et al. 2020** (Laikago 모방) **[열어 읽음, PDF]**: "policy is queried at 30Hz", 상태 = 지난 3 스텝 자세 + 지난 3 행동.
- **SpiderPi 25~30 Hz** (A1), **Mini Pupper 2 25 Hz** (A3) **[열어 읽음]**.

### D2. 방법별 정리
| 방법 | 근거 | ROSpider 적용 |
| --- | --- | --- |
| 관측 이력(관절·행동) | LFMC: 저주기에서는 효과가 작고 DR과 같이 써야 함. Peng 30 Hz: 3스텝. Open Duck: 지난 행동 3개 + motor_targets | 지금 이력 5. 이동 시간 램프 때문에 "보낸 목표"가 관절 상태보다 정보가 많을 수 있어 지난 목표(행동)를 유지 |
| 지연 무작위화 | Tan: 0~40 ms, 측정 기반. Open Duck: 0~2 스텝(50 Hz). Mini Pupper 2: 66~86 ms | 측정 후 범위. 서브틱 단위(5 ms)로, 관절마다 버스 순서 오프셋 추가 |
| 묵은·비동기 관측 | MMDR(Imai et al., arXiv 2109.14549): 과거 관측을 무작위 주기로 뽑아 고유감각·시각 비동기를 모사, A1 실물 **[열어 읽음, 초록만]** | 순환 읽기면 관절마다 나이 0~2틱, 동기 읽기도 읽기 순서로 0~22 ms 차이 |
| 교사-학생 / RMA | Berkeley SpiderPi: qt 없는 학생으로 증류. SaturnLite: RMA, 이력 10 **[열어 읽음]**. RMA 원 논문은 열지 않음 | 관절 속도·접촉 같은 실물에 없는 값을 교사에만 |
| DreamWaQ식 추정기 | arXiv 2301.10602 초록만 확인 **[열어 읽음, 초록]**. 몸 속도·잠재변수 추정, 비대칭 actor-critic이라는 것은 기억에 의존 **[미확인]** | 선속도 대신 잠재 추정. 18 Hz에서의 근거는 없음 |
| 비대칭 critic | Open Duck privileged_state, Olaf critic 특권, ROSpider 이미 적용 | 유지 |
| 순환망(LSTM) | Mini Pupper 2: 지연 강건성 LSTM > MLP. Berkeley: LSTM 인코더 | MLP 730차원에서 바꾸면 웜스타트 불가. 후순위 |

### D3. 관절 속도 관측
- 실물 HX-35H는 속도를 주지 않는다. 지금 시뮬은 PhysX 참 속도에 ±2.0 rad/s 균일 노이즈(`joint_vel`, scale 0.05)를 넣는다.
- 실물에서는 18 Hz 위치 차분이 될 텐데, 순환 읽기면 관절마다 3주기 간격의 차분이고, 0.24° 양자화가 18 Hz에서 0.075 rad/s 계단이 된다 [추정]. Mini Pupper 2의 25 Hz 차분 σ 3.17 rad/s는 시뮬 노이즈 ±2 rad/s보다 크다.
- 권장: 시뮬 관측에서도 "되읽기 모델을 거친 위치의 차분"으로 계산하거나, 정책 관측에서 빼고 critic에만 둔다.

---

## E. 발열

### E1. 강화학습에 온도를 넣은 연구
- **Olaf (Disney, arXiv 2512.16705)** **[열어 읽음, PDF]**: Ṫ = −α(T − T_ambient) + β·τ² (주울 열 ∝ I² ∝ τ², 기계적 발열 무시). 50 Hz로 이산화한 식에 20분 기록을 최소제곱으로 맞춤. 보지 않은 10분 궤적에서 평균 오차 1.87 °C. T_max 80 °C. 온도를 정책 입력으로(클립 구간), CBF 조건 −Ṫ + γT(T_max − T) ≥ 0의 위반량을 벌점. 온도 보상이 없으면 40초에 100 °C, 있으면 추종 오차는 조금 늘고 상승이 크게 느려짐.
- **Learning Thermal-Aware Locomotion Policies for an Electrically-Actuated Quadruped (arXiv 2603.01631)** **[열어 읽음, HTML]**: 모터 하나는 1차 열식 C·Ṫ = −(T − T_E)/R + I²R_d, 전신은 12 모터 + 컴퓨터 + 환경 노드의 열 결합망. 시뮬에서는 열 갱신 구간의 토크 RMS를 입력으로. 정책 관측에 모터 온도 12개, Isaac Gym, Gazebo로 sim2sim. 보상: CBF 위반 벌점(가중 2.0), T_max 60 °C, 클립 55~65 °C, γT 0.35, 초기 온도 [T_max − 25, T_max + 10], 주변 온도 0~35 무작위. A1 + 3 kg: 기준 정책은 약 7분에 무릎 과열로 정지, 제안은 26~27분 이상(배터리 소진까지). 열 파라미터는 다른 논문(Lin et al. 2025)에서 가져옴.
- **Residual policy for thermal safety (arXiv 2605.27046)** **[2차, 검색 요약]**: 명목 정책 위에 온도 연동 잔차 정책, A1 3 kg에서 13분 이상. 열지 않음.

### E2. ROSpider에 적용
- HX-35H는 온도를 되읽으므로 Olaf 방식이 그대로 된다: 서 있기·걷기 기록(온도 + 시뮬에서 같은 자세·동작의 관절 토크)으로 관절별 α, β를 맞춘다. 이미 "서서 3분 54 °C, 낮은 자세 15초 52 °C" 기록이 있다.
- 단계:
  1. 지금 보상(토크 제곱평균 벌점, 기립 토크 벌점)을 유지하되, 열 모델로 시뮬 온도 상태를 굴려 **평가 지표**로 "20분 임무 동안 최고 온도"를 먼저 본다(관측 구조 변경 없음).
  2. 그 다음 온도를 관측에 넣고 CBF 벌점(T_max 60~65 °C)을 쓴다. 관측 구조가 바뀌어 웜스타트가 안 되므로 v5 후보.
- 실용 대책(문헌 근거 약함, 계획서 6.4와 같음): 명령이 없으면 몸을 내려놓고 토크 해제, 걷기·쉬기 교대, 서 있는 자세를 시뮬에서 τ² 합이 최소인 높이·발 벌림으로 고르기 [추정]. 주변 온도·초기 온도를 무작위화해야 정책이 뜨거운 상태에서도 동작한다(2603.01631).
- 판매처 기준 정지 토크 35 kg·cm는 "참고값"이며 연속 부하 권장값이 아니라고 적혀 있다(HX-35HM 페이지) **[2차]**. 시뮬 effort 2.45 N·m(회전 토크)는 맞는 선택이고, 지속 토크는 열로 더 낮을 수 있다.

---

## F. 다른 시뮬레이터 교차 검증과 사전+잔차 정책이 옮겨질 때 실패하는 이유

### F1. 관행
- Humanoid-Gym: Isaac Gym → MuJoCo sim2sim 스크립트(JIT 정책 내보내기 → `sim2sim.py`). README에는 맞춰야 할 설정(decimation, PD 계산 위치)이 적혀 있지 않다 **[열어 읽음, README]**.
- 2603.01631(A1 열): Isaac Gym 학습, Gazebo로 sim2sim **[열어 읽음]**.
- **SaturnLite (arXiv 2503.01255)** **[열어 읽음]**: Webots sim2sim과 실물의 순위가 거꾸로였다. Webots에서는 "정지 마찰 없는 DR"이 가장 좋았고 "정지 마찰 DR"은 떨리고 튀었지만, 실물에서는 정지 마찰 DR만 안정 보행 + 계단 성공, 정지 마찰 없는 DR은 후진만 됐다. → 교차 시뮬 결과를 실물 대용으로 쓰면 안 되고, "두 엔진 모두에서 서보 모델이 같은지"를 먼저 맞춰야 한다.
- 무작위화 표(SaturnLite): armature ×0.8~1.2, 감쇠 ×0.8~1.2, 관절 정지 마찰 ×0.0~1.2, Kp ×0.95~1.05, 모터 세기 ×0.8~1.2, 바닥 마찰 ×0.2~2.0, 탑재물 −2~3 kg, COM ±0.25 m, 밀기 8 s 간격 1 m/s. 측정 정지 마찰/최대 토크 비율 0.98 %(Go1 0.13 %).

### F2. 실패 원인 (근거 있는 것)
1. **관절 구동 방식이 엔진마다 다르다.**
   - 예전 저장소 Gazebo 설정은 `command_interfaces: [position]`이었다 **[열어 읽음, local/archive/rospider/ws/src/rospider_sim_description/config/ros2_controllers.yaml]**. gz_ros2_control의 위치 인터페이스는 속도 인터페이스로 갈 때 "joint_velocity = joint_position_error × position_proportional_gain"(기본 0.1)이고 **[2차, control.ros.org 문서 요약]**, 예전 Gazebo 위치 인터페이스는 관절 위치를 직접 정한다는 답변도 있다 **[2차]**. 어느 쪽이든 토크 한계가 있는 PD 서보가 아니다. Isaac의 kp 100 암시적 PD로 학습한 잔차가 같은 추종을 얻지 못한다.
   - 예전 저장소 기록: 명시적 지연 PD는 kp 40·200 모두 사전 보행만으로 3초 안에 77~96 % 넘어졌고("떨리는 구동기"), 암시적은 0 % → 암시적으로 바꿈(ADR-0018) **[열어 읽음, local/archive/rospider/rl/rospider_rl/robot.py와 CHANGELOG]**. [추정] 다리 링크 관성이 작아 5 ms 명시적 PD가 수치적으로 불안정했을 가능성이 크다. ω = √(kp/I)에서 ω·dt < 2 정도가 필요하므로 armature가 클수록 안정하다. BAM이 STS3215에서 맞춘 armature는 약 0.026 kg·m²로 지금 0.01보다 크다. 명시적 서보 모델로 갈 때 이 점을 먼저 확인해야 한다.
2. **접촉·마찰 차이.** Berkeley SpiderPi: 사전 기반 빠른 발 구르기가 시뮬의 낮은 마찰에서만 앞으로 나갔다 **[열어 읽음]**. Tan: Bullet 기본 구속식 위치 제어가 과감쇠라 민첩한 동작을 제한 **[열어 읽음]**.
3. **시간.** 정책 주기·지연이 다르면 무너진다(ROSpider 자체 기록: 제어 주기가 학습과 다르면 0.952 → 0.389). Gazebo 쪽에서 ros2_control 갱신 주기, 이동 시간 램프, 지연을 Isaac과 같게 맞춰야 한다.
4. **사전 궤적이 서보 한계를 넘는다.** Bittle: 실물 서보가 도달 못 할 목표를 시뮬 정책이 냄 **[열어 읽음]**. ROSpider 계획서 5절: 50 Hz 기준 30펄스 제한이 18 Hz에서 2.28 rad/s가 되어 사전 보행 최고 3.14 rad/s를 자른다. [추정] 사양 5.82 rad/s에서 한 주기(55 ms) 최대 이동은 0.32 rad인데, 부하·저전압에서 속도가 떨어지면 사전 궤적의 위상과 실제 다리가 어긋나고, 잔차는 그 어긋남을 학습한 적이 없다.

### F3. Gazebo 교차 검증 권장 설정 [추정]
- Gazebo 관절은 effort 인터페이스로 두고, Isaac과 **같은 서보 모델 코드**(파이썬이면 같은 함수, C++면 같은 식)를 1 kHz 쪽에서 돌린다. 위치 인터페이스로 비교하면 구동 차이와 접촉 차이가 섞여 원인을 가를 수 없다.
- 먼저 사전 보행만(잔차 0)으로 두 엔진의 관절 궤적·몸 높이·속도를 맞춘 뒤 정책을 비교한다.
- Gazebo Fortress의 기본 물리 엔진(DART로 알고 있음)과 마찰 모델 설정은 확인하지 않았다 **[미확인]**.

---

## G. ROSpider 권장 서보 모델과 무작위화 명세 (초안)

식별 전에는 아래 범위를 넓게, 식별 후에는 "맞춘 값 ± 개체 차이"로 좁힌다.
구현: `IdealPDActuator` 하위 클래스 `HxServoActuator`(물리 스텝 5 ms마다 compute). 정책 쪽 지연·ZOH·램프는 지금 행동 항에서 옮겨 온다.

| 단계 | 파라미터 | 식별 전 범위 | 근거 |
| --- | --- | --- | --- |
| 명령 지연 | `delay_s` (환경마다) | 0~60 ms, 5 ms 단위 | Tan 0~40 ms, Mini Pupper 2 66~86 ms(다른 서보), ROSpider 0~1틱(55 ms). 측정 후 교체 |
| 버스 순서 지연 | `bus_offset_j` | 관절 j의 쓰기 순서 × 0.87 ms (0~15 ms) | 계획서 2.1 계산값(10바이트, 115200 baud), [추정] |
| 이동 시간 램프 | 시작점 규칙, 길이 | 길이 = 한 주기(55 ms) × U(0.9, 1.1), 시작점은 B4-2 결과 | 계획서 6.2, STS3215 `q_target_smooth` |
| 펌웨어 속도 제한 | `v_max(V)` | 5.82 rad/s × (V/11.1) × U(0.8, 1.1) | 판매처 0.18 s/60° @11.1 V [2차], 전압 비례는 계획서 가정 |
| 불감대 | `deadband` | 0.24°~1.0° | 1눈금 0.24°, 판매처 정확도 0.3° [2차], Bittle 1° |
| P 이득 | `kp_eff` (N·m/rad) | 오차 2°~8°에서 정지 토크 포화가 되도록, 대략 25~100 | 근거 없음, 지금 kp 100은 1.4°에서 2.45 N·m. STS3215는 kp 18(≈11°에서 포화). 식별 1순위 |
| 정지 토크 | `tau_stall(V)` | 3.43 × (V/11.1) × U(0.85, 1.05) N·m | 판매처 [2차], BAM forcerange = V·kt/R |
| 연속 토크 캡 | `effort_limit` | 2.45 N·m | 판매처 회전 토크 [2차], 지금 값 |
| 역기전력 감쇠 | `b_emf = kt²/R` | 0.3~0.6 N·m·s/rad | [추정] 정지값 유도 0.35, 속도 사양 유도 0.59. STS3215 0.56 |
| 점성 마찰 | `b_v` | 0.02~0.08 | STS3215 0.060, ST3025 0.020 (BAM params) |
| 쿨롱 마찰 | `tau_c` | 0.03~0.10 N·m (tanh, ε 0.05 rad/s) | STS3215 0.052, ST3025 0.052, XC330 0.036, Minitaur 0~0.05 |
| armature | `armature` | 0.005~0.03 kg·m² | STS3215 0.026, ST3025 0.0044, XC330 0.0040, Mini Pupper 2 0.005 |
| 백래시 | 관측 영점 흔들림 또는 불감대에 흡수 | ±0.5° | Open Duck |
| 영점 편차 | `q_offset` | ±0.03 rad | Open Duck ±0.03, BAM STS3215 맞춤 −0.051 |
| 전압 | `V` (환경마다, 에피소드 중 천천히 감소) | 10.2~12.6 V, 처짐 저항 0~0.3 Ω | 계획서(정지 10.2 V, 정격 11.1 V, 서 있을 때 10.6~10.8 V), SpiderPi 10 V에서 실패 증가, Minitaur 14.0~16.8 V, BAM vin_drop. 처짐 저항 범위는 [추정] |

토크 식 (BAM 전압 제어 서보와 같은 형태):
```
q_int   = 램프·속도 제한을 거친 펌웨어 내부 목표
e       = q_int - q ;  e = 0 if |e| < deadband
tau_m   = clip(kp_eff * e, -tau_stall(V), +tau_stall(V)) - b_emf * dq
tau     = clip(tau_m, -effort_limit, +effort_limit) - b_v * dq - tau_c * tanh(dq / eps)
```
- [추정] 이 식에서 PD의 D 항은 따로 없다(Hiwonder 펌웨어에 D가 있는지 모름). 지금 kd 2.0은 b_emf + b_v(0.3~0.7)보다 크다. ToddlerBot의 "kd=0이어도 큰 감쇠"는 이 b_emf로 설명된다.
- 명시적이므로 armature를 0.01 이상으로 두고, 처음에는 사전 보행만으로 3초 넘어짐 비율을 확인(예전 ADR-0018 재현 시험).

관측(되읽기 모델):
- 위치: 0.24° 양자화, 노이즈 ±0.3°, 동기 읽기면 관절별 읽기 시각 차(0~22 ms), 순환 읽기면 관절별 나이 0~2틱(`DelayBuffer`).
- 속도: 위 위치의 차분으로 계산하거나 정책 관측에서 뺌.
- 전압: 실물이 읽으므로 정책 관측에 넣는 것을 검토(SpiderPi 저전압 실패, 전압 무작위화와 짝). 관측 구조 변경이라 v5 후보.

무작위화 유지·조정:
- 바닥 마찰: 지금 0.4~1.0 → 고무 발을 생각해 상한을 1.25 이상으로(Tan 0.5~1.25, SpiderPi 0.5~1.25, SaturnLite ×0.2~2.0).
- `randomize_actuator_gains` kp ×0.6~1.4, kd ×0.5~2.0은 서보 모델로 옮기면 위 표의 kp_eff, b_emf 범위로 대체.

---

## H. 확인하지 못한 것

- HX-35H 펌웨어: 내부 P(와 D) 이득, 이동 시간 보간의 시작점, 속도 제한 여부, 불감대, 토크 끄기 명령 유무. 공식 데이터시트를 찾지 못했고 판매처 수치만 확인.
- HX-35H 패킷이 LX 계열과 같은지(계획서 2.1도 가정으로 적음).
- Pupper v3, Berkeley Humanoid Lite, RMA 원 논문, DreamWaQ 본문(추정기 구조·제어 주기), MMDR의 지연 범위 수치.
- Hiwonder JetHexa/PuppyPi, PhantomX에 RL을 실물 배치한 공개 저장소(검색으로 찾지 못함).
- Isaac Sim 5.x 관절 정지/동/점성 마찰의 단위와 의미(docstring에 단위 없음).
- BAM 맞춤이 speed 필드를 쓰는지, BAM `trajectory.py`의 정확한 궤적 정의.
- LFMC 표 I의 주파수-지연 짝(텍스트 추출이 깨져 있음).
- gz_ros2_control 위치 인터페이스의 Fortress/Humble 실제 동작(문서 요약만 봄), Gazebo Fortress 기본 물리 엔진.
- SpotDMouse 저장소, ToddlerBot sysID 문서, Open_Duck_Mini_Runtime의 서보 펌웨어 설정 파일은 열지 않음.
- 2605.27046(열 잔차 정책)은 검색 요약만.

## 출처 목록

- Berkeley EECS-2022-146: https://www2.eecs.berkeley.edu/Pubs/TechRpts/2022/EECS-2022-146.pdf
- Versatile Locomotion Skills for Hexapod Robots: https://arxiv.org/html/2412.10628v1
- RL on Cost-Constrained Quadrupedal Hardware: https://arxiv.org/html/2607.26434v2
- BAM: https://github.com/Rhoban/bam , https://bam.readthedocs.io/en/latest/ , https://arxiv.org/html/2410.08650v4
- Open Duck: https://github.com/apirrone/Open_Duck_Mini , https://raw.githubusercontent.com/apirrone/Open_Duck_Mini/refs/heads/v2/docs/sim2real.md , https://github.com/apirrone/Open_Duck_Playground , https://github.com/apirrone/Open_Duck_Mini_Runtime
- ToddlerBot: https://arxiv.org/html/2502.00893v4
- Bittle (Jabbour et al.): https://sim2real.github.io/assets/papers/2022/jabbour.pdf
- Tan et al. 2018: https://arxiv.org/abs/1804.10332
- Peng et al. 2020: https://arxiv.org/abs/2004.00784
- LFMC: https://arxiv.org/abs/2209.14887
- PACE: https://github.com/leggedrobotics/pace-sim2real , https://arxiv.org/abs/2509.06342
- SaturnLite static friction: https://arxiv.org/html/2503.01255v1
- MMDR: https://arxiv.org/abs/2109.14549
- DreamWaQ: https://arxiv.org/abs/2301.10602
- Olaf: https://arxiv.org/abs/2512.16705
- Thermal-aware A1: https://arxiv.org/html/2603.01631v1
- Thermal residual (2차): https://arxiv.org/pdf/2605.27046
- Isaac Lab v2.3.1: https://github.com/isaac-sim/IsaacLab/tree/v2.3.1 (`source/isaaclab/isaaclab/actuators/actuator_pd.py`, `actuator_cfg.py`, `envs/mdp/events.py`, `managers/manager_term_cfg.py`, `assets/articulation/articulation.py`, `utils/buffers/`)
- Humanoid-Gym: https://github.com/roboterax/humanoid-gym
- gz_ros2_control 문서(2차): https://control.ros.org/humble/doc/gz_ros2_control/doc/index.html
- HX-35H 판매처(2차): https://robotshop.com/products/hiwonder-hiwonder-hx-35h-serial-bus-high-voltage-servo-w-double-shaft-35kg-torque-data-feedback
- spot_mini_mini: https://github.com/OpenQuadruped/spot_mini_mini
- Hackster spider bot: https://www.hackster.io/team-big-b/spider-bot-ddf11d
