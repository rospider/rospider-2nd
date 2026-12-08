# ROSpider 센서 융합 / 상태 추정 조사

조사일: 2026-11-15. 대상: Hiwonder ROSpider (버스 서보 18개, 위치만 되읽기 약 18 Hz, 발 접촉 센서 없음), IMU, LD19 2D 라이다, 팔에 단 깊이 카메라(71 × 48°, 0.3–3 m), Jetson Orin Nano 8GB, ROS 2 Humble(Docker), CPU 위주.

이미 정해진 것(`docs/design/final-plan.md` 3, 6, 7절, [docs/research/final-goal/hexapod_navigation.md](../final-goal/hexapod_navigation.md))은 다시 쓰지 않습니다. 이 문서는 그 계획의 약한 곳 네 가지(주행 거리, 높이 지도, 흔들리는 라이다, 정책 관측)를 고치는 방법만 다룹니다.

## 근거 표시

- **[읽음]**: 저장소 README·소스·설정 파일 또는 논문 본문을 직접 열어 읽음. GitHub 메타데이터(기본 브랜치, 라이선스, 마지막 push)는 `gh api`로 2026-11-15에 조회.
- **[요약]**: 웹 검색 결과나 가져오기 도구의 요약으로만 확인함. 원문을 줄 단위로 보지 않음.
- **[추론]**: 위 근거에서 내가 계산하거나 판단한 것.
- **[미확인]**: 확인하지 못함. 쓰기 전에 확인해야 함.

---

## 0. 결론 먼저 (바로 적용할 수 있는 순서)

| 순위 | 할 일 | 효과 | 비용 | 근거 |
| --- | --- | --- | --- | --- |
| 1 | `robot_localization` 설정을 고침: 다리 주행 거리는 `vx, vy`만, IMU는 `vyaw`만. 서로 같은 정보를 두 번 넣지 않음 | 방향 발산과 중복 계산 제거 | 설정 파일만 | [읽음] r_l 문서 |
| 2 | 라이다 스캔을 "수평으로 펴는" 노드: 빔마다 IMU 기울기로 3D 끝점을 구해 바닥 맞은 빔만 버리고, 회전 중 왜곡을 tf로 보정한 뒤 `base_footprint` 틀의 스캔으로 다시 냄 | "5° 넘으면 스캔 전체 버림"보다 버리는 양이 적고, 2–5° 기울기에서도 바닥 오검출을 막음 | 작은 노드 하나 (`laser_geometry` + `pointcloud_to_laserscan` 또는 직접 구현) | [읽음] laser_geometry 소스, slam_toolbox 소스 |
| 3 | 다리 기구학 주행 거리 `rsp_odom`: 디딤 다리 3개의 발끝 FK로 한 디딤 구간(약 0.4 s)의 몸 이동을 구함. 접촉은 걸음 위상 + 발 높이로 추정. 관절마다 읽은 시각으로 보간 | 명령 속도 × 배율이 놓치는 추종 오차(뒤 58 %, 옆 68 %)를 직접 잼 | 노드 하나 + `rsp_hw`가 관절별 읽은 시각을 내야 함 | [추론] + 문헌 [읽음/요약] |
| 4 | Isaac Lab에서 속도 추정 MLP를 따로 학습(정책은 고정, 같은 관측 이력 입력) → 실물에서 두 번째 주행 거리로 EKF에 넣음 | 미끄럼·서보 처짐까지 학습한 속도. ETH-PBL이 같은 구성을 실물 Go1에서 씀 | 학습 스크립트 하나, ONNX 하나 | [읽음] ETH-PBL 논문(요약 도구), Ji et al. 2022 [읽음] |
| 5 | 앞 높이 지도 노드 `rsp_heightmap`: 깊이 → 중력 정렬 점 → odom 틀의 작은 굴림 격자(기억 1–2 s) → 18 Hz마다 9 × 9 칸 표본 + "보임" 표시 | 카메라 지연·낮은 fps에도 몸 기준 지도가 끊기지 않음 | CPU numpy로 수 ms [추론] | Miki et al. 2022 [읽음], 기존 v3 코드 |
| 6 | 학습에 같은 오차를 넣음: 갱신 주기(5–15 fps), 지연(70–100 ms), 프레임 빠짐, 거리 제곱 비례 잡음, 칸별 나이에 따른 위치 어긋남, Miki식 3가지 지도 상태 | 실물 지도 품질 변화에 강해짐 | 학습 코드 수정 | Miki [읽음], Zhuang parkour 설정 [읽음] |
| 7 | (선택) 정책에 추정 속도를 관측으로 넣는 동시 학습(Ji et al.) | 논문에서 속도 추정이 추종 개선에 가장 큰 기여 | 관측 구조가 바뀌어 처음부터 학습 | [읽음] Ji et al. |

GPU가 필요한 `elevation_mapping_cupy`, 접촉 센서·관절 토크가 필요한 Pronto/Invariant EKF/MUSE/Cerberus, 3D 라이다용 Leg-KILO는 이 로봇에 그대로 쓰기 어렵습니다(2, 4절).

---

## 1. 권장 융합 구조

```text
[STM32 보드]──IMU raw(≈50 Hz?)──▶ imu_complementary_filter 또는 imu_filter_madgwick (use_mag false)
                                      │  /imu/data: 자세(roll, pitch 신뢰, yaw는 자이로 적분), 각속도
                                      ▼
[rsp_hw]──관절 위치 + 관절별 읽은 시각──▶ rsp_odom (새로)
[rsp_policy_runner]──걸음 위상, 관절 목표──┘   ├─ /leg_odom (nav_msgs/Odometry, twist vx vy + 공분산, vz 참고용)
                                              ├─ TF base_footprint → base_link (roll, pitch, 몸 높이)
                                              └─ /contact_prob (6개, 진단용)
(선택) 속도 추정 MLP(ONNX) ─────────────────▶ /learned_odom (twist)

robot_localization ekf_node (two_d_mode)
   odom0 = /leg_odom      : vx, vy
   odom1 = /learned_odom  : vx, vy        (선택, 처음엔 하나만)
   imu0  = /imu/data      : vyaw          (yaw 자세는 넣지 않음)
   → TF odom → base_footprint, /odometry/filtered

LD19 /scan ──▶ rsp_scan_level (새로): 시각 보정 → 빔별 3D 투영(tf 보간) → 바닥 빔 제거 → base_footprint 평면 스캔
              └─▶ /scan_level ──▶ slam_toolbox(지도) / AMCL(위치) / Nav2 costmap
              (선택) /scan_level ──▶ rf2o ──▶ odom2 : vx, vy, vyaw (공분산 크게)

깊이 카메라 /depth ──▶ rsp_heightmap (새로): tf(odom→camera, 팔 FK 포함) at 영상 시각
                      → 중력 정렬 굴림 격자 → 18 Hz 9 × 9 표본 + 보임 표시 ──▶ rsp_policy_runner
```

틀(frame) 약속 [추론]:

- `odom → base_footprint`: EKF가 냄. x, y, yaw만 있음 (`two_d_mode`).
- `base_footprint → base_link`: `rsp_odom`이 냄. IMU 필터의 roll, pitch와 디딤 발 FK로 구한 몸 높이. 이렇게 하면 `base_footprint`가 항상 중력 기준 수평 틀이 되어, 스캔 수평화와 높이 지도가 같은 틀을 씁니다.
- `base_link → 팔 → camera_optical`: `robot_state_publisher`가 `/joint_states`의 팔 관절로 냄.
- `base_link → lidar_frame`, `base_link → imu_link`: 정적.

### 1.1 패키지 상태 (Humble)

| 패키지 | 쓰임 | Humble 상태 | 라이선스 | 근거 |
| --- | --- | --- | --- | --- |
| `robot_localization` | EKF | rosdistro humble 릴리스 3.5.5-1, `humble-devel` 브랜치 마지막 커밋 2026-11-02 | BSD-3 계열(GitHub 표기 NOASSERTION) | [읽음] rosdistro `humble/distribution.yaml`, gh api |
| `imu_tools` (`imu_filter_madgwick`, `imu_complementary_filter`) | IMU 자세 | humble 릴리스 2.1.6-1, `humble` 브랜치 2026-09-17, status maintained | BSD/GPL 혼합 표기(NOASSERTION) [미확인: 패키지별 라이선스] | [읽음] rosdistro, gh api |
| `laser_geometry` | 스캔 → 점구름, 스캔 중 움직임 보정 | humble 릴리스 있음 | BSD-3 | [읽음] 소스 |
| `pointcloud_to_laserscan` | 점구름 → 수평 스캔 | humble 릴리스 2.0.1-3, `humble` 브랜치 마지막 커밋 2022-06 (기능 완성 상태) | BSD-3 | [읽음] README, rosdistro |
| `laser_filters` | 범위·각도 필터 | humble 릴리스 2.0.9-1 | BSD-3 | [읽음] rosdistro |
| `slam_toolbox` | 지도 | humble 릴리스 2.6.10-1, `humble` 브랜치 2026-10-05 | LGPL-2.1 | [읽음] |
| `grid_map` | (선택) 높이 지도 시각화 메시지 | humble 릴리스 2.0.1-1, status developed | BSD-3 | [읽음] rosdistro |
| `message_filters` | 시각 맞추기 | humble 릴리스 있음 | BSD-3 | [읽음] rosdistro |
| `rf2o_laser_odometry` | 라이다 주행 거리 | rosdistro에 없음. `ros2` 브랜치 마지막 커밋 2023-04-28, 소스 빌드 | GPL-3.0 | [읽음] gh api |
| `ros2_laser_scan_matcher` (AlexKaravaev) | 라이다 주행 거리 | 비공식 포트, 수정한 `csm` 필요, IMU/odom 입력은 "예정" | 라이선스 파일 없음 | [읽음] README |
| `kinematic-icp` (PRBonn) | 라이다 주행 거리 보정 | Humble 지원, `use_2d_lidar`, 그러나 기존 odom TF가 필요 | MIT | 이전 조사 [읽음] |
| `kiss-icp` | 3D ICP | rosdistro humble에 없음. 2D `LaserScan` 입력 확인 못 함 | MIT | [읽음] rosdistro, [미확인] 2D |

---

## 2. 접촉 센서 없는 다리 주행 거리 (A)

### 2.1 공개 구현 검토

| 이름 | 하는 일 | ROS / 활동 | 이 로봇에 쓸 수 있나 | 근거 |
| --- | --- | --- | --- | --- |
| **Pronto** (`ori-drs/pronto`) | EKF, IMU + 다리 기구학 + 라이다/카메라 | 기본 브랜치 `master`가 ROS 2 Humble(2025-11 포팅, README는 `main`이라 적었지만 실제 브랜치는 `master`와 `ros1`), 마지막 push 2026-06-20, LGPL-2.1, 의존성 Eigen/Boost/Pinocchio | **어려움.** `pronto_quadruped_commons`가 다리 4개(LF, RF, LH, RH)로 고정되어 있고, 접촉·하중 추정에 역동역학과 관절 토크를 씀(`feet_contact_forces.h`, `inverse_dynamics.h`). 여섯 다리와 토크 없음에 맞추려면 큰 수정 | [읽음] README, 소스 트리, `leg_vector_map.h` |
| **invariant-ekf** (Hartley) | 접촉 보조 Invariant EKF | 코어 C++/Eigen, ROS 래퍼 별도. 마지막 push 2019-08, BSD-3 | 필터 수식은 참고할 만함. 접촉 표시(0/1)를 입력으로 받으므로 접촉 추정은 따로 해야 함 | [읽음] gh api, README 요약 |
| **legged_state_estimator** (mayataka) | InEKF + 접촉 추정 | ROS 없음, Pinocchio, 마지막 push 2023-02, BSD-3 | 접촉은 "로봇 동역학과 로지스틱 회귀"(Camurri 방식) → 관절 토크가 필요할 가능성이 큼 [미확인] | [읽음] README 요약 |
| **MUSE** (iit-DLSLab) | IMU + 관절 상태 융합 | 기본 브랜치 `unitree_sdk`, ROS 2 Humble, 마지막 push 2026-10-15, BSD-3. GCC 14, Python 3.11, Pixi 환경, Unitree `LowState` 입력 | **어려움.** Docker 기준 환경(GCC 11)과 다르고 Unitree 메시지 전제. 접촉 추정 방식은 README에 없음 | [읽음] README 요약, gh api |
| **Cerberus** | 시각-관성-다리 주행 거리 | ROS 1(catkin), GPL-3.0, 마지막 push 2023-07. 500 Hz 관절, 발 접촉 센서 사용 | 아니오 | [읽음] README |
| **Leg-KILO** | 기구학-관성-라이다 | MIT, ROS 1/2, 마지막 push 2026-10. 3D 라이다(Velodyne, Livox 등) 전용 | 아니오 (2D 라이다) | [읽음] README |
| **STEP** (Kim et al., RA-L 2022) | 발끝 속도 사전적분, 접촉 검출 불필요 | 스테레오 카메라로 몸 속도를 관측해야 함. 코드 확인 못 함 | 아니오 (스테레오 필요) | [요약] arXiv 2202.05572 |
| **OpenSHC** (CSIRO Syropod) | 육족 보행 제어기 | ROS Melodic/Noetic, CSIRO 라이선스, 마지막 push 2021-06 | 주행 거리 추정 출력 없음. `body_velocity`는 "원하는 속도"(명령) | [요약] README |
| **Learning Contact Representation for Leg Odometry** (Girgin, Kilic; CoRL 2026, arXiv 2606.05501) | 관절 엔코더 + IMU만으로 자기지도 접촉 확률 → ESKF 영속도 공분산 조절 | 코드·데이터 공개라고 적혀 있으나 URL은 못 읽음 | 생각은 그대로 맞음(힘 센서·라벨 불필요). 로봇 이름은 확인 못 함 | [요약] arXiv 초록 |

육족 전용 문헌 [요약]:

- Lin, Komsuoglu, Koditschek(RHex, 2004–2006): 삼각보행에서 늘 세 발이 닿는다고 가정한 다리 주행 거리, 이후 저가 IMU와 EKF 융합. 저가 IMU는 표류와 포화가 심하다고 보고.
- Bloesch et al.(ETH): 걸음 방식과 접촉 발 수를 가정하지 않는 기구학 + IMU EKF. 기구 보정 오차가 잡음을 키운다고 지적.
- Camurri et al. 2017(RA-L, 확률적 접촉 추정): 발 센서 대신 관절 토크로 추정한 발 힘을 씀. **우리 서보는 토크를 못 읽으므로 그대로 못 씀.**
- CMU 다중 IMU 연구(Go1): 일반 고유감각 주행 거리의 평균 XY 표류 18.4 %, 발 IMU 추가 시 2.59 % (160 m). 검색 요약 수치이며 원문은 DNS 오류로 못 열었음.

저가 서보 실험 [읽음]: Możaryn, Klimaszewski, Wawrzyński, "Robust velocity estimation for legged robot using on-board sensors data fusion" — Robotis Bioloid(서보 18개, 2 kg 이족). IMU 10 ms 예측, 지지 다리 기구학 33 ms 보정, EKF. 결론: 기구학만의 속도는 "서보 엔코더 정확도 때문에 매우 시끄럽다", 자이로로 발 비틀림을 보정하면 차이가 크다, 필터 후 잡음이 크게 준다. 약 1 m 직진에서 평균 속도 3.28 vs 실제 3.57 cm/s(약 8 % 오차). 단, 이 로봇은 발 접촉 센서를 썼음.

### 2.2 이 로봇에서 현실적인 것 [추론]

계산으로 본 잡음 크기:

- 버스 서보 분해능을 0–1000 펄스 / 240°로 보면 1펄스 ≈ 0.24° ≈ 4.2 mrad [미확인: ROSpider 서보 실제 사양]. 다리 길이 0.1–0.15 m에서 관절 하나 1펄스 ≈ 0.5 mm 발끝 이동. 세 관절 합쳐 약 1 mm.
- 한 주기(1/18 s = 55 ms) 차분으로 속도를 구하면 발 하나당 잡음 ≈ √2 × 1 mm / 0.055 s ≈ 25 mm/s. 세 발 평균 ≈ 15 mm/s. 걷는 속도 0.10–0.22 m/s의 7–15 %.
- 한 디딤 구간(1 Hz 걸음, 삼각 하나가 약 0.5 s 디딤, 전환 앞뒤 10 %를 빼면 약 0.4 s) 전체의 변위로 구하면 발 하나당 ≈ √2 × 1 mm / 0.4 s ≈ 3.5 mm/s. **차분보다 7배 조용함.**
- 묵은 값이 더 큰 문제: 디딤 다리는 몸 속도(0.15 m/s)로 계속 움직이므로 3주기(165 ms) 묵은 관절 하나가 발끝을 최대 약 25 mm 틀리게 함. **관절마다 읽은 시각을 기록하고, 그 관절의 최근 두 값으로 공통 시각에 보간해야 합니다.** 디딤 중 관절 궤적은 매끈하므로 선형 보간 오차는 작음.
- 서보 백래시(대략 1° 안팎 [미확인])는 디딤 중 하중 방향이 일정하면 같은 쪽으로 쏠려 변위 차분에서는 대부분 상쇄될 것으로 봄.
- 되읽기는 실제 축 위치(포텐셔미터)이므로 하중 처짐이 반영됨. 명령 목표로 FK를 하면 처짐과 추종 지연을 놓침.

그래서 권장은 "주기별 속도"가 아니라 **"디딤 구간별 변위"** 입니다.

### 2.3 권장 수식 (구현용)

입력: 관절 위치 `q_j`와 읽은 시각 `t_j`(관절마다), 자이로 `ω`(IMU 틀), IMU 필터의 roll/pitch, 정책 러너의 걸음 위상 `φ`, 관절 목표 `q_cmd`.

1. **공통 시각으로 맞추기.** 정책 주기 `t_k`마다 `t* = t_k − τ`(τ = 한 바퀴 읽기 시간 정도, 보간이 되도록)를 정하고, 관절마다 자기 최근 두 표본으로 `q_j(t*)`를 선형 보간. 3주기보다 오래된 관절은 무효로 보고 그 다리는 이번 계산에서 뺌.
2. **발끝 위치.** FK로 `p_i^B(t*)` (몸 틀, i = 1..6). IMU roll/pitch 회전 `R_LB`로 수평 틀 `p_i^L = R_LB p_i^B`.
3. **접촉 확률** `c_i ∈ [0, 1]` = 위상 사전 × 높이 근거:
   - 위상 사전: 삼각 A는 `φ ∈ [0, π)`, B는 `[π, 2π)`에서 디딤(정책 사전 보행 정의에 맞출 것). 전환 앞뒤(예: 위상의 ±10 %)는 시그모이드로 낮춤.
   - 높이 근거: 수평 틀에서 발 높이 `z_i`와 "가장 낮은 세 발의 중앙값" `z_g`의 차. `exp(−(z_i − z_g)² / (2 σ_h²))`, `σ_h ≈ 8–10 mm`. 잔차 정책이 걸음을 바꿔도 실제로 낮은 발을 고름.
   - 계단에서는 디딤 발이 서로 다른 단 위에 있을 수 있으므로 높이 근거를 약하게(σ_h 크게) 함.
4. **디딤 구간 변위(주 출력).** 같은 삼각이 디딤인 구간 `[t_a, t_b]`의 시작과 끝에서 수평 틀 발끝 `p_i^a`, `p_i^b`. 세계에서 발이 움직이지 않으면 `p_i^a = R_ab p_i^b + t_ab`. `R_ab`는 자이로 적분 yaw 변화와 IMU roll/pitch로 알고 있으므로 평행이동만 가중 평균:
   `t_ab = Σ c_i (p_i^a − R_ab p_i^b) / Σ c_i`.
   발 3개면 yaw까지 Kabsch로 풀 수 있어서, 자이로 yaw와의 차이를 미끄럼 검사로 씀.
   출력 속도 `v = t_ab / (t_b − t_a)`, 스탬프는 구간 가운데 시각. `t_ab`의 z 성분은 몸 높이 변화(계단)로 따로 냄.
5. **주기별 속도(보조, 지연을 줄이고 싶을 때).** 몸 틀에서 디딤 발이 고정이면 `ṗ_i^B = −v^B − ω^B × p_i^B`. 발마다 `v_i = −ṗ_i^B − ω^B × p_i^B`(차분 간격 동안의 평균 자이로), 가중 평균. 창 길이 6–8주기(0.33–0.44 s)의 이동 회귀로 기울기를 구하면 차분보다 조용함.
6. **미끄럼·이상치 검사.** 발별 `v_i`의 퍼짐 `s² = Σ c_i ‖v_i − v̂‖² / Σ c_i`. 한 발이 3σ 넘게 벗어나면 빼고 다시 계산(발 셋 중 둘이 맞으면 사용).
7. **공분산 (robot_localization용).**
   `σ_v² = σ_floor² + s² / n_eff + k_tr (1 − c̄)`.
   `σ_floor`는 처음 0.02–0.03 m/s로 두고 기록으로 맞춤. `n_eff = (Σc)² / Σc²`. 확실한 디딤 발이 2개 미만이거나, 몸 기울기 변화율이 크거나, 전환 구간이면 10배 키우거나 내지 않음.
   `vyaw`는 다리에서 넣지 않음(자이로가 훨씬 좋음). twist 공분산의 x, y만 의미 있게 채우고 나머지 대각은 작은 값이 아닌 실제로 큰 값으로 두되, config에서 쓰지 않으면 무시됨.
8. **메시지.** `nav_msgs/Odometry`, `child_frame_id = base_footprint`(수평 틀 속도) 또는 `base_link`(그때는 r_l가 tf로 변환). pose는 비우고 twist만 씀.

명령 속도 × 배율은 버리지 말고 처음 단계(기구학이 준비되기 전) 대체값으로 둡니다. 다만 고정 배율 하나가 아니라 시뮬에서 잰 축별 비율(앞 0.97, 옆 0.68, 뒤 0.58, 회전 0.94 — `final-plan.md` 6.3절 1단계 결과)을 쓰고 공분산을 크게 둡니다. `robot_localization`에는 측정 대신 제어 입력으로 넣는 길도 있음: `use_control`, `control_config`, `acceleration_limits` 파라미터가 humble 소스에 선언되어 있음 [읽음: `ros_filter.cpp`의 declare_parameter 목록]. 다만 추종 오차가 있는 명령을 예측에 넣으면 그만큼 치우치므로, 측정이 있을 때는 끄는 편이 낫다고 봄 [추론].

### 2.4 확인 방법 (로봇을 움직이지 않는 범위)

- 시뮬(Isaac Lab, Gazebo)에서 같은 노드에 시뮬 관절 값을 18 Hz·묵은 값 조건으로 넣고 실제 몸 속도와 비교. 지금 정책의 뒤·옆 추종 오차를 실제로 잡아내는지 봄.
- 실물은 승인 후. 라이다 SLAM 궤적과 비교하면 별도 장비 없이 배율과 `σ_floor`를 맞출 수 있음.

---

## 3. robot_localization과 IMU 필터 설정 (B)

### 3.1 문서에서 읽은 규칙 [읽음: `humble-devel/doc/preparing_sensor_data.rst`, `configuring_robot_localization.rst`]

- 상태의 속도는 `base_link_frame` 기준. twist는 메시지의 `child_frame_id`에서 `base_link_frame`으로 변환됨. tf가 있어야 함.
- 위치와 속도를 다 주는 주행 거리는 **속도만** 넣는 것이 원칙.
- 방향(자세) 출처가 둘이면 하나만 절대값으로, 나머지는 각속도 또는 `_differential`. 방향 출처가 하나뿐이면 `_differential`을 켜지 말 것(yaw 오차가 무한히 커짐).
- 무시하고 싶은 변수는 공분산을 크게 하지 말고 config에서 false. 융합하는 변수의 분산이 0이면 1e-6을 더함 → 제대로 채울 것.
- IMU는 ENU 가정. 가속도 부호 약속(평평할 때 z +9.81)이 있음.
- `two_d_mode: true`면 z, roll, pitch와 그 속도를 0으로 둠.
- humble 소스에 있는 관련 파라미터 [읽음: `ros_filter.cpp`]: `sensor_timeout`, `two_d_mode`, `history_length`, `smooth_lagged_data`, `predict_to_current_time`, `permit_corrected_publication`, `transform_timeout`, `transform_time_offset`, `use_control`, `reset_on_time_jump`, 센서별 `*_rejection_threshold`, `*_queue_size`, `*_nodelay`, `*_relative`, `*_differential`, `imu0_remove_gravitational_acceleration`.

### 3.2 권장 설정 (값은 제안, 시뮬에서 먼저 확인)

```yaml
ekf_filter_node:
  ros__parameters:
    frequency: 30.0
    two_d_mode: true
    publish_tf: true
    odom_frame: odom
    base_link_frame: base_footprint
    world_frame: odom
    smooth_lagged_data: true     # 디딤 구간 변위는 0.2-0.3 s 지난 시각으로 들어옴
    history_length: 1.0
    odom0: /leg_odom
    #              x     y     z     r     p     yaw   vx    vy    vz    vr    vp    vyaw  ax    ay    az
    odom0_config: [false,false,false,false,false,false,true, true, false,false,false,false,false,false,false]
    odom0_queue_size: 10
    odom0_twist_rejection_threshold: 5.0   # 마할라노비스, 미끄럼 튀는 값 거르기
    imu0: /imu/data
    imu0_config:  [false,false,false,false,false,false,false,false,false,false,false,true, false,false,false]
    imu0_queue_size: 20
    imu0_remove_gravitational_acceleration: true   # 가속도는 쓰지 않지만 기본값 명시
```

- **판매사 설정과 다른 점** (판매사: rf2o `vx`, `vyaw` + IMU yaw와 `vyaw`, `imu0_relative: true`): 자기계 없이 Madgwick yaw는 자이로 적분이라 yaw와 vyaw를 함께 넣으면 같은 자이로를 두 번 넣는 셈 [추론]. vyaw만 넣음. 다리에서 vyaw를 넣지 않음.
- **가속도는 넣지 않음.** 걷는 몸의 IMU 가속도에는 걸음마다 큰 충격이 섞임 [추론].
- `smooth_lagged_data`와 `history_length`는 지난 시각 측정을 받기 위함. 정확한 동작(지난 측정이 오면 그 시각부터 다시 계산)은 소스 이름에서 추정한 것이고 줄 단위로 확인하지 않음 [미확인].
- 다리 주행 거리 둘(기구학, 학습 MLP)을 처음부터 같이 넣지 말고 하나씩 넣어 비교. 둘 다 같은 관절 값에서 나오므로 오차가 상관되어 있어 공분산이 과소 평가될 수 있음 [추론].
- rf2o를 세 번째로 넣는다면 수평화한 스캔에 대해 돌리고 공분산을 크게(예전 시뮬에서 실제의 65 %만 쟀음). 이것이 수평화로 나아지는지는 [미확인].

### 3.3 IMU 자세 필터

- 판매사는 `imu_calib` → `imu_filter_madgwick`(`use_mag: false`, `world_frame: enu`, `orientation_stddev: 0.05`, `publish_tf: false`) [읽음: 판매사 `imu_filter.launch.py`]. IMU 원시값은 STM32 보드 노드가 `time.sleep(0.02)` 고리로 읽음 → 약 50 Hz 이하로 보임 [읽음: `ros_robot_controller_node.py`, 실제 주기 미측정].
- `imu_complementary_filter`(humble) 파라미터: `use_mag`(기본 false), `gain_acc` 0.01, `do_bias_estimation` 기본 true, `bias_alpha` 0.01, `do_adaptive_gain` 기본 true, `orientation_stddev`, `publish_tf`, `fixed_frame` [읽음: `complementary_filter_ros.cpp`]. 정지 중 자이로 편향 추정과, 가속도 크기가 1 g에서 벗어나면 이득을 낮추는 기능이 걷는 몸에 맞음 [추론]. 둘 다 humble 릴리스에 있으므로 시뮬 기록으로 비교해서 고름.
- 정책 관측의 중력 벡터는 이 필터 자세에서 `R^T [0, 0, −1]`로 구함. 필터 지연(가속도 이득이 작으면 느리게 따라감)을 학습 잡음에 포함할 것(5절).

---

## 4. 정책 안의 학습 추정 (C)

### 4.1 문헌과 코드

| 연구 | 추정하는 것 | 입력 이력 | 주기 | 코드 | 근거 |
| --- | --- | --- | --- | --- | --- |
| **Ji et al. 2022, Concurrent Training** (RA-L, arXiv 2202.05481) | 몸 선속도, 발 높이, 접촉 확률 | 관절 상태 이력 t−0.02, −0.04, −0.06 s, 자세, 각속도, 관절 위치·속도, 이전 목표 2개, 발 위치, 명령 | 정책·추정기 동기 100 Hz | 학습 코드 없음. 실물 배포는 `github.com/karlji1021/Cheetah-Software`(논문 각주) | [읽음] 논문 본문 |
| **DreamWaQ** (ICRA 2023, arXiv 2301.10602) | CENet: 몸 속도 + 잠재 지형 문맥(β-VAE, 다음 관측 복원) | H = 5 | 정책·CENet 50 Hz, PD 200 Hz | 공식 코드 확인 못 함. legged_gym 확장 문서에 `ActorCriticDreamWaQ` 등 구현 설명이 있음 | [읽음] 논문 본문, [요약] 구현 문서 |
| **HIMLoco** (Hybrid Internal Model) | 속도 명시 + 나머지 암묵(대조 학습) — 논문 내용, README에서는 확인 못 함 | [미확인] | [미확인] | `InternRobotics/HIMLoco`, Isaac Gym/legged_gym 기반, 배포 코드 미공개(TODO), **CC BY-NC-SA 4.0(비상업)**, 마지막 push 2024-05 | [요약] README |
| **RMA** | 환경 잠재 적응 | — | — | 공식 학습 코드 확인 안 함 | [미확인] |
| **ETH-PBL, Plozza et al. ICRA 2025** (arXiv 2505.12537) | MLP [256 × 128]: 선속도 + 마찰 + 발 접촉 | 관측 이력 10스텝(200 ms) | 정책·추정기 50 Hz | `ETH-PBL/elmap-rl-controller`, MIT, legged_gym/Isaac Gym(walk-these-ways 기반), 마지막 push 2025-10 | [요약] 논문 HTML(가져오기 도구), [읽음] README |

**추정 속도를 주행 거리로 쓴 사례.** ETH-PBL 논문이 가장 직접적입니다 [요약]:

- 개조한 Unitree Go1. NUC(i7)에서 정책 + 추정기 + EKF, Jetson Orin Nano에서 VIO와 GPU 높이 지도(30 Hz, 2.5 cm 격자).
- 학습 추정기의 선속도 + IMU 자세를 EKF로 합치고 VIO를 선택으로 더함. 높이 지도의 주행 거리로 사용.
- 1 m 구간 평균 상대 이동 오차: EKF(VIO 포함) 0.0529 m, **EKF(VIO 없이, 즉 학습 속도 + IMU) 0.0757 m**, VIO만 0.0480 m.
- EKF 패키지 이름과 공분산 값은 논문에 없음.
- 높이 표본 잡음: 표본마다 가우시안 + 7 s마다 바뀌는 x, y, z 상수 편향(Miki et al. 방식). 지연·누락 모델은 언급 없음.

그 밖에 [요약]: 다중 기술 전환 논문(arXiv 2502.06676)은 Ji 방식의 별도 속도 추정기(256 × 2, MSE)를 씀. RENet(arXiv 2509.09283)은 Isaac Lab에서 ONNX 3개로 배포.

### 4.2 18 Hz에서 할 수 있나 [추론]

- 계산은 문제없음. Ji et al.은 Ryzen 단일 코어에서 MLP 추정기 7 µs [읽음]. 젯슨 CPU에서도 1 ms 미만 예상.
- 문제는 시간 범위. 다른 연구는 50–100 Hz에서 이력 0.06–0.2 s를 씀. 우리는 18 Hz이고 걸음이 1 Hz라서 한 걸음 = 18주기. 걸음 주기마다 흔들리는 속도를 평균하려면 이력을 **반 걸음(9주기)에서 한 걸음(18주기)** 으로 잡는 것이 맞아 보임. 입력 크기는 (각속도 3 + 중력 3 + 관절 18 + 이전 행동 18 + 위상 2) × 18 ≈ 800으로 작음.
- 관절 속도는 실물에서 묵은 위치의 차분이므로 학습에서도 같은 방식(묵은 값, 18 Hz 차분)으로 만들어 넣어야 함.
- **두 가지 쓰는 법:**
  1. *주행 거리 전용, 정책은 그대로.* 지금 정책을 고정하고 그 정책으로 시뮬을 굴려 (관측 이력 → 실제 몸 속도) 데이터를 모아 지도 학습. 정책을 다시 학습하지 않으므로 위험이 적음. 출력은 EKF의 두 번째 twist. 가장 먼저 해볼 것.
  2. *동시 학습(Ji et al.).* 추정 속도를 정책 관측에 넣음. 논문에서 선속도 추정을 빼면 보상과 추종이 가장 크게 나빠짐 [읽음]. 우리의 뒤·옆 추종 미달을 줄일 수 있는 후보. 관측 구조가 바뀌므로 v4 이어 학습 불가, 새로 학습.
- 시뮬-실물 차이: 학습 추정기는 시뮬에서 본 미끄럼·서보 모델만 압니다. 실물 서보 모델 맞추기(`final-plan.md` 6.5) 전에는 배율 오차가 클 수 있으므로, 실물 기록에서 라이다 SLAM 궤적 대비 배율을 한 번 맞춰 씀.
- 기구학 주행 거리(2절)와 학습 추정기는 서로 검산용으로도 씀. 둘이 크게 다르면 미끄럼이나 서보 이상.

### 4.3 정책이 관측할 것

- 지금 행위자 관측: 각속도, 중력, 명령, 관절 위치·속도, 이전 행동, 위상, 5스텝 이력, 앞 높이 지도 [읽음: `stairs_v1.py`, `walk_v3.py` 주석]. 비평가에는 몸 선속도가 있음.
- EKF 출력 속도를 정책에 넣는 것은 권하지 않음. EKF는 라이다·AMCL 보정이 섞여 지연과 튀는 값이 있고, 학습에서 그 오차를 흉내 내기 어려움 [추론]. 속도를 넣으려면 정책 안의 추정기(동시 학습)로.
- 중력 벡터: 실물은 IMU 필터 자세에서 구함. 학습 잡음(지금 ±0.05 균등)에 더해 0–1주기 지연을 넣는 것을 권함 [추론].

---

## 5. 깊이 → 앞 높이 지도 (D)

### 5.1 기존 높이 지도 패키지

| 패키지 | CPU/GPU | Humble 상태 | 판단 | 근거 |
| --- | --- | --- | --- | --- |
| `elevation_mapping_cupy` | **GPU 필수**(CuPy, CUDA 12) | 활성 브랜치 `ros2`는 **Jazzy**(Ubuntu 24.04) 대상, 마지막 커밋 2026-10-03, MIT. `main`은 ROS 1 레거시. Humble은 개발 브랜치 `dev/jj/g1/ros2_humble`(2026-02-12 "update to ros2; fixed several small bugs")뿐 | CPU 전용 계획, 메모리 부족, Humble 미지원 → 쓰지 않음 | [읽음] `ros2` README, 브랜치 목록 |
| ANYbotics `elevation_mapping` (로봇 중심 높이 지도, Fankhauser) | CPU | `ros2` 브랜치 마지막 커밋 2022-02-05. 사실상 멈춤 | Humble 빌드 여부 [미확인]. PCL, kindr 등 의존성이 무거움. 쓰지 않음 | [읽음] gh api, README |
| `grid_map` | CPU | humble 릴리스 2.0.1-1, status developed | 지도 자체 계산에는 과함. RViz에서 보려면 `grid_map_msgs`로 내보내는 정도 | [읽음] rosdistro |

결론: 9 × 9 칸(0.4 × 0.4 m)이라는 아주 작은 지도에는 직접 만드는 노드가 맞습니다. Miki et al. 2022도 높이 지도에서 표본만 뽑아 정책에 넣고, 지도가 없는 곳은 무작위 값으로 채웠음 [읽음].

### 5.2 맞춰야 할 학습 쪽 정의 [읽음: `walk_v3.py`]

- `FRONT_SCAN`: 중심 x 0.30 m 앞(`RSP_SCAN_X0`), 크기 0.40 × 0.40 m, 해상도 0.05 m → 9 × 9.
- `RayCasterCfg(..., ray_alignment="yaw")`: 격자는 몸의 yaw만 따라 돌고 roll/pitch는 무시(중력 정렬).
- 값: `h = 센서 z − 지형 z − 0.077`, `[-0.3, 0.3]` 자르기, 맵 전체 상수 편향 ±0.01 m, 균등 잡음 ±0.01 m, `RSP_SCAN_CAM`이면 카메라 시야·거리 밖 칸은 0, `RSP_SCAN_DROP` 확률로 칸 0, 일부 에피소드 전체 0.
- 기존 시야 계산(11/10, `docs/design/deployment.md`): 걷기 팔 자세에서는 격자를 한 칸도 못 봄, 47° 아래 자세에서 72–86 %, 격자를 앞으로 옮기면 94–100 %. x 0.10 m 칸은 몸통 앞끝 밑이라 어떤 자세로도 안 보임.

### 5.3 권장 파이프라인 `rsp_heightmap` [추론, 수치는 제안]

1. **입력.** 깊이 영상(16UC1 mm 가정), `camera_info`는 한 번만 읽어 둠, tf.
2. **영상 시각의 카메라 자세.** `odom → camera_optical`을 영상 스탬프로 조회(tf2 메시지 필터나 시간 제한 있는 `can_transform`, 최대 50 ms 대기). 이 사슬에 EKF의 x, y, yaw, `rsp_odom`의 roll/pitch/몸 높이, 팔 FK가 모두 들어 있음.
3. **점 줄이기.** 미리 계산한 "관심 영역에 떨어지는 화소" 마스크(팔 자세마다)와 4–8 화소 간격 표본. 수천–1만 점.
4. **역투영과 변환.** 화소 → 카메라 3D → odom 틀(중력 정렬). 깊이 잡음 모델: 0.5 m에서 3 mm이고 거리 제곱에 비례한다고 보면 `σ_z(r) ≈ 0.012 r²` m (r = 1 m에서 12 mm, 2 m에서 48 mm). 2 m 넘는 점은 버리거나 가중을 낮춤.
5. **굴림 격자.** odom 틀, 셀 0.025 m, 크기 약 1.2 × 1.2 m, 로봇을 따라 옮김. 셀마다 높이(칼만식 분산 가중 평균, 또는 최근 프레임의 상위 분위수), 분산, 마지막 관측 시각.
   - 높이 기준: odom z는 EKF가 2D라 0입니다. 그래서 z는 `rsp_odom`이 디딤 구간 변위의 z로 적분한 "몸 높이"를 씀. 몇 초 안의 표류는 작음. 평지에서 디딤 발 높이가 다 같으면 기준을 다시 맞춤.
6. **18 Hz 표본.** 정책 러너가 매 주기 요청(또는 노드가 18 Hz로 냄). 최신 `odom → base_footprint`에서 81개 표본점(yaw 정렬, x 0.10–0.50, y ±0.20)을 구해 격자에서 읽음. `h = z_base − z_cell − 0.077`. **보임 표시** = 최근 `T_max`(예: 1.0–1.5 s) 안에 관측됐고 분산이 기준 이하. 안 보이면 0 + 표시 0.
7. **계산량.** 1만 점 × (회전·이동 + 칸 넣기)는 numpy로 수 ms 수준 [추론, 젯슨 실측 필요].
8. **지연 예산.** 노출 → 드라이버 스탬프 → 처리(수 ms) → 정책이 다음 주기에 읽음(최대 55 ms). 계획의 70–100 ms가 맞으려면 카메라 자체 지연이 20–40 ms여야 함 [미확인: Aurora930 지연과 스탬프 방식].

**기억 시간.** 47° 아래 자세에서는 짧은 기억(1–1.5 s)이면 충분. 걷기 자세(카메라 높이 0.35 m, 4° 위, 세로 시야 48°)에서는 아래 끝이 약 −20°라 바닥을 약 0.96 m 앞부터 봄 [추론: 0.35 / tan 20°]. 그 칸이 격자 앞끝(0.50 m)에 오려면 0.46 m, 뒤끝(0.10 m)까지는 0.86 m를 걸어야 함 → 0.15 m/s에서 3–6 s 기억과 그만큼의 주행 거리 정확도가 필요. 주행 거리 오차 3–8 %면 2–7 cm 어긋남으로 셀(5 cm)과 비슷함. 걷기 자세로 계단을 오르는 것은 이 방식으로도 무리이고, 내려다보는 자세를 유지하는 것이 맞음.

### 5.4 학습에 같은 오차 넣기

근거가 된 설정:

- **Miki et al. 2022** [읽음: 논문 본문]: 높이 표본 잡음은 (1) 표본 위치를 옆으로 밀기, (2) 높이 값 흔들기, 두 종류. 범위는 점마다, 발(영역)마다, 에피소드마다 세 가지. 점·발 잡음은 매 스텝 다시 뽑고 에피소드 잡음은 고정. 세 지도 상태를 에피소드 시작에 60 / 30 / 10 % 비율로 고름: 정상 잡음, 큰 오프셋(자세 표류·무른 지형), 큰 잡음(가림·지도 실패). 지형을 셀로 나눠 셀마다 추가 오프셋. 잡음 크기는 학습 진행에 따라 선형으로 키움(학생 학습 20 에포크 뒤부터 100 에포크까지). 실물: 지도 20 Hz, 정책 50 Hz, 지도가 없는 곳은 무작위 값.
- **Zhuang et al. Robot Parkour Learning** (`ZiwenZhuang/parkour`, MIT, 마지막 push 2025-10) [읽음: `go2_distill_config.py`]: 깊이 48 × 64, `latency_range = [0.08, 0.142]` s, `latency_resampling_time = 5.0` s, `refresh_duration = 1/10` s, 카메라 위치 평균 ± 표준편차와 회전 범위 무작위, 시야 86–90°. 스테레오 잡음: 먼 거리(> 1.2 m) σ 0.08, 가까운 거리 σ 0.02, 블록 가림 확률 0.008, 반블록 튐 0.02, 천장 인공물 등.
- **Cheng et al. Extreme Parkour** (`chengxuxin/extreme-parkour`, 라이선스 표기 없음, 마지막 push 2023-11) [읽음: `legged_robot_config.py`]: 깊이 106 × 60 → 87 × 58로 줄임, `update_interval = 5`(정책 5스텝마다 갱신, 주석 "5 works without retraining, 8 worse"), `buffer_len = 2`, `far_clip = 2` m, `dis_noise = 0.0`. 잡음은 거의 넣지 않음.
- **ETH-PBL**: Miki식 점 잡음 + 7 s마다 바뀌는 xyz 편향 [요약].
- Isaac Lab v2.3.1에 쓸 도구가 있음 [읽음: 소스 트리]: `isaaclab.utils.noise`(`GaussianNoiseCfg`, `UniformNoiseCfg`, `NoiseModelWithAdditiveBiasCfg`), `isaaclab.utils.buffers.DelayBuffer`, `RayCasterCamera`, `TiledCamera`, 관측 항의 `noise`, `modifiers`, `clip`.

ROSpider용 권장 오차 모델 (지금 `front_height_scan`에 더할 것) [추론]:

| 항목 | 모델 | 값(제안) |
| --- | --- | --- |
| 갱신 주기 | 에피소드마다 n ∈ {1, 2, 3, 4}주기에 한 번 갱신(18 Hz 기준 18–4.5 fps), 그 사이 값 유지 | 5–15 fps를 덮음 |
| 지연 | `DelayBuffer`로 1–2주기(55–110 ms), 5 s마다 다시 뽑음 | 70–100 ms 포함 |
| 유지 중 움직임 | 유지하는 동안 표본점은 현재 몸 기준인데 값은 옛 프레임 → 실물 굴림 격자와 같게 하려면, 옛 프레임에서 본 세계 셀을 현재 몸 위치에서 다시 읽고 나이에 비례한 위치 오차 `δxy ~ N(0, (0.05 × 이동거리)²)`, 높이 오차 `δz ~ N(0, (0.01 × 나이[s])²)` 추가 | 주행 거리 3–8 % 가정 |
| 거리 잡음 | 칸마다 `N(0, (0.012 r²)²)`, r = 카메라–칸 거리 | 3 mm @ 0.5 m |
| 점 이상치 | 1–2 % 칸을 ±0.1 m 무작위 값으로 | 스테레오/ToF 튐 |
| 가림 | 카메라에서 칸까지 높이 격자를 따라 광선 진행, 앞 칸이 더 높으면 안 보임(지금은 "지형 가림 모델 안 함") | 계단 모서리 뒤 |
| 지도 상태 | 에피소드마다 정상 60 %, 큰 오프셋(z ±3 cm, xy ±3 cm) 25 %, 큰 잡음 10 %, 전체 가림은 지금처럼 20–30 % 따로 | Miki 비율을 변형 |
| 프레임 빠짐 | 프레임마다 10 % 건너뜀, 가끔 0.5–1 s 끊김 | 깊이 드라이버 끊김 |
| 보임 표시 | 위 마스크를 관측에 같이 넣음 | 관측 구조 바뀜(6.2절 계획대로) |

### 5.5 명시적 격자 vs 깊이 영상을 바로 넣는 학생 정책

| | 9 × 9 격자 (지금 구조) | 깊이 영상 + 학생 증류 (Extreme Parkour, Robot Parkour Learning, Agarwal et al.) |
| --- | --- | --- |
| 실물 필요한 것 | 주행 거리, tf, 작은 노드 | 깊이 영상만. 주행 거리 불필요 |
| 기억 | 굴림 격자 + 주행 거리로 명시적 | GRU가 암묵적으로 기억 |
| 학습 비용 | 레이캐스터 81개, 지금과 같음 | 수천 환경에서 깊이 렌더링(속도 크게 떨어짐), 교사 → 학생 DAgger 단계 추가 |
| 젯슨 추론 | 정책 MLP만 | 작은 CNN + GRU. 87 × 58 입력이면 CPU로도 가능해 보이나 [미확인] |
| 팔 자세 두 가지 | 격자 정의는 그대로, 마스크만 다름 | 자세마다 영상 분포가 달라 둘 다 학습해야 함 |
| 디버그 | 격자와 마스크를 직접 볼 수 있음 | 어려움 |
| 걷기 자세(바닥을 0.96 m부터 봄) | 3–6 s 기억 필요, 주행 거리 의존 | GRU 기억으로 이론상 가능, 검증은 어려움 |

판단: 지금은 격자를 유지합니다. 관측 구조(730차원)를 지키고, 실물 지연·프레임률을 흉내 내기 쉽고, 오프라인 bag으로 시험할 수 있습니다. 깊이 학생은 "걷기 자세로 계단"이 꼭 필요해질 때의 대안.

---

## 6. 흔들리는 몸의 2D 라이다 (E)

### 6.1 확인한 사실

- **slam_toolbox는 라이다 자세를 처음 한 번만 읽음.** `getLaser()`가 `lasers_[frame]`이 없을 때만 `toLaserMetadata`로 만들고 그다음부터 같은 값을 씀 [읽음: `humble/src/slam_toolbox_common.cpp` 383–400행]. 즉 몸이 기울어 `base → lidar`가 바뀌어도 반영하지 않음. 기울기 보정은 slam_toolbox 앞에서 해야 함.
- slam_toolbox는 `odom_frame`으로의 tf가 생길 때까지 메시지 필터로 기다림(`transform_timeout` 기본 0.2 s, 예제 설정), `minimum_time_interval` 0.5 s, `minimum_travel_distance` 0.5 m, `minimum_travel_heading` 0.5 rad, `distance_variance_penalty` 0.5, `angle_variance_penalty` 1.0, `correlation_search_space_dimension` 0.5 m, `ceres_loss_function` 예제는 None [읽음: `config/mapper_params_online_async.yaml`]. 판매사는 `minimum_travel_distance 0.03`, `HuberLoss` 사용(이전 조사).
- **`laser_geometry::transformLaserScanToPointCloud`(humble)는 스캔 중 움직임을 보정함.** 스캔 스탬프에서 시작 tf, `stamp + (n−1) × time_increment`에서 끝 tf를 조회해 빔마다 회전은 slerp, 위치는 선형 보간 [읽음: `laser_geometry.cpp` 332–440행]. 대상 틀은 고정 틀(odom)이어야 의미가 있음.
- **LD19 드라이버 스탬프 문제.** `ldlidar_stl_ros2`(MIT, 마지막 push 2024-02)는 한 바퀴가 끝나 메시지를 낼 때 `node->now()`를 `header.stamp`로 쓰고, `time_increment = scan_time / (beam_size − 1)`로 채움 [읽음: `master/src/demo.cpp` 150–185행]. ROS 약속은 스탬프 = 첫 빔 시각이므로, 이대로 보정하면 끝 tf를 미래에서 찾게 됨. **스탬프를 `scan_time`만큼 앞으로 당겨야 함.** 판매사도 이 드라이버를 씀(`ld19.launch.py`: `ldlidar_stl_ros2_node`, `angle_crop_min 120`, `angle_crop_max 240`) [읽음]. 판매사 이미지에 든 드라이버 버전이 같은지는 [미확인].
- `pointcloud_to_laserscan`(humble): `target_frame`을 주면 그 틀로 바꾼 뒤 `min_height`/`max_height` 띠의 점만 모아 스캔을 만듦, `transform_tolerance` 기본 0.01 s [읽음: README].
- ROS 답변·논문 [요약]: IMU roll/pitch로 점을 중력 기준으로 돌린 뒤 높이로 거르는 것이 일반적인 방법. 사족 로봇 연구 하나(arXiv 2505.02272)는 IMU 각도로 깊이 영상에서 수평선을 골라 2D 스캔을 만듦.
- 작은 사족 로봇의 slam_toolbox 사례(Mini Pupper 2, Go2 SDK)는 이전 조사에 있음. 육족에서 slam_toolbox를 정량 평가한 공개 자료는 이번에도 못 찾음.

### 6.2 크기 계산 [추론]

- 회전 왜곡: wz 0.6 rad/s, 스캔 0.1 s(10 Hz 가정) → 한 바퀴 동안 0.06 rad(3.4°) 돌아 3 m 거리에서 약 18 cm 번짐. 0.15 m/s 직진은 1.5 cm. **왜곡 보정은 제자리 회전에서 중요.**
- 기울기와 바닥: 라이다 높이 0.17 m 가정. 1.2° → 8 m, 2° → 4.9 m, 5° → 1.9 m에서 바닥을 맞음. "5° 넘으면 스캔 전체 버림"은 2–5°의 바닥 오검출(2–5 m)을 그대로 통과시킴.
- 평면 투영 거리 오차: 5°에서 cos 오차 0.4 %로 무시 가능.

### 6.3 권장: `rsp_scan_level` 노드

1. 스탬프 보정: `stamp −= scan_time`(드라이버 확인 후).
2. `transformLaserScanToPointCloud("odom", scan, cloud, tf)`로 빔별 움직임 보정(EKF tf 30 Hz + IMU roll/pitch tf가 필요).
3. 각 점을 스캔 시작 시각의 `base_footprint`(수평 틀)로 옮김.
4. 빔 끝점 높이로 거름: 바닥 근처(예: z < 0.04 m) 버림, 라이다 높이 ± 띠(예: ±0.08 m) 밖 버림. 띠 밖이 너무 많으면(예: 30 % 이상) 그 스캔 전체를 버림 — 계단·큰 기울기.
5. 남은 점을 `base_footprint` 원점 기준 각도·거리로 다시 `LaserScan`을 만들어 `/scan_level`(frame_id `base_footprint`)로 냄. 그러면 slam_toolbox와 AMCL이 라이다 자세를 한 번만 읽어도 문제 없음.

`laser_geometry` + `pointcloud_to_laserscan`(target_frame `base_footprint`, min/max_height) 두 노드로도 만들 수 있으나, 스탬프 보정과 "많이 버리면 전체 버림"이 필요해서 C++ 노드 하나가 간단함 [추론]. 계산량은 빔 수백 개라 무시 가능.

slam_toolbox 조정 후보 (값은 시뮬에서 정할 것) [추론]:

- 주행 거리가 나쁘면 `correlation_search_space_dimension`을 키우고, `distance_variance_penalty`/`angle_variance_penalty`를 낮춰 스캔 맞춤을 더 믿게 함.
- 느린 로봇이므로 `minimum_travel_distance` 0.1–0.2 m, `minimum_travel_heading` 0.1–0.2 rad.
- `ceres_loss_function: HuberLoss`(README가 미끄럼에 권함, 이전 조사).
- `transform_timeout`은 EKF 지연 + 수평화 노드 지연보다 크게.

---

## 7. 시각 맞추기 (F)

[추론, 표시한 것 외에는 ROS 2 일반 지식]

- **서보 되읽기 스탬프.** `sensor_msgs/JointState`는 스탬프가 하나뿐이라 관절별 나이를 담지 못함. `rsp_hw`가 두 가지를 내는 것을 권함:
  1. 정책용 `/joint_states`: 최신 값, 스탬프 = 정책 주기 시각(지금처럼).
  2. 주행 거리용 사용자 메시지(예: `rsp_msgs/JointReadings`: `name[]`, `position[]`, `stamp[]`): 관절마다 응답을 받은 단조 시각을 ROS 시간으로 바꿔 넣음. 직렬 왕복 시간의 절반을 빼면 더 정확.
- **IMU.** STM32에서 읽은 시각으로 스탬프. 주기와 지연을 실물에서 잼(읽기만).
- **깊이 카메라.** 드라이버가 노출 시각을 쓰는지 발행 시각을 쓰는지 확인. 카메라–IMU 시간 차는 몸을 기울였을 때 영상 속 바닥 기울기와 IMU 자세의 상관으로 잴 수 있으나, 로봇을 손으로라도 움직이는 일이므로 승인 후.
- **tf 보간.** tf2는 두 스탬프 사이를 선형(회전은 slerp) 보간하고, 마지막 tf보다 뒤 시각은 실패. 깊이 영상과 스캔은 tf가 따라올 때까지 기다리는 메시지 필터(C++ `tf2_ros::MessageFilter`, Python은 `can_transform` + 시간 제한)로 처리.
- **팔 카메라 외부 파라미터.** 걷는 동안 팔은 고정 자세. 팔 관절 되읽기 잡음이 그대로 카메라 자세 떨림이 되므로, 팔이 명령을 받지 않는 동안에는 명령 자세(+ 영점 보정값)를 `/joint_states`로 내고 되읽기는 진단용으로만 씀. `robot_state_publisher`가 팔 FK를 tf로 냄. 팔–카메라 장착 오차는 학습의 "맵 전체 상수 편향"(지금 ±0.01 m)으로 흡수.
- `message_filters`(humble 릴리스)의 `ApproximateTime`은 깊이 + `camera_info` 짝 맞추기에 쓰되, `camera_info`가 변하지 않으면 한 번만 읽는 것이 간단.
- 모든 노드가 한 젯슨, 한 시계를 쓰므로 시계 동기화 문제는 없음. 남는 것은 드라이버 스탬프의 의미.

---

## 8. 확인 못 한 것

- ROSpider 서보의 실제 분해능, 백래시, 되읽기 지연과 주기(2절 잡음 계산의 전제).
- IMU 실제 주기, 자이로 잡음과 편향.
- Aurora930 깊이 해상도, 지연, 스탬프 방식, 실제 잡음(3 mm @ 0.5 m는 과제 설명의 값).
- 판매사 이미지 안 LD19 드라이버가 공개 `ldlidar_stl_ros2` `master`와 같은 스탬프 방식인지, LD19 실제 스캔 주기.
- `robot_localization`의 `smooth_lagged_data` 동작을 소스 줄 단위로 보지 않음.
- `imu_tools` 패키지별 라이선스.
- AMCL(Nav2)도 라이다 자세를 처음 한 번만 읽는지(slam_toolbox는 확인함).
- HIMLoco가 속도를 명시적으로 추정하는지, 관측 이력 길이. RMA 공식 학습 코드 유무. DreamWaQ 비공식 구현 저장소 주소.
- "Learning Contact Representation for Leg Odometry"(arXiv 2606.05501)의 코드 주소와 대상 로봇.
- CMU 다중 IMU 논문 수치(18.4 % / 2.59 %)는 검색 요약값. 원문을 열지 못함(DNS 오류).
- ETH-PBL 논문 수치는 가져오기 도구의 HTML 요약. 표를 직접 보지 않음.
- 수평화한 스캔으로 rf2o가 나아지는지, slam_toolbox 조정값이 이 로봇에 맞는지(시뮬에서 확인).
- 젯슨 CPU에서 높이 지도 노드와 추정기 MLP 실행 시간(예상만 함).

## 출처

열어 읽은 것:

- Pronto README, 소스 트리 — https://github.com/ori-drs/pronto
- invariant-ekf — https://github.com/RossHartley/invariant-ekf
- legged_state_estimator — https://github.com/mayataka/legged_state_estimator
- MUSE — https://github.com/iit-DLSLab/muse
- Cerberus README — https://github.com/ShuoYangRobotics/Cerberus
- Leg-KILO README — https://github.com/ouguangjun/Leg-KILO
- elevation_mapping_cupy `ros2` README, 브랜치 — https://github.com/leggedrobotics/elevation_mapping_cupy
- ANYbotics elevation_mapping `ros2` README — https://github.com/ANYbotics/elevation_mapping
- robot_localization humble-devel 문서와 소스 — https://github.com/cra-ros-pkg/robot_localization
- imu_tools humble `complementary_filter_ros.cpp` — https://github.com/CCNYRoboticsLab/imu_tools
- laser_geometry humble — https://github.com/ros-perception/laser_geometry
- pointcloud_to_laserscan humble README — https://github.com/ros-perception/pointcloud_to_laserscan
- slam_toolbox humble 소스와 예제 설정 — https://github.com/SteveMacenski/slam_toolbox
- ldlidar_stl_ros2 `demo.cpp` — https://github.com/ldrobotSensorTeam/ldlidar_stl_ros2
- ros2_laser_scan_matcher README — https://github.com/AlexKaravaev/ros2_laser_scan_matcher
- ROS rosdistro humble — https://github.com/ros/rosdistro/blob/master/humble/distribution.yaml
- Isaac Lab v2.3.1 소스 트리 — https://github.com/isaac-sim/IsaacLab
- Robot Parkour Learning 코드 — https://github.com/ZiwenZhuang/parkour
- Extreme Parkour 코드 — https://github.com/chengxuxin/extreme-parkour
- elmap-rl-controller README — https://github.com/ETH-PBL/elmap-rl-controller
- Ji et al. 2022 — https://arxiv.org/abs/2202.05481
- DreamWaQ — https://arxiv.org/abs/2301.10602
- Miki et al. 2022, Learning robust perceptive locomotion — https://arxiv.org/abs/2201.08117
- Możaryn, Klimaszewski, Wawrzyński — https://staff.elka.pw.edu.pl/~pwawrzyn/pub-s/1305_legrobvelest.pdf
- 판매사 소스(로컬 사본 `local/archive/hiwonder-rospider`): `imu_filter.launch.py`, `ros_robot_controller_node.py`, `ld19.launch.py`

요약으로만 본 것:

- Plozza et al. 2025 — https://arxiv.org/html/2505.12537v2
- HIMLoco README — https://github.com/InternRobotics/HIMLoco
- OpenSHC README — https://github.com/csiro-robotics/syropod_highlevel_controller
- STEP — https://arxiv.org/abs/2202.05572
- Learning Contact Representation for Leg Odometry — https://arxiv.org/abs/2606.05501
- Camurri et al. 2017 — https://iit-dlslab.github.io/papers/camurri17ral.pdf
- DreamWaQ 구현 문서 — https://leggedgym-ex-doc.readthedocs.io/en/latest/user_guide/blind_locomotion/dreamwaq.html
- 기울어진 스캔 처리 ROS 답변 — https://answers.ros.org/question/366981/what-is-the-optimal-way-to-filter-laser-scans-that-are-taken-when-the-robot-is-tilted-rollpitch
- 사족 로봇 위치 추정·지도 — https://arxiv.org/pdf/2505.02272
- 기술 전환 기준 — https://arxiv.org/pdf/2502.06676
- RENet — https://arxiv.org/pdf/2509.09283
