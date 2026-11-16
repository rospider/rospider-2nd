# rsp_description

ROSpider 로봇 모델(URDF)입니다. **2026-11-08부터 기준 모델은 Hiwonder 공식 모델에서 만든 `rospider.urdf`와 `rospider_walk.urdf`입니다.** 학습과 시뮬에는 `rospider_walk.urdf`를 씁니다.

| 파일 | 총질량 | 용도 |
| --- | --- | --- |
| `urdf/rospider.urdf` | 3.253 kg | **기준 모델.** 공식 링크·관절 전부(다리, 팔, 그리퍼, 센서). ROS 도구(RViz, robot_state_publisher, MoveIt)용 |
| `urdf/rospider_walk.urdf` | 3.253 kg | **보행 학습·시뮬용.** 팔·그리퍼를 보행 자세로 고정하고 몸통에 붙은 것을 `base_link` 하나로 합침. 루트 `base_link`, 발 `end_*`는 별도 바디 |
| `urdf/rospider_measured.urdf` | 3.2561 kg | 이전 모델 (11/07~11/08 학습). rospider-rl `rospider_real.urdf` 기반, 팔 없음, 자세가 실물과 다름. 지난 결과 재현용으로만 둠 |
| `urdf/rospider_original.urdf` | 3.6743 kg | 이전 모델의 비교용 (leg_center 중복 질량 포함) |

공식 URDF의 문제와 이전 모델과의 차이는 [`docs/issues/urdf-audit.md`](../../docs/issues/urdf-audit.md)에 있습니다.

## 만드는 법

```bash
./rospider deps     # third_party/hiwonder-rospider 받기 (deps.repos 고정 커밋)
./rospider shell    # ROS 컨테이너 (xacro, numpy, yaml 필요)
python3 ~/rospider/src/rsp_description/scripts/build_models.py
```

- 공식 xacro를 고치지 않고 읽어서 펼친 뒤, 아래 수정을 적용합니다.
- 하드웨어 값(서보 사양과 위치, 실측 질량, 기립 자세, 팔 보행 자세)은 전부 [`config/hardware.yaml`](config/hardware.yaml)에 출처와 함께 있습니다.
- 총질량이 실측 3.253 kg과 다르면 스크립트가 멈춥니다.

| 수정 | 내용 |
| --- | --- |
| `end_RM` 원점 | 발끝을 정강이 끝으로 (다른 다리와 같은 자리) |
| 중복 질량 | `leg_center_*`(다리 전체 70.7 g), `end_*`(정강이 32.3 g) → 거의 0 |
| 서보 | CAD에서 서보 케이스가 있는 링크에 서보 질량을 넣음. coxa 서보는 몸통 |
| 실측 질량 | 다리 201 g, 팔 402 g, 배터리 254 g, 총 3.253 kg. 남는 345 g은 몸통 |
| `link3` | 무게중심을 메시와 같은 방향으로 |
| 관절 한계 | 토크·속도를 서보 사양으로 (범위는 공식값 그대로) |
| 발 | 반지름 9 mm 구 충돌 |

## 메시

공식 메시를 `package://rospider_description/meshes/...`로 참조하고 복사하지 않습니다(76 MB, 공식 저장소에 라이선스 표기가 없어 내부 용도로만 씀).

- **Isaac 컨테이너:** compose가 `ROS_PACKAGE_PATH`에 `third_party/hiwonder-rospider/src/simulations`를 넣어 둡니다. 이 값이 없으면 변환은 성공하지만 **메시가 경고 없이 빠집니다.**
- **ROS 컨테이너:** 공식 `rospider_description` 패키지를 아직 빌드하지 않으므로 RViz에서는 메시가 안 보입니다. 필요해지면 빌드 방법을 정합니다(`third_party`에 빌드 산출물이 생기지 않게).
- 이전 모델(`rospider_measured`, `rospider_original`)은 `meshes/body/`의 저해상도 사본을 씁니다.

USD 변환과 확인용 렌더:

```bash
./rospider rl rl/scripts/import_urdf.py --urdf rospider_walk     # data/usd/rospider_walk.usd
./rospider rl rl/scripts/view_models.py --views front,top        # data/videos/models.png
```

## 확인한 것 (2026-11-08)

- 총질량 3.253 kg, 다리 1개 201 g
- 공식 자세에서 몸통 바닥 높이 77.3 mm (동희 측정 77.4 mm)
- 팔 보행 자세의 카메라 방향: 수평에서 4.4° 위 (동희 기록 약 4°)
- Isaac Sim 5.1 변환: 바디 25개, 회전 관절 18개, 질량 3.253 kg, 루트 `base_link`
- 렌더 비교: [`docs/issues/urdf-models-compared.png`](../../docs/issues/urdf-models-compared.png)

## 아직 실물로 확인하지 않은 값

- 관절 범위의 좌우 비대칭: coxa RF `[-1.5, 1]`, RM·RR `[-1, 1.5]`. tibia 상한 1.35 / 1.375
- femur·tibia 서보가 붙는 링크 (CAD 기준으로 넣음)
- 다리 서보 모델명 (HX-35H, CAD 형상과 팀원 확인 기준)
- Jetson 질량과 위치, 나머지 345 g의 분포
