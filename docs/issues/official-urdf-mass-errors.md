# 공식 URDF 질량 오류 3건

- 작성: 2026-11-06 (내부 기록)
- 대상: Hiwonder 공식 저장소 `third_party/hiwonder-rospider` (브랜치 `Jetson_Nano_ROS2`, 커밋 `490080f`)
  - `src/simulations/rospider_description/urdf/base.urdf.xacro` — 실제로 쓰는 질량
  - `src/simulations/rospider_description/urdf/rospider_description.csv` — SolidWorks URDF 내보내기 원본 (링크별 CAD 부품 목록이 있다)
- 실측 근거: 2026-11-03 분해 계측 (`third_party/rospider-rl/rl/scripts/make_real_urdf.py`), 로봇 전체 무게 **3.253 kg** (우리 측 실측, coxa 서보 6개는 몸통 무게에 포함해 쟀다)

> **2026-11-07:** 실측 3.253 kg을 기준값으로 확정했다. 3번(`leg_center`)을 고치지 않은 URDF는 학습에 쓰지 않는다.

## 요약

| # | 문제 | 크기 | rospider-rl 반영 |
|---|---|---|---|
| 1 | 서보 18개 질량이 없음 | −1,062 g | 고침 (11/4, `dfdb8f5`) |
| 2 | `end_*`(발끝)에 종아리 질량이 한 번 더 들어감 | +194 g (32.3 g × 6) | 고침 (1 g으로) |
| 3 | `leg_center_*`에 다리 전체 질량이 한 번 더 들어감 | **+424 g** (70.7 g × 6) | **안 고침** |

공식 URDF 총질량은 1.637 kg으로, 실측 3.253 kg의 절반 수준이다.
1번이 빠진 무게가 2·3번이 더한 무게보다 커서 겉으로는 "가볍다"로만 보였고, 2·3번은 묻혀 있었다.

## 1. 서보 질량 없음

- 공식 다리 링크 질량(LF): coxa 8.009 g, femur 30.408 g, tibla 32.286 g — 플라스틱·금속 부품만 있다.
- 서보 18개(실측 59 g × 18 = 1,062 g)는 어느 링크에도 없다. 몸통 `base_link`도 427.11 g으로 CAD 몸통판 값뿐이다.
- 실측 다리 1개(부품 3 + 서보 2) = 201 g. 공식값 103 g(coxa + femur + tibla + end)의 약 1.95배.
- 실측 부품만: coxa 14 g, femur 27 g, tibla 38 g.

rospider-rl 처리: 서보를 그 관절의 **부모 링크**에 상자로 더했다(femur 서보 → coxa 링크, tibia 서보 → femur 링크).
coxa 서보는 몸통에 고정되므로 몸통 무게에 들어간다.

## 2. `end_*`에 종아리 질량 중복

- `rospider_description.csv` 7행: `end_LF`의 CAD 부품이 `tibla_LF.stp`로 되어 있다. 즉 종아리 부품이 `tibla_LF`와 `end_LF` 두 링크에 지정됐다.
- 그래서 `end_*` 질량이 32.286 g으로 tibla와 같다 (`base.urdf.xacro` 143행 등).
- 실제 발끝은 종아리 끝부분이라 별도 질량이 거의 없다.

rospider-rl 처리: `end_*` 질량을 1 g으로 (0이면 PhysX가 불안정).

## 3. `leg_center_*`에 다리 전체 질량 중복

![leg_center 메시](official-urdf-leg-center.png)

- `rospider_description.csv` 3행: `leg_center_LF`의 CAD 부품이 `coxa_LF.stp; femur_LF.stp; tibla_LF.stp` — **다리 부품 3개 전부**다.
- 그래서 질량 70.703 g = coxa 8.009 + femur 30.408 + tibla 32.286 g으로 정확히 같다 (`base.urdf.xacro` 139·151·163·175행 등).
- 질량 중심도 조인트에서 약 9 cm 떨어진 다리 중간 `(0.0627, 0.0627, −0.0289)`에 있다.
- `meshes/body/leg_center_LF.STL`(86,034 삼각형)도 coxa부터 발끝까지 다리 하나 전체 모양이다(위 그림 왼쪽). 몸통에 붙여 그리면 실제 `coxa_LF` 링크(파랑)가 그 안에 묻힌다(위 그림 오른쪽).
- 화면에 안 보였던 이유: `base.urdf.xacro`의 `leg_center` 링크는 visual이 없고 반지름 5 mm 구 충돌체만 있다. 질량 블록만 남아 있었다.
- 의도는 몸통에 붙는 기준 프레임(질량 거의 0)이었을 것으로 본다. SolidWorks 내보내기에서 이 링크에 부품을 잘못 지정한 것으로 보인다.

### rospider-rl 영향

`make_real_urdf.py`는 `leg_center_*`를 건드리지 않아 공식값 70.7 g이 그대로 남았다.

| | 실측 | `rospider_real.urdf` |
|---|---|---|
| 다리 6개 (coxa + femur + tibla + end) | 1.206 kg | 1.206 kg |
| 몸통 (coxa 서보 6개 포함) | 3.253 − 1.206 = 2.047 kg | `base_link` 2.044 kg |
| `leg_center` 6개 | (몸통에 이미 포함) | **+0.424 kg** |
| 합계 | **3.253 kg** | **3.674 kg** (+13 %) |

11/4 이후 학습한 정책은 실제보다 421 g 무거운 로봇으로 학습됐다.

### 수정 방향 (rospider-rl `rl/scripts/make_real_urdf.py`)

1. `leg_center_*` 질량을 1 g으로 줄인다 (`end_*`과 같은 방식). → 총 약 3.256 kg
2. (선택) `BODY_GUESS` 0.896 → 0.899 kg으로 3 g 맞추고, 주석의 "추정"을 "실측 총무게 3.253 kg에서 역산"으로 바꾼다.
3. (선택, 관성) coxa 서보 354 g을 `base_link`에서 빼서 `leg_center_*` 6곳에 59 g씩 서보 위치로 옮긴다. 총무게는 그대로.
4. 오래된 기록 정리: `rl/source/rospider_rl/rospider_asset.py` 6행 "총질량 2.8116 kg", `rl/results/real_mass_rounds.md`의 Body payload "estimate"와 뎁스 카메라 "100 g estimate"(실측 43 g).
5. 수정 후 재학습.

## 참고

- 그림 생성: `python3 render_leg_center.py ../../third_party/hiwonder-rospider/src/simulations/rospider_description/meshes/body official-urdf-leg-center.png` (PIL만 사용, 공식 STL을 URDF 조인트 위치에 배치)
- 공식 GitHub 이슈: 2026-11-06 기준 1건("Asymmetric RM leg geometry", RM 다리 `end_RM_joint` 원점과 coxa 한계 비대칭). 질량 관련 보고는 없다. 이 문서는 외부에 올리지 않는다.
