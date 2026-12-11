# hardware: 3D 출력 부품

로봇에 붙이거나 끼우는 출력 부품입니다. 부품마다 폴더가 하나 있습니다. 폴더 안에는 생성 스크립트, 출력할 STL, 검사 결과(json, 그림), 설계 기록 README가 있습니다.

| 폴더 | 부품 | 상태 |
| --- | --- | --- |
| [laser_tool/](laser_tool/README.md) | 팔 끝 레이저 엔드이펙터. 그리퍼 서보가 레이저 포인터 버튼을 누름. 판마다 폴더 하나(v0~v18) | v18이 지금 기준. v14, v16, v17은 출력함 |
| [leg_servo_mock/](leg_servo_mock/README.md) | 다리 서보 HX-35H 자리에 대신 끼우는 돌지 않는 목업. 출력·조립 안내는 [hx35h_mock_README.md](leg_servo_mock/hx35h_mock_README.md) | 아직 출력 전 |
| [arm_servo_mock/](arm_servo_mock/README.md) | 팔 2번 관절(베이스 회전 바로 위, ID 20) HX-35H 자리에 끼우는 돌지 않는 목업. 0 rad(팔 똑바로 위)로 굳힘. 혼이 다리와 달라(Ø20·Ø19, 구멍 4개) 다리 목업과 따로 만듦 | 아직 출력 전 |

## 만들기

생성 스크립트는 Isaac 컨테이너의 Python과 `manifold3d`로 돌립니다(`data/pydeps`에 설치).

```bash
cd docker
docker compose --profile isaac run --rm -T isaac bash -lc \
  'PYTHONPATH=/home/dev/rospider/data/pydeps $ISAAC_PY /home/dev/rospider/hardware/<폴더>/<스크립트>.py'
```

- 제조사 원본 메시는 `local/archive/hiwonder-rospider`에서 읽습니다. 내부 자료라 git에 없으므로, 그 폴더가 없는 PC에서는 다시 만들 수 없고 저장소의 STL을 그대로 씁니다.
- Isaac 컨테이너는 한 번에 하나만 띄웁니다(GPU 8 GB).

## 출력 공차 (사용자 프린터에서 확인한 값)

새 부품도 처음부터 이 값으로 그립니다. 실물에서 드러난 문제와 그 판은 괄호 안에 적었습니다.

| 자리 | 값 | 근거 |
| --- | --- | --- |
| 둥근 자리(원판, 축, 턱) | 반지름 방향 틈 **0.4 mm** | 0.25 mm는 들어가지 않음. 둥근 구멍은 작게 나옴(레이저 v14 팔 A, v16 손목 턱) |
| 직선 벽 방(서보 몸통 등) | 한쪽 틈 **0.1 mm** | 0.3 mm는 헐거움. 직선 벽은 치수대로 나옴(레이저 v14 서보 방) |
| M2 나사 관통 구멍 | 지름 **2.8 mm** | 2.4는 빡빡해서 나사를 박다 금감(레이저 v16 부싱, v17 몸체) |
| M2 셀프태핑 구멍 | 지름 1.8 mm | 플라스틱에 나사산을 내며 들어감(다리 서보 목업, 아직 실물 확인 전) |
| 나사 구멍·카운터보어 둘레 벽 | **2 mm 이상**, STL 단면에서 잼 | 0.98 mm 벽이 금감(레이저 v17). 잰 방법: [laser_tool/common/wrist_walls.py](laser_tool/common/wrist_walls.py) |
| 보이는 끝 | 둥글게 마감 | 네모 면에 잘린 끝은 "잘린 것처럼" 보임(레이저 v14 팔 B) |

## 설계할 때 확인할 것

- 간섭과 강도만이 아니라 **조립 순서**를 적고, 각 단계에서 부품이 들어가는 길과 드라이버(손잡이 포함)가 닿는지 봅니다.
- 서보, 크랭크 같은 상대 부품은 사양표의 상자 대신 **제조사 메시**에서 잘라 씁니다.
- 실물을 잰 값이 없으면 README에 그렇다고 적고, 처음에는 하나만 출력해 맞춰 봅니다.
