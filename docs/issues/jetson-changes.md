# 젯슨에서 바꾼 것 정리

- 작성: 2026-11-07 (내부 기록)
- 대상: ROSpider 실물(Ultimate 키트)의 Jetson Orin Nano 8GB, L4T R36.4.3
- 근거: [`docs/jetson/JETSON_SETUP.md`](../jetson/JETSON_SETUP.md)의 작업 기록. 이 문서를 쓸 때 젯슨에 다시 접속해 확인하지는 않았다.

## 요약

| # | 구분 | 내용 | 남아 있나 |
| --- | --- | --- | --- |
| 1 | 파일 수정 | `~/wifi_manager/wifi.py` 163~165행, 핫스팟 보안을 TKIP에서 CCMP로 | 남음 |
| 2 | 파일 추가 | `~/wifi_manager/wifi.py.bak-tkip` (1번의 원본 백업) | 남음 |
| 3 | 상태 변경 | 서보 토크 켜기·끄기, 다리 자세 시험, 그리퍼 저속 시험 | 전원을 다시 넣으면 사라짐 |
| 4 | 재시작 | `wifi.service` 재시작, 여러 번 재부팅, 드라이버 1회 종료 | 남지 않음 |
| 5 | 하드웨어 | 다리 묶음 재조립 (LF↔RR, LM↔LR) | 실물에 남음 |
| 6 | 패키지 설치 | Tailscale 1.104.7 (`tailscaled.service` 활성화), 2026-11-17 | 남음 |
| 7 | 폴더 추가 | `~/rsp_ws` (우리 패키지 7개, 정책 `clock_3`, 빌드 결과, 실행 스크립트와 기록), 2026-11-17. 기존 파일은 바꾸지 않음. `rm -rf ~/rsp_ws`로 제거 | 남음 |
| 8 | 프로세스 시작 | 오후 측정 때 끈 `ros_robot_controller`를 공식 launch로 다시 띄움, 2026-11-17 | 재부팅하면 사라짐 |

젯슨의 저장장치에 남은 변경은 1번, 2번, 6번, 7번이다(6번과 7번은 11/17에 추가). 나머지는 실행 중 상태나 실물에 관한 것이다.

## 1. Wi-Fi 핫스팟 보안 설정 (2026-11-05)

- **증상:** 핫스팟 `WN-25042732`가 `WPA + TKIP` 전용으로 잡혀 있었다. 폰에서는 비밀번호 오류가 나고 연결에 실패했다.
- **원인:** `~/wifi_manager/wifi.py`가 연결을 지우고 `WPA + TKIP`으로 다시 만든다. 그래서 `nmcli`로 바꾼 설정이 재부팅 때 되돌아가는 것으로 보았다.
- **조치:** 사용자 요청으로 163~165행을 `rsn`, `ccmp`, `ccmp`로 바꿨다. 원본은 `~/wifi_manager/wifi.py.bak-tkip`에 보관했다.
- **확인한 것:** `wifi.service`를 재시작한 뒤에도 설정이 유지됐다. PC에서 스캔하면 `WPA2 WPA3`(`pair_ccmp group_ccmp psk sae`)로 보였다.
- **확인하지 않은 것:** 재부팅 뒤에도 유지되는지, 폰으로 실제 접속되는지.

되돌리는 방법:

```bash
cp -p ~/wifi_manager/wifi.py.bak-tkip ~/wifi_manager/wifi.py
sudo systemctl restart wifi.service
```

## 2. 파일을 바꾸지 않은 작업

- **도구 실행:** `tools/jetson/*.py`는 `ssh ... 'python3 -' < 파일` 방식으로 표준 입력으로 보내 실행만 했다. 젯슨에 파일로 저장하지 않았다.
- **서보:** 토크 켜기·끄기, `leg_low_pose.py`의 `prep`/`low`/`rest`/`release`, 그리퍼 저속 시험을 했다. 서보 EEPROM(ID, 편차) 쓰기 기록은 없다.
- **드라이버 종료 (2026-11-06 08:13):** `get_state` 서비스에 `get_voltage: 1`을 넣어 호출했다. 공식 노드가 SDK에 없는 함수를 불러 `ros_robot_controller`가 종료됐다. 코드는 고치지 않았고 재부팅으로 되살렸다.
- **다리 재조립:** 11/3 분해 후 다시 조립할 때 LF↔RR, LM↔LR의 femur·tibia 묶음이 서로 바뀌어 있었다. 서보 ID 확인으로 찾아 다시 조립했다. 소프트웨어 변경은 아니다.

## 3. Tailscale 설치 (2026-11-17)

- **이유:** 사용자 요청.
- **방법:** 젯슨에 인터넷이 없어 PC에서 `tailscale_1.104.7_arm64.deb`를 받아 SHA256을 확인하고, `scp`로 옮겨 `sudo dpkg -i`로 설치했다. 옮긴 파일은 설치 뒤 지웠다.
- **바뀐 것:** `tailscale` 패키지와 `tailscaled.service`(부팅 때 자동 시작). apt 저장소와 서명 키는 등록하지 않았다.
- **확인한 것:** `tailscale version` 1.104.7, 서비스 `active`, `tailscale status`는 `Logged out`. 설치 전후로 `start_app_node.service`는 `active`였고 재시작하지 않았다.
- **하지 않은 것:** tailnet 로그인. 젯슨에 인터넷이 없고 시계가 1970년이라 진행하지 못했다.
- **11/17에 끝낸 프로세스:** 사용자 승인으로 `voice_control`(마이크 녹음을 위해)과 `ros_robot_controller`(서보 응답 측정을 위해)를 `SIGTERM`으로 끝냈다. 파일은 바꾸지 않았고 재부팅하면 다시 뜬다.
- **그 밖에 11/17에 한 일:** 읽기 전용 실측([기록](../experiments/2026-11-17-robot-readonly-measurement.md)). 정책 모델 사본을 `/tmp`에 두고 추론 시간을 잰 뒤 지웠다. 그 밖에 남긴 파일은 없다.

되돌리는 방법:

```bash
sudo dpkg --purge tailscale
```

## 4. 우리가 만들지 않은 변경

아래 흔적은 받기 전부터 있던 것으로 본다. 출하 상태를 비교할 기준 이미지가 없어 확정하지는 못했다.

- `ros2_ws/src/large_models`: 마지막 커밋 2025-10-21, 수정 파일 8개, 추적 안 되는 폴더 2개
- `third_party_ws`: 원본 저장소 대비 삭제 등 변경 다수
- 2026-03-05에 수정된 파일 13개: 이미지 버전 날짜와 같은 날이라 출하 전 작업으로 판단했다.

Hiwonder 원본 이미지는 주문번호를 적어 `support@hiwonder.com`에 메일로 요청하면 받을 수 있다. 받으면 이 절의 판단을 확정할 수 있다.

## 남은 일

- [ ] 재부팅 후 `wifi.py` 설정 유지와 폰 접속 확인
- [ ] 읽기 전용 점검: `diff ~/wifi_manager/wifi.py.bak-tkip ~/wifi_manager/wifi.py`로 차이가 3행뿐인지 확인
- [ ] 읽기 전용 점검: 11/5 이후 바뀐 파일이 더 있는지 확인. 시계가 재부팅마다 되돌아가므로 날짜 조건만으로는 부족하다.
- [ ] 원본 이미지를 받을지 결정
- [ ] Tailscale 로그인(젯슨 인터넷 연결과 시계 맞추기가 먼저) 또는 쓰지 않으면 제거
