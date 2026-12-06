# 젯슨 와이파이: 학교 와이파이에 스스로 붙고, 없으면 핫스팟 (2026-12-06)

사용자 요청(12/06): 앞으로 젯슨을 원격으로 쓰기 위해, 젯슨이 학교 와이파이(`hansung`, WPA2 Enterprise)에 스스로 붙게 할 것.

## 지금까지의 상태 (공식 설정)

- `wlan0`은 핫스팟(`WN-` + CPU 일련번호 8자리, 192.168.149.1)입니다. 공식 `wifi.service`(`~/wifi_manager/wifi.py`)가 **부팅 때마다** 핫스팟 연결을 지우고 다시 만들어 켠 뒤 끝납니다. 그래서 `nmcli`로 바꾼 것은 재부팅하면 되돌아갑니다(11/05 기록과 같음).
- 공식 일반 접속 모드(`wifi_conf.py`의 `WIFI_MODE = 2`)는 비밀번호 방식(WPA-PSK)만 지원합니다. 학교 와이파이는 PEAP + GTC(아이디와 비밀번호)라 공식 설정으로는 붙을 수 없습니다.
- 유선 랜은 꺼져 있습니다. PC와는 USB-C(192.168.55.1)로 이어집니다.

## 한 것

| 정한 것 | 이유 |
| --- | --- |
| 공식 `wifi.service`와 `wifi.py`는 고치지 않고, 우리 서비스 `rsp-wifi-client.service`를 하나 더함. 공식 서비스가 핫스팟을 켜고 끝나면 학교 와이파이로 바꿈(3번 시도) | 공식 파일을 그대로 둠. 이 서비스만 끄면 원래대로 |
| 학교 와이파이가 없는 곳에서는 핫스팟을 다시 켬 | 대회장 등에서도 지금처럼 핫스팟으로 접속 |
| 연결 프로필은 NetworkManager 키파일 `/etc/NetworkManager/system-connections/rsp-hansung.nmconnection`(root만 읽음, 600). 비밀번호는 사용자가 직접 입력하고, 저장소와 PC에는 남지 않음 | 비밀번호 보호 |
| 아이디는 실행할 때 인자로 줌(저장소에 넣지 않음) | 개인 정보 |
| PC의 SSH 공개 키를 젯슨 `~/.ssh/authorized_keys`에 추가 | 비밀번호 없이 원격 접속 |
| Tailscale 로그인(`--hostname=rospider`, 사용자가 브라우저에서 승인) | 학교 망이 기기끼리 접속을 막거나 IP가 바뀌어도, 다른 장소에서도 같은 이름으로 접속 |

젯슨에 더해지는 것: `~/rsp_ws/tools/wifi_client.sh`, `/usr/local/sbin/rsp-wifi-client`, `/etc/systemd/system/rsp-wifi-client.service`, `/etc/rsp-wifi-client.conf`, 연결 프로필 `rsp-hansung`, `authorized_keys` 한 줄, Tailscale 로그인 상태.

## 실행 (PC, 저장소 폴더, USB-C 연결 상태)

```bash
tools/jetson/wifi_setup.sh <학번>          # 젯슨 비밀번호, sudo 비밀번호, 와이파이 비밀번호를 차례로 입력
ssh ubuntu@192.168.55.1 'bash ~/rsp_ws/tools/wifi_client.sh status'    # 상태
ssh -t ubuntu@192.168.55.1 'sudo bash ~/rsp_ws/tools/wifi_client.sh uninstall'   # 되돌리기: 핫스팟만
```

## 영향

- 학교 와이파이가 잡히는 곳에서는 젯슨 핫스팟이 꺼져 있습니다. 핫스팟(AP 모드)으로 접속하는 다른 그룹과 공식 앱은 그동안 붙을 수 없습니다.
- 학교 와이파이가 중간에 끊기면 NetworkManager가 다시 붙으려 합니다(자동 연결 우선순위 10). 부팅 때 실패하면 핫스팟으로 돌아가고, 다음 부팅까지 그대로입니다.

## 결과 (2026-12-06)

- 설치 후 `rsp-hansung`으로 연결됐습니다: `wlan0` 10.30.13.147/22, 5260 MHz, 신호 −64 dBm. 핫스팟 `WN-25042732`는 꺼졌습니다.
- 무선 칩: Realtek(PCI `10ec:c852`). 핫스팟과 손님 모드 둘 다 됩니다.
- 인터넷: HTTPS는 됩니다(`pkgs.tailscale.com` 200). 학교 망은 ping(ICMP)을 막아서 `ping 8.8.8.8`은 실패합니다. 기본 경로는 `wlan0`(metric 600)이 USB 쪽(20425)보다 앞섭니다.
- PC(10.30.3.135)에서 젯슨(10.30.13.147)으로 와이파이를 통해 ping과 SSH가 됩니다. 학교 망은 기기끼리의 접속을 막지 않았습니다. 호스트 키는 USB 쪽과 같습니다(`SHA256:YyRP8TwV…`).
- PC의 SSH 키가 등록되어 비밀번호 없이 접속됩니다.

**처음 설치본에서 고친 것(저장소, 12/06).** 젯슨의 `/usr/local/sbin/rsp-wifi-client`는 처음 설치본 그대로이고, 다음에 `install`을 다시 하면 바뀝니다.
- 공식 `wifi.service`는 핫스팟을 켠 뒤에도 끝나지 않습니다(LED 스레드). 그래서 "끝날 때까지 기다림"이 늘 90초를 다 썼습니다. 이제는 핫스팟이 켜진 것을 보면 바로 넘어갑니다.
- 인터넷 확인을 ping에서 HTTPS로 바꿨습니다.
- `/etc/rsp-wifi-client.conf`(연결 이름만 들어 있음)를 644로 바꿔, `status`를 sudo 없이 볼 수 있게 했습니다. 처음 설치본은 600이라 `status`가 "connection: none"으로 나옵니다.

**고친 설치본 적용 (12/06).** 사용자가 `sudo install`로 `/usr/local/sbin/rsp-wifi-client`를 바꾸고 `/etc/rsp-wifi-client.conf`를 644로 했습니다. 저장소본과 같습니다(sha256 `cf7f2081…`).

**Tailscale (12/06).** 로그인됐습니다. 젯슨은 `rospider` 100.109.14.82(`rospider.tail95c183.ts.net`, 계정 `devrospider@`)이고, PC에서 ping과 SSH가 됩니다. 젯슨의 Tailscale 계정은 PC의 계정과 달라서, 사용자가 젯슨을 PC 계정에 **공유(share)** 해 두었습니다. 공유받은 쪽(PC)에서 젯슨으로 거는 연결은 되지만, 젯슨이 PC 쪽 기기로 먼저 거는 연결은 Tailscale 공유 규칙상 막히는 것으로 압니다(확인 안 함). 그래서 ROS 2 토픽(DDS)처럼 양쪽이 서로 먼저 보내는 통신은 Tailscale로는 안 될 수 있고, 그때는 학교 망이나 USB-C를 씁니다. 호스트 키는 USB 쪽과 같습니다.

```bash
ssh ubuntu@100.109.14.82        # 어디서든 (Tailscale)
ssh ubuntu@10.30.13.147         # 학교 망 안 (DHCP라 바뀔 수 있음)
ssh ubuntu@192.168.55.1         # USB-C
```

**아직 확인하지 않은 것:** 재부팅 뒤 스스로 붙는지(부팅 서비스)와 걸리는 시간.
