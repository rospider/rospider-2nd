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

## 재부팅하면 학교 와이파이 설정이 지워짐 (2026-12-11)

- **증상:** 12/06 뒤로 Tailscale에서 젯슨이 오프라인이었습니다. 12/11 부팅 기록에는 `rsp-hansung did not come up`이 5초 간격으로 3번 찍히고 핫스팟으로 돌아갔습니다.
- **원인:** 공식 `~/wifi_manager/wifi.py`의 `disconnect()`가 부팅 때 `rm /etc/NetworkManager/system-connections/*`를 실행합니다. 우리 연결 프로필(비밀번호가 든 키파일)도 이때 함께 지워집니다. 12/06에는 설치 직후 재부팅 없이 확인해서 드러나지 않았습니다(위 "아직 확인하지 않은 것").
- **고친 것 (`tools/jetson/wifi_client.sh`, 공식 파일은 그대로):**
  - `install`이 프로필 사본을 `/etc/rsp-wifi-client.d/`(root만, 700/600)에 함께 둡니다.
  - 부팅 때 `run`은 공식 핫스팟이 켜진 뒤, 프로필이 없으면 사본에서 되살리고(`nmcli con reload`) 접속합니다.
  - `uninstall`은 사본도 지웁니다.
- 지워진 비밀번호는 저장소에도 PC에도 없으므로 `tools/jetson/wifi_setup.sh <학번>`을 한 번 다시 실행해 입력해야 합니다.
- **시계:** 젯슨 시계가 12/06에 머물러 있었고, RTC는 1970년이었습니다(백업 전지가 없는 것으로 보임). 네트워크가 없으면 NTP로 맞출 수 없어서 12/11에 PC 시간으로 맞췄습니다(`date -s`, `hwclock -w`). 전원을 완전히 끄면 다시 틀어질 수 있고, 와이파이에 붙으면 NTP가 맞춥니다.
- **다시 설치 (12/11):** 사용자가 `wifi_setup.sh`로 비밀번호를 다시 넣었습니다. `rsp-hansung`에 10.30.13.147/22로 붙었고, 사본은 `/etc/rsp-wifi-client.d/`에 있습니다. HTTPS가 되고, NTP도 동기화됐습니다(`0.pool.ntp.org`, 37 ms).
- **Tailscale:** 접속 뒤에도 "logged out"으로 멈춰 있었습니다. 부팅 때 네트워크가 없어 첫 접속(IPv6)이 실패한 채로 남아 있었기 때문입니다. `sudo systemctl restart tailscaled`를 하자 `rospider` 100.109.14.82로 돌아왔고, PC에서 Tailscale과 학교 망 SSH가 모두 됩니다. 다음 부팅에도 같은 일이 생길 수 있어서, 사용자 요청(12/11)으로 `run`에 한 단계를 넣었습니다. 와이파이에 붙은 뒤 `tailscale status`가 실패하면 `tailscaled`를 다시 시작합니다. 젯슨의 `/usr/local/sbin/rsp-wifi-client`도 이 판으로 바꿨습니다(저장소본과 같음).
- 상태 경고 `connmark` 모듈 없음(iptables)은 젯슨 커널 쪽 문제로, 접속에는 영향이 없습니다.
- **재부팅 확인 (12/11 14:30):** 부팅 약 45초 뒤 `restored rsp-hansung from /etc/rsp-wifi-client.d`가 찍혔고, 8초 뒤 10.30.13.147로 붙었습니다. 재부팅 약 3분 뒤 PC에서 Tailscale SSH가 됐습니다. 이번에는 Tailscale이 스스로 붙어서 재시작 단계는 돌지 않았습니다. 시계는 RTC에 넣은 값이 남아 있었고 NTP로도 맞춰졌습니다. 보드 드라이버는 뜨지 않았습니다(로봇은 움직이지 않음).

## 공식 `wifi.service`를 끔 (2026-12-21, 사용자: "제조사 WIFI 비활성화 시켜")

- **증상:** 12/20 밤과 12/21 0시쯤, 젯슨 전원을 다시 켜면 와이파이, Tailscale, USB 어느 쪽으로도 들어가지지 않았습니다. USB로 들어가 보면 `wlan0`이 공식 핫스팟 `WN-25042732`에 있었습니다. 우리 `rsp-wifi-client`가 학교 와이파이에 붙은 뒤 약 14초 지나 공식 `wifi.py`가 핫스팟을 다시 만들어 가져갔습니다. 그때마다 USB로 들어가 우리 서비스를 다시 실행했습니다.
- **한 것(USB, 192.168.55.1):** `sudo systemctl disable --now wifi.service`를 실행했습니다. `multi-user.target.wants`의 링크만 지웠고, `wifi.py`와 서비스 파일은 그대로입니다. 그 뒤 `sudo systemctl restart rsp-wifi-client.service`로 `rsp-hansung`에 10.30.13.147/22로 다시 붙었고, PC에서 학교 망 SSH가 됩니다.
- **바뀌는 것:**
  - 부팅 때 공식 핫스팟이 켜지지 않습니다. 같은 서비스가 하던 프로필 지우기(`rm /etc/NetworkManager/system-connections/*`)도 더는 일어나지 않습니다.
  - 공식 앱이 핫스팟으로 붙는 기능은 쓸 수 없습니다. `button_scan.py`, `find_device.py`, `remote.py`는 따로 떠 있어서 그대로입니다.
  - 우리 `rsp-wifi-client`는 "핫스팟이 켜진 뒤"를 기다리다가 시간이 지나면 접속합니다. 다음 부팅에서 걸리는 시간은 아직 재 보지 않았습니다.
- **되돌리기:** `sudo systemctl enable --now wifi.service`
