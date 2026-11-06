# ROSpider 개발 환경

ROSpider 팀이 같은 환경에서 시뮬레이션과 강화학습을 할 수 있도록 Docker 환경을 제공합니다.
구조와 설계 이유는 [아키텍처 문서](docs/ARCHITECTURE.md)를 보세요.

> **현재 상태:** ROS 환경, Isaac 환경, 두 환경의 토픽 연결, `./rospider` 명령을 PC 한 대에서 headless로 확인했습니다. GUI 화면과 다른 PC 설치는 아직 시험하지 않았습니다.

## 빠른 시작

[준비물](#준비물)을 설치한 뒤 아래를 실행합니다.

```bash
./rospider setup          # 호스트 점검, NVIDIA EULA 동의
./rospider build ros      # ROS 이미지 빌드
./rospider build isaac    # Isaac 이미지 빌드 (오래 걸립니다)
./rospider doctor --full  # 환경 진단과 실행 시험
```

| 명령 | 하는 일 |
| --- | --- |
| `./rospider shell` | ROS 환경에 들어갑니다 |
| `./rospider isaac` | Isaac 환경에 들어갑니다 |
| `./rospider train <인자>` | Isaac Lab 학습을 실행합니다 |
| `./rospider doctor` | 환경을 진단하고 해결 방법을 알려 줍니다 |

`shell`과 `isaac` 뒤에 명령을 붙이면 들어가지 않고 그 명령만 실행합니다.

## 구성

| 환경 | Python | 포함 내용 | 상태 |
| --- | --- | --- | --- |
| ROS | 3.10 | ROS 2 Humble, Gazebo Fortress, Nav2, MoveIt | 사용 가능 |
| Isaac | 3.11 | Isaac Sim 5.1, Isaac Lab 2.3.1, PyTorch 2.7.0, CUDA 12.8 | 사용 가능 (headless로 확인) |

Python이 두 개인 것은 의도된 구성입니다. Humble은 3.10, Isaac Sim 5.1은 3.11이 필요합니다. [이유 보기](docs/ARCHITECTURE.md#1-python은-310과-311을-둘-다-쓴다)

## 준비물

- Ubuntu 22.04
- NVIDIA GPU와 드라이버 580
- Docker Engine, Docker Compose, NVIDIA Container Toolkit
- 디스크 여유 공간: ROS 이미지만 약 6GB, Isaac 이미지는 약 36GB (직접 빌드하면 빌드 캐시가 더 필요합니다. 100GB 이상 권장)

### 드라이버 설치

```bash
sudo apt-get update
sudo apt-get install -y nvidia-driver-580-open
sudo reboot
```

재부팅 후 버전을 확인합니다.

```bash
nvidia-smi --query-gpu=name,driver_version --format=csv
```

> `ubuntu-drivers autoinstall`은 쓰지 마세요. 팀 표준이 아닌 595가 설치될 수 있습니다.

자동 업그레이드를 막으려면 설치된 드라이버 패키지를 `apt-mark hold`로 고정합니다.

### Docker 설치

[Docker Engine](https://docs.docker.com/engine/install/ubuntu/)과 [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)을 공식 문서대로 설치한 뒤 아래를 실행합니다.

```bash
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
sudo usermod -aG docker "$USER"   # 적용하려면 다시 로그인
```

`docker` 그룹은 사실상 root 권한과 같습니다.

컨테이너에서 GPU가 보이는지 확인합니다.

```bash
docker run --rm --gpus all ubuntu:22.04 nvidia-smi
```

## ROS 환경 사용

```bash
./rospider shell
```

자체 패키지는 `ws/src/`에 넣습니다. 호스트의 `ws/`가 컨테이너의 `/home/dev/ws`로 연결되므로, 컨테이너를 지워도 코드는 남습니다.

```bash
cd ~/ws
colcon build --symlink-install
```

## Isaac 환경 사용

Isaac Sim을 실행하려면 PC마다 NVIDIA EULA에 동의해야 합니다. `./rospider setup`에서 내용을 확인하고 직접 동의합니다. 동의 기록은 `docker/.env`에 남고, 이 파일은 커밋하지 않습니다.

컨테이너 안에서 Python은 `$ISAAC_PY`로 실행합니다. 아래는 Isaac Lab 예제를 짧게 학습하는 명령입니다.

```bash
./rospider train --task Isaac-Velocity-Flat-Anymal-C-v0 --num_envs 1024 --max_iterations 10
```

결과는 `ws/logs/`에 저장됩니다. `pip check`에 나오는 경고 3건은 [알고 있는 경고](docs/ARCHITECTURE.md#7-isaac-lab을-설치할-때-예외를-둔다)입니다.

## Isaac과 ROS 연결

두 환경을 각각 띄우면 ROS 토픽으로 통신합니다. 기본값이 같아 따로 설정할 것은 없습니다.

- **시작 지연:** 렌더링을 쓰는 장면은 첫 스텝까지 1분 가까이 걸릴 수 있고, 그동안 토픽이 나오지 않습니다.
- **시뮬레이션 시간:** Isaac은 실시간에 맞춰 돌지 않습니다. 시뮬레이션 시간을 따라야 하는 ROS 노드는 `/clock`과 `use_sim_time`을 쓰세요.
- **`/clock` 발행:** 시뮬레이션이 재생 중이고 앱이 업데이트될 때 나옵니다. `world.step(render=True)`로 확인했습니다.

## 실기체 연결

기본 설정에서는 ROS와 Gazebo 통신이 이 PC 안에만 머뭅니다. 실기체와 통신하려면 셸 진입 전에 값을 바꿉니다.

```bash
export ROS_LOCALHOST_ONLY=0
export IGN_IP=<이 PC의 IP>
./rospider shell
```

## 문서 규칙

환경을 바꾸는 결정은 [아키텍처 문서](docs/ARCHITECTURE.md)에 이유와 검토한 대안을 함께 남기고, 사용법이 바뀌면 이 문서도 고칩니다.
