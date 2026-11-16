# docker/dds/ (예정)

젯슨과 통신할 때 쓰는 DDS 설정을 둡니다.

- **젯슨 쪽 값:** Fast DDS, 도메인 10, `ROS_LOCALHOST_ONLY=0`. 2026-11-07에 읽기 전용으로 확인했습니다. 젯슨은 고치지 않으므로 PC 쪽에서 맞춥니다.
- **`fastdds_robot.xml`:** 같은 네트워크의 다른 PC가 로봇에 명령을 보내지 못하게, USB-C 링크(`192.168.55.x`)의 젯슨 주소로만 통신하도록 묶을 예정입니다.
- **PC 안에서만 쓸 때:** 지금처럼 CycloneDDS, localhost 전용입니다(`compose.yaml` 기본값).
