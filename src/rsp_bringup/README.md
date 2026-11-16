# rsp_bringup (뼈대)

launch 파일과 실행 설정입니다.

| 예정 | 내용 |
| --- | --- |
| `launch/sim.launch.py` | Isaac 배포 검증 시뮬 + `rsp_sim_io` + `rsp_policy_runner` |
| `launch/robot.launch.py` | 젯슨에서 `rsp_policy_runner`만 실행. 공식 bringup은 젯슨이 이미 띄움 |
| `config/` | 시뮬/로봇별 매개변수 |
