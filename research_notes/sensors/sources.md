# 센서 사양 조사의 출처 (2026-11-16)

[docs/design/sensors.md](../../docs/design/sensors.md)의 "사양" 값이 나온 곳입니다. `[idx]`는 판매 페이지가 접속을 막아(HTTP 429) 검색 요약으로만 읽은 것이라 원문 재확인이 필요합니다. `[3p]`는 제조사 원본이 아닌 제3자 사본입니다.

| 내용 | URL |
| --- | --- |
| LD19 데이터시트 V1.0 | https://raw.githubusercontent.com/ldrobotSensorTeam/ld19/master/datasheet/LDROBOT_LD19_Datasheet_V1.0.pdf |
| LD19 개발 설명서 V2.3 | https://elecrow.com/download/product/SLD06360F/LD19_Development%20Manual_V2.3.pdf |
| STL-19P 데이터시트 v1.0 | https://files.waveshare.com/wiki/D500-LiDAR-Kit/LDROBOT_STL-19P_Datasheet_EN_v1.0(1).pdf |
| ldlidar_stl_ros2 (bf668a8) | https://github.com/ldrobotSensorTeam/ldlidar_stl_ros2/tree/bf668a89baf722a787dadc442860dcbf33a82f5a |
| Hiwonder ROSpider 저장소 (490080f) | https://github.com/Hiwonder/ROSpider/tree/490080f9bb03e702ba87c843c730c6866877cc17 |
| ROSpider 사용 설명서 | https://wiki.hiwonder.com/projects/ROSpider/en/jetson-orin-nano-version/docs/1_ROSpider_User_Manual.html |
| ROSpider 보행 강의 (IMU 칩 언급) | https://wiki.hiwonder.com/projects/ROSpider/en/jetson-orin-nano-version/docs/2_Motion_Control_Course.html |
| ROSpider 음성 강의 | https://wiki.hiwonder.com/projects/ROSpider/en/jetson-orin-nano-version/docs/9_Voice_Control_Course.html |
| Aurora930 Pro 소개 | https://wiki.hiwonder.com/projects/Aurora930-Pro/en/latest/docs/1.Introduction_to_Depth_Camera.html |
| Aurora930 Pro ROS 설정 | https://wiki.hiwonder.com/projects/Aurora930-Pro/en/latest/docs/2.Configuration_and_Usage_in_ROS.html |
| deptrum-ros-driver-aurora930 v0.2.11 [3p] | https://github.com/HUAT-IAE-OriginCar/OriginCar_X5/tree/HEAD/src/deptrum-ros-driver-aurora930-0.2.11 |
| RRC 보드 프로그램 분석 (버스 서보 프로토콜) | https://wiki.hiwonder.com/projects/ROS-Robot-Control-Board/en/latest/docs/3_RosRobot_Controller_Program_Analysis.html |
| 버스 서보 프로토콜 PDF [3p] | https://engineering.purdue.edu/477grp4/Team/journal/img%20-%20Juho/week6/Bus%20Servo%20Protocol.pdf |
| HX-35H [idx] | https://www.hiwonder.com/products/hx-35h |
| HTS-20H [idx] | https://www.hiwonder.com/products/hts-20h |
| HX-12H [idx] | https://www.hiwonder.com/products/hx-12h |
| RRC 보드 하드웨어 강의 (MPU6050으로 적음) | https://wiki.hiwonder.com/projects/ROS-Robot-Control-Board/en/latest/docs/1_Controller_Hardware_Course.html |
| RRC Lite 펌웨어 [3p] (QMI8658 설정, 배터리 측정) | https://github.com/OPEN-SOURCE-UPIITA/C-ROS/tree/HEAD/AutoModelCar/stm/RosRobotControllerLite_ros_250811 |
| QMI8658C 데이터시트 Rev A | https://www.qstcorp.com/upload/pdf/202210/13-52-27%20QMI8658C%20Datasheet%20Rev%20A%20(1).pdf |
| QMI8658C 데이터시트 Rev 0.6 | https://files.waveshare.com/upload/5/5f/QMI8658C.pdf |
| JetRover 음성 강의 (마이크 하드웨어 사양) | https://wiki.hiwonder.com/projects/JetRover/en/jetson-orin-nano/docs/9.Voice_Control_Course.html |
| ROSpider 판매 페이지 [idx] | https://www.hiwonder.com/products/rospider |

## 자료끼리 다른 것

- **IMU 칩:** ROSpider 보행 강의와 RRC Lite 펌웨어는 QMI8658, RRC 보드 문서는 MPU6050.
- **라이다:** 공식 설명서는 LD19, 한 판매 페이지는 STL-19P.
- **카메라 조도:** 로봇 설명서 3~6000 lux, 카메라 문서 3~80000 lux.
- **가속도 잡음 밀도:** QMI8658C 데이터시트 판에 따라 100, 150, 200 µg/√Hz.
- **어느 관절에 어느 서보인지:** 공개 자료에 없음. 다리 18개가 HX-35H라는 것은 판매 문구("35KG 서보 18개")에서 온 추정.
