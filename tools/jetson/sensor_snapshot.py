#!/usr/bin/env python3
"""공식 스택이 내는 센서 토픽을 듣기만 하고 통계를 JSON으로 낸다. 젯슨에서 실행한다.

구독만 한다. 토픽 발행, 서비스 호출, 파라미터 변경을 하지 않는다. 젯슨에 파일을 남기지 않는다.
재는 것: 토픽별 주기·흔들림·지연·frame_id, IMU 편향과 잡음, 라이다 점 수와 거리 잡음,
깊이 해상도·시야각·유효 비율, 배터리, 관절 이름, 서보 상태 토픽, TF 나무.

PC에서 실행 (인자는 듣는 시간[초]):
    ssh ubuntu@192.168.55.1 'source /opt/ros/humble/setup.bash; \
        source ~/third_party/third_party_ws/install/setup.bash; \
        source ~/ros2_ws/install/setup.bash; export ROS_DOMAIN_ID=10; \
        timeout 120 python3 - 30' < tools/jetson/sensor_snapshot.py > snapshot.json
"""
import json
import math
import sys
import time

import numpy as np
import rclpy
from rclpy.qos import (DurabilityPolicy, HistoryPolicy, QoSProfile,
                       ReliabilityPolicy)
from rosidl_runtime_py.utilities import get_message

DURATION_S = float(sys.argv[1]) if len(sys.argv) > 1 else 30.0
SKIP_TYPES = ('rcl_interfaces/', 'rosbridge_msgs/')
RATE_ONLY = ('/depth_cam/points2', '/depth_cam/ir/image', '/robot_description')
MAX_KEEP = 20000

SENSOR_QOS = QoSProfile(depth=50, history=HistoryPolicy.KEEP_LAST,
                        reliability=ReliabilityPolicy.BEST_EFFORT)
LATCHED_QOS = QoSProfile(depth=50, history=HistoryPolicy.KEEP_LAST,
                         reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.TRANSIENT_LOCAL)


class Topic:
    def __init__(self, name, type_name):
        self.name = name
        self.type_name = type_name
        self.recv = []
        self.delay = []
        self.frame_ids = set()
        self.data = []
        self.scan_geom = []
        self.last = None

    def summary(self):
        out = {'type': self.type_name, 'count': len(self.recv)}
        if len(self.recv) >= 3:
            dt = np.diff(np.array(self.recv))
            out.update(
                rate_hz=round(1.0 / float(dt.mean()), 3),
                period_ms_mean=round(float(dt.mean()) * 1e3, 3),
                period_ms_std=round(float(dt.std()) * 1e3, 3),
                period_ms_min=round(float(dt.min()) * 1e3, 3),
                period_ms_max=round(float(dt.max()) * 1e3, 3),
            )
        if self.delay:
            d = np.array(self.delay) * 1e3
            out.update(delay_ms_mean=round(float(d.mean()), 3),
                       delay_ms_std=round(float(d.std()), 3),
                       delay_ms_min=round(float(d.min()), 3),
                       delay_ms_max=round(float(d.max()), 3))
        if self.frame_ids:
            out['frame_id'] = sorted(self.frame_ids)
        return out


def stats(a):
    a = np.asarray(a, dtype=float)
    return {'mean': [round(float(v), 6) for v in a.mean(axis=0)],
            'std': [round(float(v), 6) for v in a.std(axis=0)]}


def runs(idx):
    """정렬된 정수 목록을 [시작, 끝] 구간 목록으로 줄인다."""
    out = []
    for v in idx:
        v = int(v)
        if out and v == out[-1][1] + 1:
            out[-1][1] = v
        else:
            out.append([v, v])
    return out


def imu_summary(t):
    if not t.data:
        return {}
    a = np.array(t.data)
    gyro, acc, quat = a[:, 0:3], a[:, 3:6], a[:, 6:10]
    g = acc.mean(axis=0)
    norm = float(np.linalg.norm(g))
    out = {'gyro_rad_s': stats(gyro), 'accel_m_s2': stats(acc),
           'accel_norm': round(norm, 5),
           'gravity_unit': [round(float(v), 5) for v in g / norm] if norm else None,
           'tilt_from_z_deg': round(math.degrees(math.acos(
               max(-1.0, min(1.0, float(g[2]) / norm)))), 3) if norm else None,
           'quat_xyzw_mean': [round(float(v), 5) for v in quat.mean(axis=0)]}
    m = t.last
    out['cov_gyro_diag'] = [m.angular_velocity_covariance[i] for i in (0, 4, 8)]
    out['cov_accel_diag'] = [m.linear_acceleration_covariance[i] for i in (0, 4, 8)]
    out['cov_orient_diag'] = [m.orientation_covariance[i] for i in (0, 4, 8)]
    return out


def scan_summary(t):
    if not t.data:
        return {}
    m = t.last
    n = [len(r) for r in t.data]
    out = {'points_per_scan_mean': round(float(np.mean(n)), 2),
           'points_per_scan_min': int(min(n)), 'points_per_scan_max': int(max(n)),
           'angle_min': round(m.angle_min, 5), 'angle_max': round(m.angle_max, 5),
           'angle_increment': round(m.angle_increment, 6),
           'time_increment': m.time_increment, 'scan_time': m.scan_time,
           'range_min': m.range_min, 'range_max': m.range_max,
           'has_intensities': len(m.intensities) > 0}
    valid = [float(np.mean(np.isfinite(r) & (r > m.range_min) & (r < m.range_max)))
             for r in t.data]
    out['valid_ratio_mean'] = round(float(np.mean(valid)), 4)
    # 스캔마다 점 수가 달라 빔 번호로는 못 묶는다. 1도 칸으로 묶어 칸별 거리의 스캔 간 표준편차를 본다.
    bins = np.full((len(t.data), 360), np.nan)
    for k, (r, (a0, da)) in enumerate(zip(t.data, t.scan_geom)):
        r = r.astype(float)
        good = np.isfinite(r) & (r > m.range_min) & (r < m.range_max)
        deg = (np.degrees(a0 + np.arange(len(r)) * da) % 360).astype(int)
        total = np.bincount(deg[good], weights=r[good], minlength=360)
        count = np.bincount(deg[good], minlength=360)
        with np.errstate(all='ignore'):
            bins[k] = np.where(count > 0, total / count, np.nan)
    ok = np.sum(~np.isnan(bins), axis=0) >= 0.8 * len(bins)
    out['deg_bins_valid'] = int(ok.sum())
    out['deg_bins_valid_ranges'] = runs(np.flatnonzero(ok))
    if ok.any():
        with np.errstate(all='ignore'):
            sd = np.nanstd(bins[:, ok], axis=0)
            mean = np.nanmean(bins[:, ok], axis=0)
        out['bin_range_std_mm_median'] = round(float(np.median(sd)) * 1e3, 2)
        out['bin_range_std_mm_p90'] = round(float(np.percentile(sd, 90)) * 1e3, 2)
        out['range_m_min'] = round(float(mean.min()), 3)
        out['range_m_median'] = round(float(np.median(mean)), 3)
        out['range_m_max'] = round(float(mean.max()), 3)
        out['nearest_angle_deg'] = int(np.flatnonzero(ok)[int(np.argmin(mean))])
        out['range_m_by_deg'] = {int(d): round(float(v), 3)
                                 for d, v in zip(np.flatnonzero(ok), mean)}
    return out


def image_summary(t):
    m = t.last
    if m is None:
        return {}
    out = {'width': m.width, 'height': m.height, 'encoding': m.encoding,
           'step': m.step, 'is_bigendian': m.is_bigendian}
    dtype = {'16UC1': np.uint16, 'mono16': np.uint16, '32FC1': np.float32}.get(m.encoding)
    if dtype is not None and t.data:
        scale = 1e-3 if dtype is np.uint16 else 1.0
        frames = np.array(t.data, dtype=float) * scale
        frames[frames <= 0] = np.nan
        out['frames_used'] = len(frames)
        out['valid_ratio'] = round(float(np.mean(~np.isnan(frames))), 4)
        with np.errstate(all='ignore'):
            out['depth_m_min'] = round(float(np.nanmin(frames)), 4)
            out['depth_m_p1'] = round(float(np.nanpercentile(frames, 1)), 4)
            out['depth_m_median'] = round(float(np.nanmedian(frames)), 4)
            out['depth_m_max'] = round(float(np.nanmax(frames)), 4)
            ok = np.sum(~np.isnan(frames), axis=0) >= 0.8 * len(frames)
            sd = np.nanstd(frames, axis=0)[ok]
        if sd.size:
            out['pixel_std_mm_median'] = round(float(np.median(sd)) * 1e3, 3)
            out['pixel_std_mm_p90'] = round(float(np.percentile(sd, 90)) * 1e3, 3)
    return out


def camera_info_summary(t):
    m = t.last
    if m is None:
        return {}
    fx, fy, cx, cy = m.k[0], m.k[4], m.k[2], m.k[5]
    out = {'width': m.width, 'height': m.height, 'fx': fx, 'fy': fy, 'cx': cx, 'cy': cy,
           'distortion_model': m.distortion_model, 'd': list(m.d),
           'p': list(m.p)}
    if fx > 0 and fy > 0:
        out['hfov_deg'] = round(math.degrees(2 * math.atan(m.width / (2 * fx))), 2)
        out['vfov_deg'] = round(math.degrees(2 * math.atan(m.height / (2 * fy))), 2)
    return out


def main():
    rclpy.init()
    node = rclpy.create_node('rsp_sensor_snapshot')
    time.sleep(2.0)
    topics = {}
    tf_edges = {}
    publishers = {}

    def make_cb(t):
        def cb(msg):
            now = node.get_clock().now().nanoseconds * 1e-9
            if len(t.recv) < MAX_KEEP:
                t.recv.append(now)
            if isinstance(msg, bytes):
                return
            t.last = msg
            hdr = getattr(msg, 'header', None)
            if hdr is not None:
                stamp = hdr.stamp.sec + hdr.stamp.nanosec * 1e-9
                if stamp > 0 and len(t.delay) < MAX_KEEP:
                    t.delay.append(now - stamp)
                t.frame_ids.add(hdr.frame_id)
            kind = t.type_name
            if kind == 'sensor_msgs/msg/Imu' and len(t.data) < MAX_KEEP:
                w, a, q = msg.angular_velocity, msg.linear_acceleration, msg.orientation
                t.data.append((w.x, w.y, w.z, a.x, a.y, a.z, q.x, q.y, q.z, q.w))
            elif kind == 'sensor_msgs/msg/LaserScan' and len(t.data) < 400:
                t.data.append(np.array(msg.ranges, dtype=np.float32))
                t.scan_geom.append((msg.angle_min, msg.angle_increment))
            elif kind == 'sensor_msgs/msg/Image' and len(t.data) < 40:
                dtype = {'16UC1': np.uint16, 'mono16': np.uint16,
                         '32FC1': np.float32}.get(msg.encoding)
                if dtype is not None:
                    t.data.append(np.frombuffer(bytes(msg.data), dtype=dtype).reshape(
                        msg.height, msg.width).copy())
            elif kind == 'tf2_msgs/msg/TFMessage':
                for tr in msg.transforms:
                    p, r = tr.transform.translation, tr.transform.rotation
                    tf_edges[(tr.header.frame_id, tr.child_frame_id)] = {
                        'static': t.name == '/tf_static',
                        'xyz': [round(p.x, 5), round(p.y, 5), round(p.z, 5)],
                        'quat_xyzw': [round(r.x, 5), round(r.y, 5), round(r.z, 5), round(r.w, 5)]}
            elif kind in ('std_msgs/msg/UInt16', 'std_msgs/msg/Int32',
                          'std_msgs/msg/Bool', 'std_msgs/msg/String'):
                if len(t.data) < 2000:
                    t.data.append(msg.data)
        return cb

    for name, types in sorted(node.get_topic_names_and_types()):
        type_name = types[0]
        infos = node.get_publishers_info_by_topic(name)
        publishers[name] = sorted({f'{i.node_namespace.rstrip("/")}/{i.node_name}' for i in infos})
        if type_name.startswith(SKIP_TYPES) or not infos:
            continue
        t = Topic(name, type_name)
        topics[name] = t
        raw = name in RATE_ONLY
        qos = LATCHED_QOS if name == '/tf_static' else SENSOR_QOS
        try:
            node.create_subscription(get_message(type_name), name, make_cb(t), qos, raw=raw)
        except Exception as exc:  # 메시지 형식을 못 찾으면 건너뛴다
            topics.pop(name)
            publishers[name].append(f'구독 실패: {exc}')

    end = time.monotonic() + DURATION_S
    while time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.05)

    result = {'duration_s': DURATION_S, 'wall_time_on_robot': time.time(),
              'publishers': publishers, 'topics': {}, 'tf': []}
    for name, t in topics.items():
        s = t.summary()
        kind = t.type_name
        if kind == 'sensor_msgs/msg/Imu':
            s['imu'] = imu_summary(t)
        elif kind == 'sensor_msgs/msg/LaserScan':
            s['scan'] = scan_summary(t)
        elif kind == 'sensor_msgs/msg/Image' and name not in RATE_ONLY:
            s['image'] = image_summary(t)
        elif kind == 'sensor_msgs/msg/CameraInfo':
            s['camera_info'] = camera_info_summary(t)
        elif kind == 'sensor_msgs/msg/JointState' and t.last is not None:
            m = t.last
            s['joint_state'] = {'names': list(m.name),
                                'position': [round(v, 5) for v in m.position],
                                'velocity_len': len(m.velocity), 'effort_len': len(m.effort)}
        elif t.data and kind == 'std_msgs/msg/UInt16':
            s['values'] = {'min': int(min(t.data)), 'max': int(max(t.data)),
                           'mean': round(float(np.mean(t.data)), 1)}
        elif t.data:
            s['values_seen'] = [str(v)[:80] for v in list(dict.fromkeys(t.data))[:10]]
        elif t.last is not None and kind not in ('tf2_msgs/msg/TFMessage',):
            s['last'] = str(t.last)[:1500]
        result['topics'][name] = s
    for (parent, child), v in sorted(tf_edges.items()):
        result['tf'].append({'parent': parent, 'child': child, **v})
    json.dump(result, sys.stdout, ensure_ascii=False, indent=1)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
