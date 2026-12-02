"""python -m vslam_preflight check --yaml orb.yaml --bag BAG   |   python -m vslam_preflight lost-log LOGFILE"""
from __future__ import annotations

import argparse
import sys

import numpy as np

from .core import check_depth, check_features, check_intrinsics, load_orb_yaml, max_gap, parse_lost_log


def _image_array(msg):
    enc = msg.encoding.upper()
    dt = {'16UC1': np.uint16, '32FC1': np.float32, 'MONO8': np.uint8, 'RGB8': np.uint8, 'BGR8': np.uint8}.get(enc)
    if dt is None:
        return None
    a = np.frombuffer(bytes(msg.data), dt)
    ch = 3 if enc in ('RGB8', 'BGR8') else 1
    return a.reshape(msg.height, msg.width, ch) if ch == 3 else a.reshape(msg.height, msg.width)


def read_bag(path):
    """First CameraInfo, first depth image, first colour image, and map->odom stamps from a rosbag2."""
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import CameraInfo, Image
    from tf2_msgs.msg import TFMessage
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=path, storage_id=''), rosbag2_py.ConverterOptions('', ''))
    types = {t.name: t.type for t in r.get_all_topics_and_types()}
    info = depth = rgb = None
    mo = []
    while r.has_next():
        tp, d, ns = r.read_next()
        ty = types.get(tp)
        if ty == 'sensor_msgs/msg/CameraInfo' and info is None:
            info = deserialize_message(d, CameraInfo)
        elif ty == 'sensor_msgs/msg/Image':
            m = deserialize_message(d, Image)
            if m.encoding.upper() in ('16UC1', '32FC1'):
                depth = depth or m
            elif rgb is None:
                rgb = m
        elif tp == '/tf':
            if any(t.header.frame_id == 'map' and t.child_frame_id == 'odom' for t in deserialize_message(d, TFMessage).transforms):
                mo.append(ns / 1e9)
    return info, depth, rgb, mo


def cmd_check(a):
    cfg = load_orb_yaml(a.yaml)
    info, depth, rgb, mo = read_bag(a.bag)
    findings = []
    if info is None:
        findings.append(('ERROR', 'NO_CAMERA_INFO', 'no sensor_msgs/CameraInfo in the bag'))
    else:
        k = info.k
        findings += check_intrinsics(cfg, dict(width=info.width, height=info.height, fx=k[0], fy=k[4], cx=k[2], cy=k[5]))
    if depth is not None:
        findings += check_depth(cfg, depth.encoding, _image_array(depth))
    else:
        findings.append(('WARN', 'NO_DEPTH', 'no 16UC1/32FC1 image in the bag; depth units not checked'))
    if rgb is not None:
        arr = _image_array(rgb)
        if arr is not None:
            gray = arr.mean(axis=2) if arr.ndim == 3 else arr
            n, f = check_features(gray, cfg)
            findings += f
            print(f'FAST corners in the first colour image: {n}')
    if mo:
        gap = max_gap(mo)
        print(f'map->odom updates: {len(mo)}, longest gap {gap:.2f} s')
        if gap > a.max_gap:
            findings.append(('ERROR', 'MAP_ODOM_GAP', f'map->odom stopped for {gap:.1f} s (> {a.max_gap:g} s): tracker lost or stalled'))
    return _report(findings)


def cmd_lost(a):
    r = parse_lost_log(open(a.log, errors='replace').read())
    print(f"'Tracking LOST' lines: {r['lost']}   'stopped publishing map->odom' lines: {r['map_odom_stopped']}   "
          f"longest consecutive LOST run: {r['longest_lost_run']}   first/last line: {r['first_line']}/{r['last_line']}")
    bad = r['lost'] > a.max_lost or r['map_odom_stopped'] > a.max_lost
    print('FAIL: tracking was lost' if bad else 'OK: no significant tracking loss')
    return 1 if bad else 0


def _report(findings):
    for lvl, code, msg in findings:
        print(f'{lvl:<5} {code}: {msg}')
    if not findings:
        print('OK: intrinsics, depth units and texture look consistent')
    return 1 if any(f[0] == 'ERROR' for f in findings) else 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog='vslam_preflight', description=__doc__)
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('check', help='settings yaml vs the camera in a recorded bag')
    c.add_argument('--yaml', required=True)
    c.add_argument('--bag', required=True, help='rosbag2 with CameraInfo, a depth Image, a colour Image (and /tf)')
    c.add_argument('--max-gap', type=float, default=2.0, help='longest allowed map->odom gap (s)')
    l = sub.add_parser('lost-log', help='count tracking-loss lines in a launch or ORB log')
    l.add_argument('log')
    l.add_argument('--max-lost', type=int, default=5, help='more than this many lines = FAIL')
    a = ap.parse_args(argv)
    return cmd_check(a) if a.cmd == 'check' else cmd_lost(a)


if __name__ == '__main__':
    sys.exit(main())
