"""python -m vslam_preflight check --yaml orb.yaml --bag BAG   |   python -m vslam_preflight lost-log LOGFILE"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from .core import check_blur_exposure, check_distortion, check_timing, check_depth, check_features, check_orb, check_intrinsics, load_orb_yaml, max_gap, parse_lost_log


def _image_array(msg):
    enc = msg.encoding.upper()
    dt = {'16UC1': np.uint16, '32FC1': np.float32, 'MONO8': np.uint8, 'RGB8': np.uint8, 'BGR8': np.uint8}.get(enc)
    if dt is None:
        return None
    a = np.frombuffer(bytes(msg.data), dt)
    ch = 3 if enc in ('RGB8', 'BGR8') else 1
    return a.reshape(msg.height, msg.width, ch) if ch == 3 else a.reshape(msg.height, msg.width)


def _thin(frames, stride, seen, item, keep=8):
    """Keep about `keep` frames spread over the whole bag: every `stride`-th, doubling the stride when full."""
    if seen % stride == 0:
        frames.append(item)
        if len(frames) > keep:
            del frames[1::2]
            stride *= 2
    return stride


def read_bag(path):
    """First CameraInfo, first depth image, first colour image, map->odom stamps, up to 8 colour frames spread over
    the bag, and header stamps of colour and depth images from a rosbag2."""
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import CameraInfo, Image
    from tf2_msgs.msg import TFMessage
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=path, storage_id=''), rosbag2_py.ConverterOptions('', ''))
    types = {t.name: t.type for t in r.get_all_topics_and_types()}
    info = depth = rgb = None
    mo, frames, rgb_t, depth_t, stride, nrgb = [], [], [], [], 1, 0
    while r.has_next():
        tp, d, ns = r.read_next()
        ty = types.get(tp)
        if ty == 'sensor_msgs/msg/CameraInfo' and info is None:
            info = deserialize_message(d, CameraInfo)
        elif ty == 'sensor_msgs/msg/Image':
            m = deserialize_message(d, Image)
            stamp = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            if m.encoding.upper() in ('16UC1', '32FC1'):
                depth = depth or m
                depth_t.append(stamp)
            else:
                rgb = rgb or m
                rgb_t.append(stamp)
                stride = _thin(frames, stride, nrgb, m)
                nrgb += 1
        elif tp == '/tf':
            if any(t.header.frame_id == 'map' and t.child_frame_id == 'odom' for t in deserialize_message(d, TFMessage).transforms):
                mo.append(ns / 1e9)
    return info, depth, rgb, mo, frames, rgb_t, depth_t


def cmd_check(a):
    cfg = load_orb_yaml(a.yaml)
    info, depth, rgb, mo, frames, rgb_t, depth_t = read_bag(a.bag)
    findings = []
    if info is None:
        findings.append(('ERROR', 'NO_CAMERA_INFO', 'no sensor_msgs/CameraInfo in the bag'))
    else:
        k = info.k
        findings += check_intrinsics(cfg, dict(width=info.width, height=info.height, fx=k[0], fy=k[4], cx=k[2], cy=k[5]))
        findings += check_distortion(cfg, info.d)
    if depth is not None:
        findings += check_depth(cfg, depth.encoding, _image_array(depth))
    else:
        findings.append(('WARN', 'NO_DEPTH', 'no 16UC1/32FC1 image in the bag; depth units not checked'))
    counts, worst, orb_counts, orb_findings = [], None, [], []
    for fr in (frames or ([rgb] if rgb is not None else [])):
        arr = _image_array(fr)
        if arr is None:
            continue
        gray = arr.mean(axis=2) if arr.ndim == 3 else arr
        n, f = check_features(gray, cfg)
        counts.append(n)
        if a.orb:
            on, of = check_orb(gray, cfg)
            orb_counts.append(on)
            orb_findings += of
        if worst is None or n < worst[0]:
            worst = (n, f, gray)
    if worst is not None:
        findings += worst[1]                                  # findings come from the frame with the fewest corners
        findings += check_blur_exposure(worst[2])[1]
        if a.orb:
            if orb_counts and orb_counts[0] is None:
                findings.append(('WARN', 'NO_OPENCV', '--orb needs OpenCV (pip install opencv-python-headless); not compared'))
            else:
                findings += orb_findings[:1]                  # one finding is enough; the line below has every frame
                if not a.json and orb_counts:
                    print(f'OpenCV ORB keypoints over {len(orb_counts)} frame(s): min {min(orb_counts)}, max {max(orb_counts)}')
        if not a.json:
            print(f'FAST corners over {len(counts)} colour frame(s): min {min(counts)}, median {int(np.median(counts))}, max {max(counts)}')
    if rgb_t:
        stats, tf = check_timing(rgb_t, depth_t)
        findings += tf
        if stats and not a.json:
            print(f"colour frames: {stats['rate_hz']:.1f} Hz, longest gap {stats['longest_gap_s']:.2f} s"
                  + (f", colour-to-depth offset {stats['rgb_depth_offset_s'] * 1000:.0f} ms" if 'rgb_depth_offset_s' in stats else ''))
    if mo:
        gap = max_gap(mo)
        if not a.json:
            print(f'map->odom updates: {len(mo)}, longest gap {gap:.2f} s')
        if gap > a.max_gap:
            findings.append(('ERROR', 'MAP_ODOM_GAP', f'map->odom stopped for {gap:.1f} s (> {a.max_gap:g} s): tracker lost or stalled'))
    return _report(findings, a.json)


def cmd_lost(a):
    r = parse_lost_log(open(a.log, errors='replace').read())
    print(f"'Tracking LOST' lines: {r['lost']}   'stopped publishing map->odom' lines: {r['map_odom_stopped']}   "
          f"longest consecutive LOST run: {r['longest_lost_run']}   first/last line: {r['first_line']}/{r['last_line']}")
    if a.plot:
        from .core import plot_lost
        plot_lost(open(a.log, errors='replace').read(), a.plot)
    bad = r['lost'] > a.max_lost or r['map_odom_stopped'] > a.max_lost
    print('FAIL: tracking was lost' if bad else 'OK: no significant tracking loss')
    return 1 if bad else 0


def json_report(findings):
    """--json object: the old {findings: [{level, code, message}]} plus the shared doctor schema
    (ros2-doctor-tools/docs/json_schema.md); each finding keeps `level` and gains `severity` and `evidence`."""
    from . import _doctor_json as dj
    shared = dj.envelope('vslam_preflight', dj.pkg_version('vslam_preflight'), findings)
    for old, new in zip(findings, shared['findings']):
        new['level'] = old[0]
    return shared


def _report(findings, as_json=False):
    if as_json:
        print(json.dumps(json_report(findings)))
        return 1 if any(f[0] == 'ERROR' for f in findings) else 0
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
    c.add_argument('--orb', action='store_true', help='also count keypoints with OpenCV ORB (optional dependency) and compare with the FAST count')
    c.add_argument('--json', action='store_true', help='print findings as one JSON line')
    l = sub.add_parser('lost-log', help='count tracking-loss lines in a launch or ORB log')
    l.add_argument('log')
    l.add_argument('--plot', metavar='PNG', help='draw cumulative loss events along the log (needs matplotlib)')
    l.add_argument('--max-lost', type=int, default=5, help='more than this many lines = FAIL')
    a = ap.parse_args(argv)
    return cmd_check(a) if a.cmd == 'check' else cmd_lost(a)


if __name__ == '__main__':
    sys.exit(main())
