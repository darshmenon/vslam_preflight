"""python -m vslam_preflight check --yaml orb.yaml --bag BAG   |   python -m vslam_preflight lost-log LOGFILE"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from .core import (PROFILES, check_baseline, check_blur_exposure, check_color_encoding, check_depth, check_distortion,
                   check_distortion_model, check_features, check_imu, check_intrinsics, check_orb, check_rate_jitter,
                   check_rectified, check_stereo_sync, check_timing, count_corners, explain_loss, load_orb_yaml, loss_windows,
                   max_gap, parse_lost_log)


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


def read_bag(path, extras=None):
    """First CameraInfo, first depth image, first colour image, map->odom stamps, up to 8 colour frames spread over
    the bag, and header stamps of colour and depth images from a rosbag2."""
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import CameraInfo, Image, Imu
    from tf2_msgs.msg import TFMessage
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=path, storage_id=''), rosbag2_py.ConverterOptions('', ''))
    types = {t.name: t.type for t in r.get_all_topics_and_types()}
    info = depth = rgb = None
    mo, frames, rgb_t, depth_t, stride, nrgb = [], [], [], [], 1, 0
    ex = extras if extras is not None else {}
    want_metrics = bool(ex.get('want_metrics'))
    ex.update(right_info=None, right_t=[], imu_t=[], color_encoding=None, metrics=[])
    while r.has_next():
        tp, d, ns = r.read_next()
        ty = types.get(tp)
        if ty == 'sensor_msgs/msg/CameraInfo':
            if 'right' in tp.lower():
                ex['right_info'] = ex['right_info'] or deserialize_message(d, CameraInfo)
            elif info is None:
                info = deserialize_message(d, CameraInfo)
        elif ty == 'sensor_msgs/msg/Imu':
            m = deserialize_message(d, Imu)
            ex['imu_t'].append(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9)
        elif ty == 'sensor_msgs/msg/Image':
            m = deserialize_message(d, Image)
            stamp = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            if 'right' in tp.lower() and m.encoding.upper() not in ('16UC1', '32FC1'):
                ex['right_t'].append(stamp)
            elif m.encoding.upper() in ('16UC1', '32FC1'):
                depth = depth or m
                depth_t.append(stamp)
            else:
                rgb = rgb or m
                ex['color_encoding'] = ex['color_encoding'] or m.encoding
                rgb_t.append(stamp)
                if want_metrics and len(rgb_t) % 3 == 1:          # every 3rd frame, half size
                    arr = _image_array(m)
                    if arr is not None:
                        g = (arr.mean(axis=2) if arr.ndim == 3 else arr.astype(float))[::2, ::2]
                        lap = g[1:-1, :-2] + g[1:-1, 2:] + g[:-2, 1:-1] + g[2:, 1:-1] - 4 * g[1:-1, 1:-1]
                        ex['metrics'].append((stamp, count_corners(g) * 4, float(lap.var()), float(g.mean())))
                stride = _thin(frames, stride, nrgb, m)
                nrgb += 1
        elif tp == '/tf':
            if any(t.header.frame_id == 'map' and t.child_frame_id == 'odom' for t in deserialize_message(d, TFMessage).transforms):
                mo.append(ns / 1e9)
    return info, depth, rgb, mo, frames, rgb_t, depth_t


def cmd_check(a):
    cfg = load_orb_yaml(a.yaml) if a.yaml else {}      # no settings file: only the checks that need none run
    ex = {}
    info, depth, rgb, mo, frames, rgb_t, depth_t = read_bag(a.bag, ex)
    findings = []
    prof = a.profile
    stats_out = {}
    if info is None:
        findings.append(('ERROR' if a.yaml else 'WARN', 'NO_CAMERA_INFO', 'no sensor_msgs/CameraInfo in the bag'))
    else:
        k = info.k
        if a.yaml:
            findings += check_intrinsics(cfg, dict(width=info.width, height=info.height, fx=k[0], fy=k[4], cx=k[2], cy=k[5]))
            findings += check_distortion(cfg, info.d)
        findings += check_distortion_model(cfg, info.distortion_model, info.d)
    if depth is not None and a.yaml:
        findings += check_depth(cfg, depth.encoding, _image_array(depth))
    elif depth is None:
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
        stats_out['FAST corners (min / median / max)'] = f'{min(counts)} / {int(np.median(counts))} / {max(counts)}'
    if ex['color_encoding']:
        findings += check_color_encoding(ex['color_encoding'], prof)
    if rgb_t:
        js, jf = check_rate_jitter(rgb_t, prof)
        findings += jf
        stats, tf = check_timing(rgb_t, depth_t)
        findings += tf
        if stats:
            stats_out['colour frame rate'] = f"{stats['rate_hz']:.1f} Hz"
            stats_out['longest colour gap'] = f"{stats['longest_gap_s']:.2f} s"
        if stats and 'rgb_depth_offset_s' in stats:
            stats_out['colour-to-depth offset'] = f"{stats['rgb_depth_offset_s'] * 1000:.0f} ms"
        if stats and not a.json:
            print(f"colour frames: {stats['rate_hz']:.1f} Hz, longest gap {stats['longest_gap_s']:.2f} s"
                  + (f", colour-to-depth offset {stats['rgb_depth_offset_s'] * 1000:.0f} ms" if 'rgb_depth_offset_s' in stats else ''))
    if ex['right_info'] is not None:
        if a.yaml:
            findings += check_baseline(cfg, ex['right_info'].p)
        findings += check_rectified(ex['right_info'].r)
    if ex['right_t'] and rgb_t:
        st, sf = check_stereo_sync(rgb_t, ex['right_t'], prof)
        findings += sf
        if st and not a.json:
            print(f"stereo left-right offset {st['stereo_offset_s'] * 1000:.1f} ms")
        if st:
            stats_out['stereo left-right offset'] = f"{st['stereo_offset_s'] * 1000:.1f} ms"
    if ex['imu_t']:
        st, imf = check_imu(ex['imu_t'], float(cfg['IMU.Frequency']) if 'IMU.Frequency' in cfg else None)
        findings += imf
        if st and not a.json:
            print(f"IMU: {st['imu_rate_hz']:.0f} Hz, longest gap {st['imu_longest_gap_s'] * 1000:.0f} ms")
        if st:
            stats_out['IMU rate'] = f"{st['imu_rate_hz']:.0f} Hz"
    if mo:
        gap = max_gap(mo)
        if not a.json:
            print(f'map->odom updates: {len(mo)}, longest gap {gap:.2f} s')
        if gap > a.max_gap:
            findings.append(('ERROR', 'MAP_ODOM_GAP', f'map->odom stopped for {gap:.1f} s (> {a.max_gap:g} s): tracker lost or stalled'))
    if a.html:
        from .report import render
        open(a.html, 'w').write(render(findings, stats_out, source=f'{a.yaml or "no settings file"} against {a.bag} (profile {prof})'))
        if not a.json:
            print(f'report written to {a.html}')
    return _report(findings, a.json)


def cmd_explain(a):
    """For every map->odom silence in the bag, say what the camera frames looked like just before it."""
    ex = {'want_metrics': True}
    _, _, _, mo, _, rgb_t, _ = read_bag(a.bag, ex)
    wins = loss_windows(mo, a.min_gap) if mo else []
    findings = []
    for i, w in enumerate(wins, 1):
        code, msg = explain_loss(w, ex['metrics'], rgb_t)
        findings.append(('WARN', code, f'loss {i} at t={w[0]:.1f} s for {w[1] - w[0]:.1f} s: {msg}'))
    if not mo:
        findings.append(('WARN', 'NO_MAP_ODOM', 'no map->odom in the bag, so no losses can be found'))
    stats = {'map->odom silences found': len(wins), 'frames sampled': len(ex['metrics'])}
    if a.html:
        from .report import render
        open(a.html, 'w').write(render(findings, stats, title='Why tracking was lost', source=a.bag))
        print(f'report written to {a.html}')
    for lvl, code, msg in findings:
        print(f'{lvl:<5} {code}: {msg}')
    if not wins and mo:
        print('OK: map->odom never stopped for longer than --min-gap')
    return 1 if wins else 0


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
    c.add_argument('--yaml', help='ORB-SLAM3 settings file; without it only the checks that need no settings run')
    c.add_argument('--bag', required=True, help='rosbag2 with CameraInfo, a depth Image, a colour Image (and /tf)')
    c.add_argument('--max-gap', type=float, default=2.0, help='longest allowed map->odom gap (s)')
    c.add_argument('--orb', action='store_true', help='also count keypoints with OpenCV ORB (optional dependency) and compare with the FAST count')
    c.add_argument('--profile', choices=sorted(PROFILES), default='orbslam3', help='backend whose input rules apply (default orbslam3)')
    c.add_argument('--html', metavar='FILE', help='also write a standalone HTML report with plain-language fixes')
    c.add_argument('--json', action='store_true', help='print findings as one JSON line')
    l = sub.add_parser('lost-log', help='count tracking-loss lines in a launch or ORB log')
    l.add_argument('log')
    l.add_argument('--plot', metavar='PNG', help='draw cumulative loss events along the log (needs matplotlib)')
    l.add_argument('--max-lost', type=int, default=5, help='more than this many lines = FAIL')
    x = sub.add_parser('explain', help='for each tracking loss in a bag (map->odom silence), name the likely input-side cause')
    x.add_argument('--bag', required=True)
    x.add_argument('--min-gap', type=float, default=1.0, help='a map->odom silence longer than this (s) counts as a loss')
    x.add_argument('--html', metavar='FILE', help='write the timeline as a standalone HTML report')
    a = ap.parse_args(argv)
    return {'check': cmd_check, 'lost-log': cmd_lost, 'explain': cmd_explain}[a.cmd](a)


if __name__ == '__main__':
    sys.exit(main())
