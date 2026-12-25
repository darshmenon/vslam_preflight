"""Pure checks for visual SLAM pre-flight and tracking-loss diagnosis (numpy + pyyaml only, no ROS)."""
from __future__ import annotations

import re

import numpy as np
import yaml


class _Loader(yaml.SafeLoader):
    pass


_Loader.add_constructor('tag:yaml.org,2002:opencv-matrix', lambda ld, node: ld.construct_mapping(node, deep=True))


def load_orb_yaml(path):
    """ORB-SLAM3 settings file (OpenCV YAML 1.0: a '%YAML:1.0' header, then key: value lines) -> dict."""
    text = open(path).read()
    text = re.sub(r'^%YAML:\S+\s*$', '', text, flags=re.M)
    text = re.sub(r'^---\s*$', '', text, flags=re.M)
    text = re.sub(r'^([A-Za-z0-9_.]+):(?=\S)', r'\1: ', text, flags=re.M)      # OpenCV writes 'key:value'
    cfg = yaml.load(text, Loader=_Loader) or {}
    return {str(k): v for k, v in cfg.items()}


def _yaml_intrinsics(cfg):
    g = lambda *ks: next((float(cfg[k]) for k in ks if k in cfg), None)  # noqa: E731
    return dict(fx=g('Camera.fx', 'Camera1.fx'), fy=g('Camera.fy', 'Camera1.fy'), cx=g('Camera.cx', 'Camera1.cx'),
                cy=g('Camera.cy', 'Camera1.cy'), width=g('Camera.width', 'Camera1.width'),
                height=g('Camera.height', 'Camera1.height'))


def check_intrinsics(cfg, cam, rel_tol=0.05, center_tol=0.02):
    """cfg: SLAM settings dict. cam: dict(width, height, fx, fy, cx, cy) from /camera_info (K = [fx 0 cx 0 fy cy 0 0 1]).
    Returns a list of (level, code, message). Empty list = consistent."""
    y = _yaml_intrinsics(cfg)
    out = []
    missing = [k for k, v in y.items() if v is None]
    if missing:
        out.append(('ERROR', 'YAML_MISSING', 'settings file has no ' + ', '.join(missing)))
        return out
    if (y['width'], y['height']) != (float(cam['width']), float(cam['height'])):
        out.append(('ERROR', 'SIZE_MISMATCH', f"yaml says {y['width']:.0f}x{y['height']:.0f} but the camera publishes "
                    f"{cam['width']}x{cam['height']}: intrinsics describe a different image (tracking will drift or be lost)"))
    for k in ('fx', 'fy'):
        if abs(y[k] - cam[k]) > rel_tol * abs(cam[k]):
            out.append(('ERROR', 'FOCAL_MISMATCH', f"{k}: yaml {y[k]:.1f} vs camera_info {cam[k]:.1f} "
                        f"({100 * abs(y[k] - cam[k]) / abs(cam[k]):.0f}% off)"))
    for k, dim in (('cx', 'width'), ('cy', 'height')):
        if abs(y[k] - cam[k]) > center_tol * float(cam[dim]):
            out.append(('WARN', 'CENTER_MISMATCH', f"{k}: yaml {y[k]:.1f} vs camera_info {cam[k]:.1f}"))
    if abs(y['fx'] - y['fy']) > rel_tol * y['fx']:
        out.append(('WARN', 'FX_NE_FY', f"fx {y['fx']:.1f} and fy {y['fy']:.1f} differ; square pixels are expected in simulation"))
    return out


def check_distortion(cfg, d, tol=0.02):
    """Compare yaml k1,k2,p1,p2,k3 (ORB-SLAM3 'Camera.k1' or 'Camera1.k1') with CameraInfo D (plumb_bob order k1 k2 t1 t2 k3).
    A missing yaml key counts as 0. Returns a list of (level, code, message)."""
    names = ('k1', 'k2', 'p1', 'p2', 'k3')
    y = [float(next((cfg[p + n] for p in ('Camera.', 'Camera1.') if p + n in cfg), 0.0)) for n in names]
    c = [float(v) for v in list(d)[:5]] + [0.0] * (5 - len(list(d)[:5]))
    bad = [f"{n}: yaml {a:.4f} vs camera_info {b:.4f}" for n, a, b in zip(names, y, c) if abs(a - b) > tol]
    return [('WARN', 'DISTORTION_MISMATCH', '; '.join(bad))] if bad else []


def check_depth(cfg, encoding, depth=None):
    """DepthMapFactor must turn the depth image into metres: 16UC1 is millimetres (factor 1000), 32FC1 is metres (1)."""
    factor = float(cfg.get('DepthMapFactor', 1.0))
    out = []
    enc = encoding.upper()
    if enc in ('16UC1', 'MONO16') and abs(factor - 1000.0) > 1e-6 and abs(factor - 1.0) > 1e-6 and abs(factor - 5000.0) > 1e-6:  # 5000 = TUM RGB-D
        out.append(('WARN', 'DEPTH_FACTOR_ODD', f'16UC1 depth normally needs DepthMapFactor 1000, yaml has {factor:g}'))
    elif enc in ('16UC1', 'MONO16') and abs(factor - 1.0) < 1e-6:
        out.append(('ERROR', 'DEPTH_FACTOR_UNITS', 'depth is 16UC1 (millimetres) but DepthMapFactor is 1: every depth is 1000x too far'))
    elif enc == '32FC1' and abs(factor - 1.0) > 1e-6:
        out.append(('ERROR', 'DEPTH_FACTOR_UNITS', f'depth is 32FC1 (metres) but DepthMapFactor is {factor:g}: depths are scaled wrong'))
    elif enc not in ('16UC1', 'MONO16', '32FC1'):
        out.append(('WARN', 'DEPTH_ENCODING', f'unknown depth encoding {encoding}'))
    if depth is not None:
        d = np.asarray(depth, float)
        d = d[np.isfinite(d) & (d > 0)]
        if d.size == 0:
            out.append(('ERROR', 'DEPTH_EMPTY', 'depth image has no valid pixels'))
        else:
            med = float(np.median(d)) / (factor if factor else 1.0)
            if not 0.2 <= med <= 20.0:
                out.append(('WARN', 'DEPTH_RANGE', f'median depth after DepthMapFactor is {med:.2f} m (expected 0.2-20 m)'))
    return out


_CIRCLE = [(0, 3), (1, 3), (2, 2), (3, 1), (3, 0), (3, -1), (2, -2), (1, -3),
           (0, -3), (-1, -3), (-2, -2), (-3, -1), (-3, 0), (-3, 1), (-2, 2), (-1, 3)]


def count_corners(gray, threshold=20, arc=9):
    """FAST-style corner count (no non-max suppression): pixels with `arc` contiguous circle pixels all brighter or all
    darker than the centre by `threshold`. gray: 2-D array."""
    g = np.asarray(gray, np.int16)
    h, w = g.shape
    if h < 8 or w < 8:
        return 0
    c = g[3:h - 3, 3:w - 3]
    ring = [g[3 + dy:h - 3 + dy, 3 + dx:w - 3 + dx] for dx, dy in _CIRCLE]
    corner = np.zeros(c.shape, bool)
    for sign in (1, -1):
        b = np.stack([(sign * (r - c)) > threshold for r in ring])      # (16,H,W)
        bb = np.concatenate([b, b[:arc - 1]])
        # any window of `arc` consecutive ring pixels all true
        win = np.zeros(c.shape, bool)
        for s in range(16):
            run = bb[s]
            for k in range(1, arc):
                run = run & bb[s + k]
            win |= run
        corner |= win
    return int(corner.sum())


def check_features(gray, cfg=None, threshold=None, min_corners=300):
    """Low-texture warning. Uses ORBextractor.iniThFAST from the settings as the FAST threshold when available."""
    th = threshold if threshold is not None else int((cfg or {}).get('ORBextractor.iniThFAST', 20))
    n = count_corners(gray, th)
    need = int((cfg or {}).get('ORBextractor.nFeatures', min_corners))
    if n < min(need, min_corners):
        return n, [('WARN', 'LOW_TEXTURE', f'{n} FAST corners at threshold {th} (< {min(need, min_corners)}): ORB-SLAM3 will lose '
                    'tracking on blank walls; add texture to the world or lower ORBextractor.iniThFAST/minThFAST')]
    return n, []


def orb_count(gray, cfg=None):
    """Keypoints found by OpenCV's ORB extractor, the closest stand-in for ORB-SLAM3's. Returns None when OpenCV is
    not installed. Uses nFeatures, scaleFactor, nLevels and iniThFAST from the settings when present."""
    try:
        import cv2
    except ImportError:
        return None
    c = cfg or {}
    orb = cv2.ORB_create(nfeatures=int(c.get('ORBextractor.nFeatures', 1000)),
                         scaleFactor=float(c.get('ORBextractor.scaleFactor', 1.2)),
                         nlevels=int(c.get('ORBextractor.nLevels', 8)),
                         fastThreshold=int(c.get('ORBextractor.iniThFAST', 20)))
    g = np.clip(np.asarray(gray), 0, 255).astype(np.uint8)
    return len(orb.detect(g, None))


def check_orb(gray, cfg=None, min_keypoints=300):
    """Compare the plain FAST count with OpenCV ORB on the same frame. Returns (orb_count or None, findings).
    LOW_ORB: the ORB extractor finds fewer than min(nFeatures, min_keypoints) keypoints even though the FAST count may
    look fine (the FAST count has no non-max suppression and no pyramid, so it can overstate usable features)."""
    n = orb_count(gray, cfg)
    if n is None:
        return None, []
    need = min(int((cfg or {}).get('ORBextractor.nFeatures', min_keypoints)), min_keypoints)
    if n < need:
        return n, [('WARN', 'LOW_ORB', f'OpenCV ORB finds {n} keypoints (< {need}); ORB-SLAM3 will have too few to track')]
    return n, []


_LOST = re.compile(r'Tracking LOST')
_NOPUB = re.compile(r'stopped publishing map->odom|tracking lost\?', re.I)


def parse_lost_log(text):
    """Count tracking-loss evidence in a launch/ORB log. Returns dict with counts and the longest run of consecutive lines."""
    lost = nopub = 0
    first = last = None
    run = best = 0
    for i, line in enumerate(text.splitlines(), 1):
        hit_n = bool(_NOPUB.search(line))
        hit_l = bool(_LOST.search(line)) and not hit_n
        lost += hit_l
        nopub += hit_n
        if hit_l or hit_n:
            first = first or i
            last = i
        if hit_l:
            run += 1
            best = max(best, run)
        elif 'Tracking' in line or 'ORB-SLAM' in line:
            run = 0
    return dict(lost=lost, map_odom_stopped=nopub, first_line=first, last_line=last, longest_lost_run=best)


def max_gap(stamps):
    s = np.sort(np.asarray(stamps, float))
    return float(np.max(np.diff(s))) if len(s) > 1 else float('inf')


def lost_events(text):
    """Line numbers of 'Tracking LOST' lines and of 'stopped publishing map->odom' lines: (lost, nopub, total_lines)."""
    lost, nopub = [], []
    lines = text.splitlines()
    for i, line in enumerate(lines, 1):
        if _NOPUB.search(line):
            nopub.append(i)
        elif _LOST.search(line):
            lost.append(i)
    return lost, nopub, len(lines)


def plot_lost(text, path, title='tracking loss along the log'):
    """PNG: cumulative LOST and map->odom-stopped counts against log line number, with a tick per event."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    lost, nopub, n = lost_events(text)
    fig, ax = plt.subplots(figsize=(8, 3))
    for ev, c, lab in ((lost, '#d62728', "'Tracking LOST'"), (nopub, '#ff7f0e', "'stopped publishing map->odom'")):
        if ev:
            ax.step(ev, range(1, len(ev) + 1), where='post', c=c, label=f'{lab} ({len(ev)})')
            ax.plot(ev, [0] * len(ev), '|', c=c, ms=12)
    ax.set_xlim(0, max(n, 1)); ax.set_xlabel('log line'); ax.set_ylabel('cumulative events')
    ax.set_title(title)
    if lost or nopub:
        ax.legend(fontsize=8, loc='upper left')
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def check_blur_exposure(gray, blur_min=50.0, dark_max=40.0, bright_min=215.0):
    """Blur (variance of a 4-neighbour Laplacian) and exposure (mean grey level) of one grayscale image.
    Returns (stats, findings). Thresholds are starting points, not tuned on real cameras."""
    g = np.asarray(gray, float)
    lap = g[1:-1, :-2] + g[1:-1, 2:] + g[:-2, 1:-1] + g[2:, 1:-1] - 4 * g[1:-1, 1:-1]
    var, mean = float(lap.var()), float(g.mean())
    out = []
    if var < blur_min:
        out.append(('WARN', 'BLURRY_OR_FLAT', f'Laplacian variance {var:.1f} (< {blur_min:g}): image is blurred or has almost no detail'))
    if mean < dark_max:
        out.append(('WARN', 'TOO_DARK', f'mean grey level {mean:.0f} (< {dark_max:g})'))
    elif mean > bright_min:
        out.append(('WARN', 'TOO_BRIGHT', f'mean grey level {mean:.0f} (> {bright_min:g})'))
    return dict(laplacian_var=var, mean_gray=mean), out


def check_timing(rgb_stamps, depth_stamps=(), gap_factor=3.0, max_offset=0.05):
    """Frame timing from header stamps in seconds. Returns (stats, findings): rate, longest gap, and the median
    offset from each colour frame to the nearest depth frame (RGB-D sync)."""
    r = np.sort(np.asarray(rgb_stamps, float))
    out, stats = [], {}
    if len(r) < 3:
        return stats, [('WARN', 'FEW_FRAMES', f'only {len(r)} colour frames in the bag; timing not checked')]
    dt = np.diff(r)
    med = float(np.median(dt))
    stats.update(rate_hz=1.0 / med if med > 0 else float('inf'), longest_gap_s=float(dt.max()))
    if med <= 0:
        out.append(('ERROR', 'DUPLICATE_STAMPS', 'colour frames share timestamps'))
    elif dt.max() > gap_factor * med:
        out.append(('WARN', 'FRAME_GAP', f'colour frames stop for {dt.max():.2f} s (median step {med * 1000:.0f} ms): dropped frames break tracking'))
    d = np.sort(np.asarray(depth_stamps, float))
    if len(d):
        idx = np.clip(np.searchsorted(d, r), 1, len(d) - 1) if len(d) > 1 else np.zeros(len(r), int)
        near = np.minimum(np.abs(r - d[idx]), np.abs(r - d[np.maximum(idx - 1, 0)])) if len(d) > 1 else np.abs(r - d[0])
        off = float(np.median(near))
        stats['rgb_depth_offset_s'] = off
        if off > max_offset:
            out.append(('WARN', 'RGBD_SYNC', f'median offset between colour and nearest depth frame is {off * 1000:.0f} ms (> {max_offset * 1000:.0f} ms): not synchronised'))
    return stats, out
