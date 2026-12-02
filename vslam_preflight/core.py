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


def check_depth(cfg, encoding, depth=None):
    """DepthMapFactor must turn the depth image into metres: 16UC1 is millimetres (factor 1000), 32FC1 is metres (1)."""
    factor = float(cfg.get('DepthMapFactor', 1.0))
    out = []
    enc = encoding.upper()
    if enc in ('16UC1', 'MONO16') and abs(factor - 1000.0) > 1e-6 and abs(factor - 1.0) > 1e-6:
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
