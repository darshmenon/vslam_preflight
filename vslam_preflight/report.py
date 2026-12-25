"""Standalone HTML report for `check --html`: one file, no scripts, no network, readable in light and dark mode."""
from __future__ import annotations

import html

_ADVICE = {
    'SIZE_MISMATCH': 'Copy Camera.width and Camera.height from the camera publisher, then redo fx, fy, cx and cy for that size.',
    'FOCAL_MISMATCH': 'Take fx and fy from /camera_info (K[0] and K[4]) for the image size the camera really publishes.',
    'CENTER_MISMATCH': 'Take cx and cy from /camera_info (K[2] and K[5]).',
    'DEPTH_FACTOR_UNITS': 'Set DepthMapFactor to 1000 for 16UC1 (millimetres) or 1 for 32FC1 (metres).',
    'LOW_TEXTURE': 'Add texture to the scene or lower ORBextractor.iniThFAST and minThFAST.',
    'LOW_ORB': 'Too few ORB keypoints: add texture or raise nFeatures and lower the FAST thresholds.',
    'BLURRY_OR_FLAT': 'Slow the robot down, raise the shutter speed, or check focus.',
    'TOO_DARK': 'Raise exposure or add light.',
    'TOO_BRIGHT': 'Lower exposure; bright areas lose all texture.',
    'RGBD_SYNC': 'Synchronise colour and depth (approximate_sync with a small slop, or a driver that stamps both together).',
    'FRAME_GAP': 'The camera stopped for a while; look for dropped frames, a busy machine or a bandwidth limit.',
    'STEREO_SYNC': 'Left and right frames must be stamped together; use hardware sync or one driver node for both.',
    'BASELINE_MISMATCH': 'Camera.bf is baseline times fx; take the baseline from the right camera_info P[3].',
    'DISTORTION_MODEL': 'Use the same camera model in the settings (PinHole or KannalaBrandt8) as the camera publishes.',
    'IMAGE_ENCODING': 'Publish mono8 or rgb8 (convert with image_proc or cv_bridge) for this backend.',
    'IMU_RATE_MISMATCH': 'Set IMU.Frequency to the rate the IMU really publishes.',
    'MAP_ODOM_GAP': 'The tracker stopped publishing map->odom; look for lost tracking in its log (see lost-log).',
}

_CSS = """
:root{--bg:#fff;--fg:#1d2129;--mut:#667;--card:#f5f6f8;--err:#b3261e;--warn:#9a5b00;--ok:#1a7f37;--bd:#d9dce1}
@media (prefers-color-scheme:dark){:root{--bg:#14161a;--fg:#e6e8ec;--mut:#9aa1ad;--card:#1d2026;--err:#ff8a80;--warn:#ffb74d;--ok:#6fcf8a;--bd:#2c313a}}
body{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;margin:0;padding:24px 16px}
main{max-width:760px;margin:0 auto}h1{font-size:22px;margin:0 0 4px}.sub{color:var(--mut);margin:0 0 20px}
.verdict{padding:14px 16px;border-radius:8px;border:1px solid var(--bd);background:var(--card);font-weight:600;margin-bottom:18px}
.f{border:1px solid var(--bd);border-left-width:5px;border-radius:6px;padding:10px 14px;margin:10px 0;background:var(--card)}
.f.ERROR{border-left-color:var(--err)}.f.WARN{border-left-color:var(--warn)}
.tag{font-weight:700;font-size:12px;letter-spacing:.04em}.ERROR .tag{color:var(--err)}.WARN .tag{color:var(--warn)}
code{font-size:13px}.fix{color:var(--mut);margin-top:4px}
table{border-collapse:collapse;width:100%;margin-top:6px}td{padding:4px 8px;border-bottom:1px solid var(--bd)}td:last-child{text-align:right}
h2{font-size:16px;margin:24px 0 4px}
"""


def render(findings, stats=None, title='Visual SLAM pre-flight report', source=''):
    """findings: list of (level, code, message). stats: ordered dict of label -> value string. Returns an HTML string."""
    e = html.escape
    n_err = sum(f[0] == 'ERROR' for f in findings)
    n_warn = sum(f[0] == 'WARN' for f in findings)
    if n_err:
        verdict = f'Do not start yet: {n_err} error(s), {n_warn} warning(s).'
    elif n_warn:
        verdict = f'Can start, but check {n_warn} warning(s) first.'
    else:
        verdict = 'All checks passed.'
    rows = []
    for lvl, code, msg in sorted(findings, key=lambda f: (f[0] != 'ERROR', f[1])):
        fix = _ADVICE.get(code)
        rows.append(f'<div class="f {e(lvl)}"><span class="tag">{e(lvl)}</span> <code>{e(code)}</code><div>{e(msg)}</div>'
                    + (f'<div class="fix">Fix: {e(fix)}</div>' if fix else '') + '</div>')
    st = ''.join(f'<tr><td>{e(k)}</td><td>{e(str(v))}</td></tr>' for k, v in (stats or {}).items())
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>{e(title)}</title><style>{_CSS}</style></head><body><main><h1>{e(title)}</h1>'
            f'<p class="sub">{e(source)}</p><div class="verdict">{e(verdict)}</div>'
            + (''.join(rows) or '<p>No problems found.</p>')
            + (f'<h2>Measured</h2><table>{st}</table>' if st else '') + '</main></body></html>')
