import pytest
import numpy as np

from vslam_preflight import (check_depth, check_features, check_intrinsics, count_corners, load_orb_yaml, max_gap,
                             parse_lost_log)

CAM = dict(width=640, height=480, fx=320.0, fy=320.0, cx=320.0, cy=240.0)
GOOD = {'Camera.fx': 320.0, 'Camera.fy': 320.0, 'Camera.cx': 320.0, 'Camera.cy': 240.0, 'Camera.width': 640, 'Camera.height': 480}


def codes(f):
    return [c for _, c, _ in f]


def test_consistent_intrinsics_pass():
    assert check_intrinsics(GOOD, CAM) == []


def test_stale_1280x960_yaml_is_caught():
    stale = dict(GOOD, **{'Camera.fx': 640.0, 'Camera.fy': 640.0, 'Camera.cx': 640.0, 'Camera.cy': 480.0,
                          'Camera.width': 1280, 'Camera.height': 960})
    c = codes(check_intrinsics(stale, CAM))
    assert 'SIZE_MISMATCH' in c and 'FOCAL_MISMATCH' in c and 'CENTER_MISMATCH' in c


def test_missing_key_reported():
    assert codes(check_intrinsics({'Camera.fx': 1.0}, CAM)) == ['YAML_MISSING']


def test_depth_units():
    assert 'DEPTH_FACTOR_UNITS' in codes(check_depth({'DepthMapFactor': 1.0}, '16UC1'))
    assert check_depth({'DepthMapFactor': 1000.0}, '16UC1') == []
    assert 'DEPTH_FACTOR_UNITS' in codes(check_depth({'DepthMapFactor': 1000.0}, '32FC1'))
    assert check_depth({'DepthMapFactor': 1.0}, '32FC1') == []


def test_depth_range_uses_factor():
    mm = np.full((4, 4), 2000, np.uint16)
    assert check_depth({'DepthMapFactor': 1000.0}, '16UC1', mm) == []
    assert 'DEPTH_RANGE' in codes(check_depth({'DepthMapFactor': 1.0}, '32FC1', mm))


def test_corners_blank_vs_textured():
    blank = np.full((60, 80), 128, np.uint8)
    assert count_corners(blank) == 0
    rng = np.random.default_rng(0)
    noisy = rng.integers(0, 255, (60, 80)).astype(np.uint8)
    chk = np.zeros((60, 80), np.uint8); chk[20:40, 30:50] = 255
    assert count_corners(noisy) > 100 and 0 < count_corners(chk) <= 40


def test_low_texture_warning():
    n, f = check_features(np.full((60, 80), 100, np.uint8))
    assert n == 0 and codes(f) == ['LOW_TEXTURE']


def test_lost_log_counts():
    t = 'x\n[rgbd] ORB-SLAM failed: Tracking LOST.\nTracking LOST\n[b] tracker stopped publishing map->odom (tracking lost?)\n'
    r = parse_lost_log(t)
    assert r['lost'] == 2 and r['map_odom_stopped'] == 1 and r['longest_lost_run'] == 2 and r['first_line'] == 2


def test_max_gap():
    assert max_gap([0, 1, 5, 6]) == 4.0


def test_load_orb_yaml_header(tmp_path):
    p = tmp_path / 'o.yaml'
    p.write_text('%YAML:1.0\n\nCamera.fx: 320.0  # comment\nCamera.width: 640\nDepthMapFactor: 1.0\n')
    c = load_orb_yaml(str(p))
    assert c['Camera.fx'] == 320.0 and c['Camera.width'] == 640


def test_tum_depth_factor_5000_is_not_odd():
    # TUM RGB-D stores 16-bit depth with 5000 units per metre (found on real fr1/xyz frames)
    depth = np.full((4, 4), 5333, np.uint16)
    assert check_depth({'DepthMapFactor': 5000.0}, '16UC1', depth) == []
    assert check_depth({'DepthMapFactor': 700.0}, '16UC1', depth)[0][1] == 'DEPTH_FACTOR_ODD'


def test_distortion_mismatch():
    from vslam_preflight.core import check_distortion
    assert check_distortion({'Camera.k1': 0.1}, [0.1, 0, 0, 0, 0]) == []
    assert check_distortion({}, [0, 0, 0, 0, 0]) == []
    f = check_distortion({'Camera.k1': 0.0}, [0.3, 0, 0, 0, 0])
    assert f and f[0][1] == 'DISTORTION_MISMATCH'


def test_blur_and_exposure():
    from vslam_preflight.core import check_blur_exposure
    rng = np.random.default_rng(0)
    sharp = rng.integers(0, 255, (60, 80)).astype(float)
    assert check_blur_exposure(sharp)[1] == []
    codes = [f[1] for f in check_blur_exposure(np.full((60, 80), 10.0))[1]]
    assert 'BLURRY_OR_FLAT' in codes and 'TOO_DARK' in codes
    assert 'TOO_BRIGHT' in [f[1] for f in check_blur_exposure(np.full((60, 80), 250.0))[1]]


def test_timing_gap_and_sync():
    from vslam_preflight.core import check_timing
    t = np.arange(0, 3, 0.1)
    stats, f = check_timing(t, t + 0.001)
    assert f == [] and abs(stats['rate_hz'] - 10) < 0.5
    gap = np.concatenate([t, t[-1] + 2 + np.arange(0, 1, 0.1)])
    assert 'FRAME_GAP' in [x[1] for x in check_timing(gap)[1]]
    assert 'RGBD_SYNC' in [x[1] for x in check_timing(t[::5], t[::5] + 0.2)[1]]
    assert check_timing([0, 1])[1][0][1] == 'FEW_FRAMES'


def test_json_report_keeps_old_keys_and_adds_shared_schema(capsys):
    import json
    from vslam_preflight.cli import _report
    rc = _report([('ERROR', 'MAP_ODOM_GAP', 'stopped'), ('WARN', 'LOW_TEXTURE', 'few corners')], as_json=True)
    out = json.loads(capsys.readouterr().out)
    assert rc == 1 and out['exit_code'] == 1 and out['status'] == 'error'
    assert out['schema_version'] == 1 and out['tool'] == 'vslam_preflight' and out['version']
    assert [(f['level'], f['code'], f['message'], f['severity'], f['evidence']) for f in out['findings']] == [
        ('ERROR', 'MAP_ODOM_GAP', 'stopped', 'error', {}), ('WARN', 'LOW_TEXTURE', 'few corners', 'warn', {})]
    assert _report([], as_json=True) == 0
    assert json.loads(capsys.readouterr().out)['status'] == 'ok'


def test_orb_check_textured_vs_blank_frame():
    pytest.importorskip('cv2')
    from vslam_preflight.core import check_orb
    rng = np.random.default_rng(0)
    textured = np.kron(rng.integers(0, 255, (60, 80)), np.ones((8, 8)))      # blocky random texture: many corners
    n, f = check_orb(textured, {'ORBextractor.nFeatures': 1000})
    assert n > 300 and f == []
    n, f = check_orb(np.full((480, 640), 128.0), {'ORBextractor.nFeatures': 1000})
    assert n == 0 and f[0][1] == 'LOW_ORB'


def test_orb_check_without_opencv_is_none(monkeypatch):
    import builtins
    from vslam_preflight.core import check_orb
    real = builtins.__import__
    monkeypatch.setattr(builtins, '__import__', lambda n, *a, **k: (_ for _ in ()).throw(ImportError()) if n == 'cv2' else real(n, *a, **k))
    assert check_orb(np.zeros((10, 10))) == (None, [])
