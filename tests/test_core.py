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


# --- stereo, IMU, encoding, distortion model, jitter, profiles ---
from vslam_preflight import (check_baseline, check_color_encoding, check_distortion_model, check_imu,  # noqa: E402
                             check_rate_jitter, check_rectified, check_stereo_sync)


def test_distortion_model_count_and_type():
    assert check_distortion_model({}, 'plumb_bob', [0] * 5) == []
    assert codes(check_distortion_model({}, 'plumb_bob', [0] * 4)) == ['DISTORTION_MODEL']
    assert codes(check_distortion_model({}, 'equidistant', [0] * 4)) == []
    assert codes(check_distortion_model({}, 'weird', [0] * 5)) == ['DISTORTION_MODEL']
    assert codes(check_distortion_model({'Camera.type': 'KannalaBrandt8'}, 'plumb_bob', [0.1] * 5)) == ['DISTORTION_MODEL']
    assert codes(check_distortion_model({'Camera.type': 'PinHole'}, 'fisheye', [0] * 4)) == ['DISTORTION_MODEL']
    assert check_distortion_model({'Camera.type': 'PinHole'}, '', []) == []


def test_color_encoding_profiles():
    assert check_color_encoding('rgb8', 'cuvslam') == []
    assert check_color_encoding('bgr8', 'orbslam3') == []
    f = check_color_encoding('bgr8', 'cuvslam')
    assert codes(f) == ['IMAGE_ENCODING'] and f[0][0] == 'ERROR'
    assert check_color_encoding('bayer_rggb8', 'orbslam3')[0][0] == 'WARN'


def test_rate_jitter():
    steady = np.arange(0, 3, 1 / 30)
    assert check_rate_jitter(steady)[1] == []
    slow = np.arange(0, 6, 0.5)
    assert 'LOW_FPS' in codes(check_rate_jitter(slow)[1])
    rng = np.random.default_rng(1)
    shaky = np.cumsum(rng.choice([0.01, 0.06], 80))
    assert 'JITTER' in codes(check_rate_jitter(shaky)[1])
    assert check_rate_jitter([0, 1])[1] == []


def test_stereo_sync_uses_profile():
    l = np.arange(0, 3, 1 / 30)
    assert check_stereo_sync(l, l + 0.001, 'cuvslam')[1] == []
    off = check_stereo_sync(l, l + 0.02, 'cuvslam')            # 20 ms > 0.5 / 30 s = 16.7 ms
    assert codes(off[1]) == ['STEREO_SYNC']
    assert check_stereo_sync(l, l + 0.02, 'orbslam3')[1] == []  # 20 ms < 33 ms


def test_baseline_vs_yaml():
    p = [400.0, 0, 320, -40.0, 0, 400, 240, 0, 0, 0, 1, 0]      # baseline 0.1 m, bf 40
    assert check_baseline({'Camera.bf': 40.0}, p) == []
    assert check_baseline({'Stereo.b': 0.1}, p) == []
    assert codes(check_baseline({'Camera.bf': 20.0}, p)) == ['BASELINE_MISMATCH']
    assert codes(check_baseline({}, p)) == ['YAML_MISSING']
    assert codes(check_baseline({'Camera.bf': 40.0}, [400.0, 0, 320, 0.0])) == ['NO_BASELINE']


def test_rectified():
    assert check_rectified([1, 0, 0, 0, 1, 0, 0, 0, 1]) == []
    assert check_rectified([0] * 9) == []                       # unset
    assert codes(check_rectified([0.99, 0.1, 0, -0.1, 0.99, 0, 0, 0, 1])) == ['NOT_RECTIFIED']


def test_imu():
    ok = np.arange(0, 2, 0.005)                                 # 200 Hz
    assert check_imu(ok, 200)[1] == []
    assert 'IMU_RATE_MISMATCH' in codes(check_imu(ok, 400)[1])
    assert 'LOW_IMU_RATE' in codes(check_imu(np.arange(0, 2, 0.05))[1])
    gap = np.concatenate([ok[:100], ok[100:] + 0.5])
    assert 'IMU_GAP' in codes(check_imu(gap)[1])
    assert codes(check_imu([0, 1])[1]) == ['FEW_IMU']


def test_html_report():
    from vslam_preflight.report import render
    h = render([('ERROR', 'SIZE_MISMATCH', 'yaml 1280x960 <bad>'), ('WARN', 'LOW_TEXTURE', 'few corners')], {'colour frame rate': '30.0 Hz'})
    assert 'Do not start yet: 1 error(s), 1 warning(s)' in h and 'Fix: Copy Camera.width' in h
    assert '&lt;bad&gt;' in h and '<bad>' not in h and '30.0 Hz' in h
    assert 'All checks passed' in render([])


def test_loss_windows_and_causes():
    from vslam_preflight.core import explain_loss, loss_windows
    mo = [0, 1, 2, 3, 8, 9]
    assert loss_windows(mo, 1.0) == [(3.0, 8.0)]
    fs = np.arange(0, 9, 0.1)
    good = [(t, 800, 300.0, 120.0) for t in np.arange(0, 9, 0.3)]
    w = (3.0, 8.0)
    assert explain_loss(w, good, fs)[0] == 'CAUSE_NOT_INPUT'
    assert explain_loss(w, [(t, 800, 300.0, 20.0) for t in np.arange(0, 9, 0.3)], fs)[0] == 'CAUSE_TOO_DARK'
    assert explain_loss(w, [(t, 800, 300.0, 240.0) for t in np.arange(0, 9, 0.3)], fs)[0] == 'CAUSE_TOO_BRIGHT'
    assert explain_loss(w, [(t, 800, 10.0, 120.0) for t in np.arange(0, 9, 0.3)], fs)[0] == 'CAUSE_BLUR'
    assert explain_loss(w, [(t, 20, 300.0, 120.0) for t in np.arange(0, 9, 0.3)], fs)[0] == 'CAUSE_LOW_TEXTURE'
    stalled = np.concatenate([np.arange(0, 2.5, 0.1), np.arange(4.0, 9, 0.1)])      # frames stop just before the loss
    assert explain_loss(w, good, stalled)[0] == 'CAUSE_FRAMES_STOPPED'
    assert explain_loss(w, [], fs)[0] == 'CAUSE_UNKNOWN'
