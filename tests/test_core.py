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
