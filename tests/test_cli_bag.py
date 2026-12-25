"""CLI on a synthetic rosbag2 (skipped without ROS 2)."""
import pytest

rosbag2_py = pytest.importorskip('rosbag2_py')
rclpy_ser = pytest.importorskip('rclpy.serialization')

import numpy as np  # noqa: E402
from rclpy.serialization import serialize_message  # noqa: E402
from sensor_msgs.msg import CameraInfo, Image  # noqa: E402
from geometry_msgs.msg import TransformStamped  # noqa: E402
from tf2_msgs.msg import TFMessage  # noqa: E402

from vslam_preflight.cli import main  # noqa: E402


def _bag(path, width, depth_enc='32FC1'):
    w = rosbag2_py.SequentialWriter()
    w.open(rosbag2_py.StorageOptions(uri=str(path), storage_id='sqlite3'), rosbag2_py.ConverterOptions('', ''))
    for name, ty in (('/camera_info', 'sensor_msgs/msg/CameraInfo'), ('/depth', 'sensor_msgs/msg/Image'),
                     ('/rgb', 'sensor_msgs/msg/Image'), ('/tf', 'tf2_msgs/msg/TFMessage')):
        w.create_topic(rosbag2_py.TopicMetadata(name=name, type=ty, serialization_format='cdr'))
    ci = CameraInfo(); ci.width, ci.height = width, 480
    ci.k = [320.0, 0.0, width / 2, 0.0, 320.0, 240.0, 0.0, 0.0, 1.0]
    w.write('/camera_info', serialize_message(ci), 1)
    d = Image(); d.width, d.height, d.encoding = 4, 4, depth_enc
    arr = np.full((4, 4), 2.0 if depth_enc == '32FC1' else 2000, np.float32 if depth_enc == '32FC1' else np.uint16)
    d.step = arr.strides[0]; d.data = arr.tobytes()
    w.write('/depth', serialize_message(d), 2)
    rgb = Image(); rgb.width, rgb.height, rgb.encoding, rgb.step = 80, 60, 'mono8', 80
    rgb.data = np.random.default_rng(0).integers(0, 255, (60, 80)).astype(np.uint8).tobytes()
    w.write('/rgb', serialize_message(rgb), 3)
    for i, t in enumerate((1e9, 2e9, 9e9)):
        tf = TransformStamped(); tf.header.frame_id, tf.child_frame_id = 'map', 'odom'
        w.write('/tf', serialize_message(TFMessage(transforms=[tf])), int(t))


GOOD = 'Camera.fx: 320.0\nCamera.fy: 320.0\nCamera.cx: 320.0\nCamera.cy: 240.0\nCamera.width: 640\nCamera.height: 480\nDepthMapFactor: {f}\n'


def test_good_setup_only_flags_the_tf_gap(tmp_path, capsys):
    _bag(tmp_path / 'b', 640)
    (tmp_path / 'o.yaml').write_text('%YAML:1.0\n' + GOOD.format(f=1.0))
    rc = main(['check', '--yaml', str(tmp_path / 'o.yaml'), '--bag', str(tmp_path / 'b')])
    out = capsys.readouterr().out
    assert 'MAP_ODOM_GAP' in out and 'SIZE_MISMATCH' not in out and 'DEPTH_FACTOR_UNITS' not in out and rc == 1


def test_wrong_size_and_depth_factor(tmp_path, capsys):
    _bag(tmp_path / 'b', 1280, '16UC1')
    (tmp_path / 'o.yaml').write_text('%YAML:1.0\n' + GOOD.format(f=1.0))
    main(['check', '--yaml', str(tmp_path / 'o.yaml'), '--bag', str(tmp_path / 'b')])
    out = capsys.readouterr().out
    assert 'SIZE_MISMATCH' in out and 'DEPTH_FACTOR_UNITS' in out


def _stereo_imu_bag(path, right_offset_s, bf_px=40.0, enc='bgr8'):
    from sensor_msgs.msg import Imu
    w = rosbag2_py.SequentialWriter()
    w.open(rosbag2_py.StorageOptions(uri=str(path), storage_id='sqlite3'), rosbag2_py.ConverterOptions('', ''))
    for name, ty in (('/left/camera_info', 'sensor_msgs/msg/CameraInfo'), ('/right/camera_info', 'sensor_msgs/msg/CameraInfo'),
                     ('/left/image', 'sensor_msgs/msg/Image'), ('/right/image', 'sensor_msgs/msg/Image'),
                     ('/imu', 'sensor_msgs/msg/Imu')):
        w.create_topic(rosbag2_py.TopicMetadata(name=name, type=ty, serialization_format='cdr'))
    ci = CameraInfo(); ci.width, ci.height, ci.distortion_model, ci.d = 640, 480, 'plumb_bob', [0.0] * 4   # 4 values: wrong
    ci.k = [320.0, 0.0, 320.0, 0.0, 320.0, 240.0, 0.0, 0.0, 1.0]
    w.write('/left/camera_info', serialize_message(ci), 1)
    rc = CameraInfo(); rc.width, rc.height = 640, 480
    rc.p = [320.0, 0.0, 320.0, -bf_px, 0.0, 320.0, 240.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    w.write('/right/camera_info', serialize_message(rc), 1)
    img = np.random.default_rng(0).integers(0, 255, (60, 80, 3)).astype(np.uint8).tobytes()
    for i in range(30):
        t = i / 30
        for topic, off in (('/left/image', 0.0), ('/right/image', right_offset_s)):
            m = Image(); m.width, m.height, m.encoding, m.step, m.data = 80, 60, enc, 240, img
            ts = t + off
            m.header.stamp.sec, m.header.stamp.nanosec = int(ts), int((ts % 1) * 1e9)
            w.write(topic, serialize_message(m), int(ts * 1e9) + 10)
    for i in range(400):
        m = Imu(); ts = i * 0.01                      # 100 Hz
        m.header.stamp.sec, m.header.stamp.nanosec = int(ts), int((ts % 1) * 1e9)
        w.write('/imu', serialize_message(m), int(ts * 1e9) + 10)


STEREO_YAML = GOOD.format(f=1.0) + 'Camera.bf: 40.0\nIMU.Frequency: 200\n'


def test_stereo_imu_cuvslam_profile(tmp_path, capsys):
    _stereo_imu_bag(tmp_path / 'b', right_offset_s=0.02)
    (tmp_path / 'o.yaml').write_text('%YAML:1.0\n' + STEREO_YAML)
    main(['check', '--yaml', str(tmp_path / 'o.yaml'), '--bag', str(tmp_path / 'b'), '--profile', 'cuvslam'])
    out = capsys.readouterr().out
    assert 'DISTORTION_MODEL' in out and 'IMAGE_ENCODING' in out and 'STEREO_SYNC' in out
    assert 'IMU_RATE_MISMATCH' in out and 'BASELINE_MISMATCH' not in out


def test_stereo_baseline_mismatch_orbslam3(tmp_path, capsys):
    _stereo_imu_bag(tmp_path / 'b', right_offset_s=0.0, bf_px=20.0)
    (tmp_path / 'o.yaml').write_text('%YAML:1.0\n' + STEREO_YAML)
    main(['check', '--yaml', str(tmp_path / 'o.yaml'), '--bag', str(tmp_path / 'b')])
    out = capsys.readouterr().out
    assert 'BASELINE_MISMATCH' in out and 'IMAGE_ENCODING' not in out and 'STEREO_SYNC' not in out


def test_html_report_from_bag(tmp_path):
    _stereo_imu_bag(tmp_path / 'b', right_offset_s=0.02)
    (tmp_path / 'o.yaml').write_text('%YAML:1.0\n' + STEREO_YAML)
    main(['check', '--yaml', str(tmp_path / 'o.yaml'), '--bag', str(tmp_path / 'b'), '--profile', 'cuvslam',
          '--html', str(tmp_path / 'r.html')])
    h = (tmp_path / 'r.html').read_text()
    assert 'STEREO_SYNC' in h and 'IMU rate' in h and 'Do not start yet' in h


def test_explain_names_dark_frames(tmp_path, capsys):
    w = rosbag2_py.SequentialWriter()
    w.open(rosbag2_py.StorageOptions(uri=str(tmp_path / 'b'), storage_id='sqlite3'), rosbag2_py.ConverterOptions('', ''))
    for name, ty in (('/rgb', 'sensor_msgs/msg/Image'), ('/tf', 'tf2_msgs/msg/TFMessage')):
        w.create_topic(rosbag2_py.TopicMetadata(name=name, type=ty, serialization_format='cdr'))
    dark = np.full((60, 80), 10, np.uint8).tobytes()
    for i in range(120):
        m = Image(); m.width, m.height, m.encoding, m.step, m.data = 80, 60, 'mono8', 80, dark
        ts = i * 0.1
        m.header.stamp.sec, m.header.stamp.nanosec = int(ts), int((ts % 1) * 1e9)
        w.write('/rgb', serialize_message(m), int(ts * 1e9))
    for t in (0, 1, 2, 3, 8, 9, 10):                   # silence from 3 s to 8 s
        tf = TransformStamped(); tf.header.frame_id, tf.child_frame_id = 'map', 'odom'
        w.write('/tf', serialize_message(TFMessage(transforms=[tf])), int(t * 1e9))
    del w                                              # flush the bag before reading it
    rc = main(['explain', '--bag', str(tmp_path / 'b'), '--html', str(tmp_path / 'e.html')])
    out = capsys.readouterr().out
    assert rc == 1 and 'CAUSE_TOO_DARK' in out and 'CAUSE_TOO_DARK' in (tmp_path / 'e.html').read_text()


def test_check_without_yaml_runs_settings_free_checks(tmp_path, capsys):
    _stereo_imu_bag(tmp_path / 'b', right_offset_s=0.02)
    main(['check', '--bag', str(tmp_path / 'b'), '--profile', 'cuvslam'])
    out = capsys.readouterr().out
    assert 'STEREO_SYNC' in out and 'IMAGE_ENCODING' in out and 'DISTORTION_MODEL' in out
    assert 'FOCAL_MISMATCH' not in out and 'YAML_MISSING' not in out and 'BASELINE_MISMATCH' not in out
