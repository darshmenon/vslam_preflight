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
