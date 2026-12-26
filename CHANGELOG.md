# Changelog

## 0.2.0
- `explain` describes what the frames looked like before each `map->odom` silence, `--html` writes a report, `check` runs without a settings file, and there are more camera and IMU checks.

## 0.1.0
- First release: `check` (settings yaml vs `/camera_info`, depth encoding vs `DepthMapFactor`, FAST-style texture count, `map->odom` gaps from a rosbag2) and `lost-log` (counts tracking-loss lines in a log). Unit-tested on synthetic data and a synthetic bag; run on the real settings and logs of one Gazebo ORB-SLAM3 RGB-D run.
