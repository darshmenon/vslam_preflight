# vslam_preflight

Offline checks that catch the setup mistakes behind most "visual SLAM loses tracking" runs, before you spend a simulation on them. Found while running ORB-SLAM3 RGB-D in Gazebo: the settings file described a 1280x960 camera while the simulated camera published 640x480, so tracking was lost 144 times in one run.

```bash
# settings yaml vs the camera in a recorded bag (CameraInfo + a depth image + a colour image + /tf)
python3 -m vslam_preflight check --yaml orb.yaml --bag my_bag

# how often was tracking lost in a launch or ORB log?
python3 -m vslam_preflight lost-log launch.log
```

`check` reports:

- **Intrinsics:** `Camera.fx/fy/cx/cy/width/height` against `/camera_info` (size mismatch, focal length more than 5% off, principal point off by more than 2%).
- **Depth units:** `16UC1` (millimetres) needs `DepthMapFactor` 1000, `32FC1` (metres) needs 1; also the median depth after the factor.
- **Texture:** FAST-style corner count of the first colour image at the settings' `iniThFAST`; a low count warns that blank walls will lose tracking.
- **map->odom gaps:** longest silence of the `map->odom` transform.

`lost-log` counts `Tracking LOST` lines, `tracker stopped publishing map->odom` lines and the longest consecutive run. Exit code 1 means a problem was found.

## Tested on
Synthetic yaml, images and a synthetic bag (12 tests). On real files from one Gazebo ORB-SLAM3 run: the stale 1280x960 settings file is flagged (size, focal length and principal point), the fixed 640x480 one is clean, and the log of the failed run reports 144 `Tracking LOST` and 148 `tracker stopped publishing map->odom` lines.

## Limits
- Not a tracker: it does not run ORB-SLAM3 or judge map quality (see slam_score for that).
- The corner count is a plain FAST segment test without non-max suppression, not ORB-SLAM3's exact extractor.
- Reads the first camera image of a bag only; lighting or texture changes later in the run are not seen.
- Distortion coefficients are not checked.
- Tested on Humble; the bag reader needs `rosbag2_py`, the checks themselves need only numpy and pyyaml.

Apache-2.0.
