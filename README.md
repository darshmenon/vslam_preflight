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

## Tested with rosnav
Real data is the settings files and logs of one Gazebo ORB-SLAM3 RGB-D run in the rosnav project; everything else is synthetic.

| Input (real) | What it found |
|---|---|
| Stale settings file, 1280x960, fx 640 (camera is 640x480, fx 320) | `SIZE_MISMATCH`, `FOCAL_MISMATCH` fx and fy (100% off), `CENTER_MISMATCH` cx and cy |
| Fixed settings file, 640x480, fx 320 | clean |
| IMU settings file, fx 432.5 | `FOCAL_MISMATCH` (35% off) against rosnav's 90 degree camera; may be right for another camera |
| `orb.log` of the failed run | 144 `Tracking LOST` lines, 11 in a row; FAIL |
| `launch.log` of the same run | 148 `tracker stopped publishing map->odom` lines; FAIL |

Synthetic only: the depth-units check, the texture check and the whole bag path (12 unit tests, one synthetic rosbag2). There is no real camera bag to run them on, so those checks have not been tested on real images. The files above are one run in one simulator.

## Limits
- Not a tracker: it does not run ORB-SLAM3 or judge map quality (see slam_score for that).
- The corner count is a plain FAST segment test without non-max suppression, not ORB-SLAM3's exact extractor.
- Reads the first camera image of a bag only; lighting or texture changes later in the run are not seen.
- Distortion coefficients are not checked.
- Tested on Humble; the bag reader needs `rosbag2_py`, the checks themselves need only numpy and pyyaml.

Apache-2.0.
