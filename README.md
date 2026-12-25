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
- **Texture:** FAST-style corner count of the first colour image at the settings' `iniThFAST`; a low count warns that blank walls will lose tracking. With `--orb` (needs OpenCV, optional) the same frames are also run through OpenCV's ORB extractor using the settings' `nFeatures`, `scaleFactor`, `nLevels` and `iniThFAST`, and `LOW_ORB` warns when it finds too few keypoints. This is OpenCV's ORB, still not ORB-SLAM3's own extractor; the `--orb` path through a bag was not run here, only the function on synthetic images.
- **Distortion model:** `distortion_model` name against the number of values in `D`, and against the settings' `Camera.type` (PinHole vs KannalaBrandt8).
- **Image encoding and rate:** colour encoding against what the backend accepts, frame rate, and 95th percentile timing jitter.
- **Stereo (topics with `right` in the name):** left/right stamp offset, baseline from the right `camera_info` `P[3]` against `Camera.bf` or `Stereo.b`, and whether `R` is identity.
- **IMU (`sensor_msgs/Imu`):** rate, longest gap, and the rate against `IMU.Frequency`.
- **map->odom gaps:** longest silence of the `map->odom` transform.

Without `--yaml`, `check` still runs everything that needs no settings file (timing, texture, blur, encoding, stereo sync, IMU, distortion model, `map->odom`). `--html report.html` also writes a single-file report (works in light and dark mode, no network) with the verdict, each finding and a plain-language fix, and the measured numbers. `--profile orbslam3|cuvslam|rtabmap` picks the input rules to apply: cuVSLAM accepts only mono8 or rgb8 and wants a stereo offset under 0.5/fps, RTAB-Map tolerates a lower frame rate. The rules are starting points taken from each backend's documented inputs.

`explain --bag BAG [--html FILE]` finds every `map->odom` silence in a bag and says what the colour frames looked like just before it: frames stopped, too dark, too bright, blurred, too few corners, or "the inputs looked fine, look at the tracker". Heuristic: it names the first matching input problem, not a proven cause; tested on synthetic bags only.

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

Tested on: 2026-12-20, real frames from the TUM RGB-D `freiburg1_xyz` sequence (CC BY 4.0, 640x480, depth stored with 5000 units per metre): intrinsics from its published calibration passed, a wrong image size was caught, and the texture check counted 2300-10900 FAST corners on three frames. The depth check warned on the correct factor 5000 (fixed: 5000 is now accepted) and cannot tell 1000 from 5000 when both give a plausible median depth (5.3 m vs 1.07 m). Image files only, not a rosbag.

Synthetic only: the depth-units check, the texture check and the whole bag path (30 unit tests, synthetic rosbag2 files). There is no real camera bag to run them on, so those checks have not been tested on real images. The files above are one run in one simulator.

## Limits
- Not a tracker: it does not run ORB-SLAM3 or judge map quality (see slam_score for that).
- The corner count is a plain FAST segment test without non-max suppression, not ORB-SLAM3's exact extractor.
- Texture, blur and exposure are checked on up to 8 colour frames spread over the bag, not every frame. Timing uses header stamps (frame gaps, colour-to-depth offset); thresholds are starting points.
- The blur and exposure check (`BLURRY_OR_FLAT`, `TOO_DARK`, `TOO_BRIGHT`) uses fixed starting thresholds that have not been tuned on real cameras.
- Distortion coefficients are compared in plumb_bob order only; the model name and coefficient count are checked separately.
- The stereo, IMU, encoding and jitter checks have only been run on synthetic bags (thresholds are untuned); a left/right camera pair is found by `right` in the topic name.
- Tested on Humble; the bag reader needs `rosbag2_py`, the checks themselves need only numpy and pyyaml.

Apache-2.0.

## Works well with

| Repo | How |
|---|---|
| [slam_doctor](https://github.com/darshmenon/slam_doctor) | live check |
| [percept_doctor](https://github.com/darshmenon/percept_doctor) | camera health |
| [rosnav](https://github.com/darshmenon/rosnav) | RTAB-Map and ORB-SLAM3 |

More robotics tools and stacks: [github.com/darshmenon](https://github.com/darshmenon?tab=repositories). If this helps you, a star on the repos you use is appreciated.
