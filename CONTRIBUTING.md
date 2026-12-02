# Contributing

- The checks live in `vslam_preflight/core.py` and are pure numpy/pyyaml: add a test in `tests/test_core.py` with a synthetic settings dict or image, no ROS needed.
- Bag reading is in `vslam_preflight/cli.py` and needs ROS 2; `tests/test_cli_bag.py` builds a small synthetic bag and is skipped without ROS.
- Run `python3 -m pytest tests -q` before sending a change. One-line commit messages, no prefixes.
