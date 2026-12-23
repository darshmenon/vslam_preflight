import pytest

from vslam_preflight.core import lost_events, plot_lost

LOG = "a\n[rgbd-2] ORB-SLAM failed: Tracking LOST.\nb\ntracker stopped publishing map->odom\n[rgbd-2] ORB-SLAM failed: Tracking LOST.\n"


def test_events():
    assert lost_events(LOG) == ([2, 5], [4], 5)


def test_plot(tmp_path):
    pytest.importorskip('matplotlib')
    p = tmp_path / 'x.png'
    plot_lost(LOG, str(p))
    assert p.stat().st_size > 1000
