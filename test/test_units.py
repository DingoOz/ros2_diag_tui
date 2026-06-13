# Copyright 2025 Nigel Hayward-Smith
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
# THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

import math
import time
from types import SimpleNamespace

from ros2_diag_tui.diag_tui import (
    DiagTUI,
    DiagTUINode,
    merge_config,
    quat_to_yaw,
    RateCalculator,
    TopicStatus,
)


class Twist:
    # Stand-in carrying the same class name as geometry_msgs/Twist;
    # _estimate_msg_size dispatches on type(msg).__name__
    pass


class LaserScan:

    def __init__(self, num_ranges):
        self.ranges = [0.0] * num_ranges
        self.intensities = []


def test_rate_calculator_steady_rate():
    calc = RateCalculator(window_size=10)
    rate = 0.0
    for i in range(10):
        rate = calc.add_timestamp(i * 0.1, msg_size=100)
    assert abs(rate - 10.0) < 0.01


def test_rate_calculator_bandwidth():
    calc = RateCalculator(window_size=10)
    for i in range(10):
        calc.add_timestamp(float(i), msg_size=1000)
    # 10 messages x 1000 bytes over 9 seconds
    assert abs(calc.get_bandwidth() - 10000 / 9.0) < 0.1


def test_rate_calculator_needs_two_samples():
    calc = RateCalculator()
    assert calc.add_timestamp(1.0) == 0.0
    assert calc.get_bandwidth() == 0.0


def test_topic_status_none_without_messages():
    ts = TopicStatus(name='t', topic='/t', msg_type='Imu', expected_hz=10.0)
    assert ts.status == 'NONE'


def test_topic_status_rate_thresholds():
    ts = TopicStatus(
        name='t',
        topic='/t',
        msg_type='Imu',
        expected_hz=10.0,
        msg_count=5,
        last_msg_time=time.monotonic(),
        actual_hz=10.0,
    )
    assert ts.status == 'OK'
    ts.actual_hz = 7.0
    assert ts.status == 'WARN'
    ts.actual_hz = 4.0
    assert ts.status == 'CRIT'


def test_topic_status_stale():
    ts = TopicStatus(
        name='t',
        topic='/t',
        msg_type='Imu',
        expected_hz=10.0,
        msg_count=5,
        last_msg_time=time.monotonic() - 10.0,
        actual_hz=10.0,
    )
    assert ts.status == 'STALE'


def test_topic_status_variable_rate_topic_is_ok():
    ts = TopicStatus(
        name='t',
        topic='/t',
        msg_type='Twist',
        expected_hz=0.0,
        msg_count=1,
        last_msg_time=time.monotonic(),
        actual_hz=0.5,
    )
    assert ts.status == 'OK'


def test_merge_config_fills_missing_top_level_keys():
    defaults = {'settings': {'a': 1, 'b': 2}, 'monitored_topics': [1, 2]}
    merged = merge_config(defaults, {'settings': {'a': 5}})
    assert merged['monitored_topics'] == [1, 2]


def test_merge_config_deep_merges_settings():
    defaults = {'settings': {'a': 1, 'b': 2}}
    merged = merge_config(defaults, {'settings': {'a': 5}})
    assert merged['settings'] == {'a': 5, 'b': 2}


def test_merge_config_handles_null_settings_block():
    # A YAML file with a bare 'settings:' line loads it as None
    defaults = {'settings': {'a': 1}}
    merged = merge_config(defaults, {'settings': None})
    assert merged['settings'] == {'a': 1}


def test_fmt_bandwidth():
    fmt = DiagTUI._fmt_bandwidth
    assert fmt(0) == '  0B'
    assert fmt(512) == '512B'
    assert fmt(2048) == '2.0K'
    assert fmt(3 * 1024 * 1024) == '3.0M'


def test_estimate_msg_size():
    est = DiagTUINode._estimate_msg_size
    assert est(Twist()) == 48
    assert est(LaserScan(360)) == 52 + 360 * 4


def test_quat_to_yaw_identity():
    q = SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0)
    assert abs(quat_to_yaw(q)) < 1e-9


def test_quat_to_yaw_90_degrees():
    half = math.pi / 4
    q = SimpleNamespace(x=0.0, y=0.0, z=math.sin(half), w=math.cos(half))
    assert abs(quat_to_yaw(q) - math.pi / 2) < 1e-9
