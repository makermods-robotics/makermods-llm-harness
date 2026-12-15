from dataclasses import replace
from unittest.mock import Mock

import pytest

from makermods_llm_harness.actions import Nudge, Result, ToolPose
from makermods_llm_harness.targets import plan
from makermods_llm_harness.ui import action_for


def test_preview_uses_harness_pose_and_timing_without_moving(served):
    server, client = served()
    server.harness.models["arm"].set_home([0.28, 0, 0.185], -75)
    assert client.step({"action": "home"}).result.ok
    start = client.state()
    pose = start.arms["arm"].tool
    action = replace(action_for("z-", 25, pose), speed_deg_s=3)
    preview = plan(client, action, pose, command="z-", size=25)
    assert preview["ok"] and preview["suggestion"] is None
    assert preview["seconds"] > 0 and preview["speed_deg_s"] == pytest.approx(3)
    assert preview["target"]["xyz"] == pytest.approx([0.28, 0, 0.16], abs=0.001)
    assert preview["margin_deg"] >= 0 and preview["margin_joint"] in start.arms["arm"].joints_deg
    assert client.state().step == start.step
    assert client.state().arms["arm"].tool == pose


@pytest.mark.parametrize("xyz, pitch, command, size, key, choices", [
    ([0.28, 0.30, 0.185], -90, "y+", 50, "y+", (25, 10, 5, 2)),
    ([0.28, 0, 0.25], -45, "down", None, "pitch-", (30, 15, 10, 5, 1)),
])
def test_offers_largest_checked_smaller_preset_only(served, xyz, pitch, command, size, key, choices):
    server, client = served()
    server.harness.models["arm"].set_home(xyz, pitch)
    assert client.step({"action": "home"}).result.ok
    start = client.state()
    pose = start.arms["arm"].tool
    preview = plan(client, action_for(command, size, pose), pose, command=command, size=size)
    assert not preview["ok"] and preview["message"]
    best = preview["suggestion"]
    assert best["command"] == key and best["size"] in choices
    for size in choices:
        result = client.check(action_for(key, size, pose))
        if size == best["size"]:
            assert result.ok and best["seconds"] == result.motion["seconds"]
            assert best["target"] == result.motion["target"]
            break
        assert not result.ok
    assert client.state().step == start.step
    assert client.state().arms["arm"].tool == pose


def test_suggestion_keeps_contact_guard_and_speed_cap():
    client = Mock()
    client.check.side_effect = [Result("rejected", "too far"), Result()]
    pose = ToolPose((0.28, 0, 0.185), -90, 0, 0)
    action = Nudge((0, 0, -0.1), until="contact", speed_deg_s=2)
    preview = plan(client, action, pose, command="z-", size=100, distances=(25, 100, 50))
    assert preview["suggestion"]["size"] == 50
    assert client.check.call_args.args == (replace(action, dxyz=(0, 0, -0.05)),)
    client.step.assert_not_called()


def test_large_vertical_roll_suggests_checked_turn_in_measured_coordinates(served):
    server, client = served()
    server.harness.models["arm"].set_home([0.28, 0, 0.185], -90)
    assert client.step({"action": "home"}).result.ok
    pose = client.state().arms["arm"].tool
    action = replace(action_for("roll+", 30, pose), roll_deg=90, speed_deg_s=5)
    preview = plan(client, action, pose, command="roll+", size=90, angles=(5, 15, 30, 45, 60, 90))
    assert not preview["ok"]
    best = preview["suggestion"]
    assert best["command"] == "roll+" and best["size"] == 30
    assert best["target"]["roll_deg"] == 0 and best["target"]["yaw_deg"] == -30
    assert best["speed_deg_s"] == 5 and best["seconds"] >= 6
    assert client.state().arms["arm"].tool == pose


def test_stop_on_fault_and_skip_clamped_pitch_duplicates():
    client = Mock()
    client.check.side_effect = [Result("rejected", "too far"), Result("fault", "bad motor")]
    pose = ToolPose((0.28, 0, 0.185), -80, 0, 0)
    preview = plan(client, action_for("pitch-", 30, pose), pose, command="pitch-", size=30)
    assert preview["suggestion"] is None
    assert preview["message"] == "bad motor"
    assert client.check.call_args.args == (action_for("pitch-", 5, pose),)
    client.step.assert_not_called()
