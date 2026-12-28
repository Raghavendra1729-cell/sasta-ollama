import asyncio
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
ON_AC = "Now drawing from 'AC Power'\n -InternalBattery-0 (id=1)\t100%; charged"
IDLE = "  71   4.0 WindowServer"
ON_BATTERY = "Now drawing from 'Battery Power'\n -InternalBattery-0 (id=1)\t81%; discharging"


@pytest.fixture
def mac(monkeypatch):
    """The module, on a Mac that is plugged in and idle. Tests change one thing at a time."""
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import quiet_mac

    answers = {
        "batt": ON_AC,
        "settings": " lowpowermode         0",
        "ps": "  71   4.0 WindowServer",
        "notifyutil": "com.apple.system.thermalpressurelevel 0",
    }

    def run_command(*cmd):
        if cmd[0] in answers:
            return answers[cmd[0]]
        return answers["batt"] if "batt" in cmd else answers["settings"]

    monkeypatch.setattr(quiet_mac, "run_command", run_command)
    monkeypatch.setattr(quiet_mac.os, "getloadavg", lambda: (1.2, 9.0, 9.0))
    quiet_mac.answers = answers
    yield quiet_mac
    for name in ("quiet_mac", "loadtest"):
        sys.modules.pop(name, None)


def test_a_quiet_mac_on_power_may_measure(mac):
    assert mac.reasons_to_wait() == []
    mac.require_quiet_mac()


def test_battery_and_low_power_mode_are_reasons_to_wait(mac):
    mac.answers["batt"] = ON_BATTERY
    mac.answers["settings"] = " lowpowermode         1"
    assert mac.reasons_to_wait() == ["it runs on battery", "low power mode is on"]


def test_a_high_load_is_refused_and_the_busy_programs_are_named(mac, monkeypatch, capsys):
    monkeypatch.setattr(mac.os, "getloadavg", lambda: (6.6, 1.0, 1.0))
    mac.answers["ps"] = (
        "  50  31.0 com.apple.Virtualization.VirtualMachine\n  71   4.0 WindowServer"
    )
    with pytest.raises(SystemExit) as stopped:
        mac.require_quiet_mac()
    assert stopped.value.code == 1
    printed = capsys.readouterr().out
    assert "load average is 6.6" in printed
    assert "com.apple.Virtualization.VirtualMachine" in printed


def test_one_program_that_fills_a_core_is_enough_to_wait(mac):
    mac.answers["ps"] = f"  50  97.5 mds_stores\n{IDLE}"
    assert mac.reasons_to_wait() == ["mds_stores uses 98% of a core"]


def test_this_script_does_not_count_itself(mac, monkeypatch):
    monkeypatch.setattr(mac.os, "getpid", lambda: 50)
    mac.answers["ps"] = f"  50  97.5 python3.13\n{IDLE}"
    assert mac.reasons_to_wait() == []


def test_a_warm_mac_has_to_wait(mac):
    mac.answers["notifyutil"] = "com.apple.system.thermalpressurelevel 2"
    assert mac.reasons_to_wait() == ["it is warm (heat level 2, normal is 0)"]


def cooling(mac, monkeypatch, levels):
    """Runs wait_until_cool on a Mac with these heat levels, and returns how long it rested."""
    clock = [0.0]

    async def rest(seconds):
        clock[0] += seconds

    monkeypatch.setattr(mac.asyncio, "sleep", rest)
    monkeypatch.setattr(mac.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(mac, "heat_level", lambda: levels.pop(0) if len(levels) > 1 else levels[0])
    asyncio.run(mac.wait_until_cool())
    return clock[0]


def test_every_run_starts_after_a_rest_and_at_the_normal_heat_level(mac, monkeypatch):
    assert cooling(mac, monkeypatch, [0]) == mac.REST_S
    assert cooling(mac, monkeypatch, [2, 1, 0]) == mac.REST_S + 2 * mac.RECHECK_S


def test_a_mac_that_stays_warm_is_not_measured(mac, monkeypatch):
    with pytest.raises(SystemExit, match="did not cool down in 10 minutes"):
        cooling(mac, monkeypatch, [1])
