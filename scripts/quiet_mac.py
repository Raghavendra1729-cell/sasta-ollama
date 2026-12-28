"""Refuses to measure while something else on this Mac would change the numbers, and waits
between two runs until the Mac has cooled down."""

import asyncio
import os
import re
import time

from loadtest import run_command

MAX_LOAD = 3.0  # average over the last minute, on 8 cores
BUSY_PERCENT = 50  # of one core
NAMED = 5

REST_S = 20
RECHECK_S = 5
LONGEST_WAIT_S = 600


def heat_level():
    """What macOS says about the heat: 0 is normal, from 1 on it may slow the Mac down."""
    return int(run_command("notifyutil", "-g", "com.apple.system.thermalpressurelevel").split()[-1])


async def wait_until_cool():
    """This laptop has no fan, so every run would start warmer than the one before it."""
    deadline = time.monotonic() + LONGEST_WAIT_S
    await asyncio.sleep(REST_S)
    while heat_level() > 0:
        if time.monotonic() > deadline:
            raise SystemExit(f"The Mac did not cool down in {LONGEST_WAIT_S // 60} minutes.")
        await asyncio.sleep(RECHECK_S)


def busiest_programs():
    """What uses the most CPU right now, as (percent of one core, name). Not this script."""
    programs = []
    for line in run_command("ps", "-Aceo", "pid=,pcpu=,comm=", "-r").splitlines():
        pid, percent, name = line.split(None, 2)
        if int(pid) != os.getpid():
            programs.append((float(percent), name))
    return programs[:NAMED]


def reasons_to_wait():
    reasons = []
    if "AC Power" not in run_command("pmset", "-g", "batt"):
        reasons.append("it runs on battery")
    if re.search(r"lowpowermode\s+1", run_command("pmset", "-g")):
        reasons.append("low power mode is on")
    heat = heat_level()
    if heat > 0:
        reasons.append(f"it is warm (heat level {heat}, normal is 0)")
    load = os.getloadavg()[0]
    if load > MAX_LOAD:
        reasons.append(f"the load average is {load:.1f}, and the limit is {MAX_LOAD:.0f}")
    for percent, name in busiest_programs():
        if percent > BUSY_PERCENT:
            reasons.append(f"{name} uses {percent:.0f}% of a core")
    return reasons


def require_quiet_mac():
    reasons = reasons_to_wait()
    if not reasons:
        return
    print(f"This Mac is not quiet enough to measure: {', '.join(reasons)}.")
    print("Programs that use the most CPU, in percent of one core:")
    for percent, name in busiest_programs():
        print(f"  {percent:5.1f}  {name}")
    raise SystemExit(1)
