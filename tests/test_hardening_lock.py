import json
import os
import subprocess
import sys
import textwrap
import time

import pytest

from nse_trader.lock import AlreadyRunning, InstanceLock


def test_second_instance_is_refused_and_told_who_holds_the_lock(tmp_path):
    p = tmp_path / "run.lock"
    with InstanceLock(p, label="paper"):
        with pytest.raises(AlreadyRunning) as e:
            InstanceLock(p).acquire()
        assert str(os.getpid()) in str(e.value) and "paper" in str(e.value)


def test_lock_is_released_on_exit_so_the_next_run_can_start(tmp_path):
    p = tmp_path / "run.lock"
    with InstanceLock(p):
        pass
    with InstanceLock(p):  # no stale lock
        pass


def test_lock_file_is_owner_only_and_records_the_holder(tmp_path):
    p = tmp_path / "sub" / "run.lock"
    with InstanceLock(p, label="live"):
        assert oct(os.stat(p).st_mode & 0o777) == "0o600"
        d = json.loads(p.read_text())
        assert d["pid"] == os.getpid() and d["label"] == "live"


def test_a_crashed_process_cannot_leave_a_stale_lock(tmp_path):
    """The OS drops the lock when the holder dies, even on kill -9."""
    p = tmp_path / "run.lock"
    code = textwrap.dedent(f"""
        import sys, time
        sys.path.insert(0, {str(os.path.join(os.path.dirname(__file__), '..', 'src'))!r})
        from nse_trader.lock import InstanceLock
        InstanceLock({str(p)!r}, 'child').acquire()
        print('locked', flush=True)
        time.sleep(60)
    """)
    child = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    try:
        assert child.stdout.readline().strip() == "locked"
        with pytest.raises(AlreadyRunning, match=f"pid {child.pid}"):
            InstanceLock(p).acquire()  # held by a real second process
        child.kill()  # kill -9 style: no cleanup code runs
        child.wait(5)
        deadline = time.time() + 5
        while True:
            try:
                InstanceLock(p).acquire().release()
                break
            except AlreadyRunning:
                assert time.time() < deadline, "lock was not released after the holder died"
                time.sleep(0.05)
    finally:
        if child.poll() is None:
            child.kill()
