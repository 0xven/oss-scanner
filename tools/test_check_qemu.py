#!/usr/bin/env python3
# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for guest terminal winsize polling in tools/check_qemu.py."""
import contextlib
import os
import pathlib
import select
import socket
import struct
import sys
import tempfile
import termios
import threading
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import check_qemu


class FakeJobEnv:
    """Redirect /mnt/job/* paths to a temporary directory and record winsize/shell.ready events."""

    def __init__(self, job_dir):
        self.job_dir = job_dir
        self.winsize_path = job_dir / "winsize"
        self.ready_path = job_dir / "shell.ready"
        self.events = []
        self.winsize_reads = 0
        self.ioctl_sizes = []
        self._orig_path = pathlib.Path

    def make_path_class(self):
        env = self
        orig_path = self._orig_path

        class RedirectedPath:
            def __init__(self, *args):
                raw = orig_path(*args)
                text = str(raw)
                if text.startswith("/mnt/job/"):
                    self._path = orig_path(env.job_dir, text[len("/mnt/job/") :])
                else:
                    self._path = raw

            def read_text(self, *args, **kwargs):
                if self._path == env.winsize_path:
                    env.winsize_reads += 1
                    env.events.append("winsize_read")
                return self._path.read_text(*args, **kwargs)

            def write_text(self, *args, **kwargs):
                return self._path.write_text(*args, **kwargs)

            def touch(self, *args, **kwargs):
                if self._path == env.ready_path:
                    env.events.append("shell_ready")
                return self._path.touch(*args, **kwargs)

            def exists(self):
                return self._path.exists()

        return RedirectedPath

    def fake_ioctl(self, fd, req, arg):
        if req == termios.TIOCSWINSZ:
            rows, cols, _, _ = struct.unpack("HHHH", arg)
            self.ioctl_sizes.append((rows, cols))
            self.events.append(("tiocswinsz", rows, cols))
        return 0


class InMachineWinsizeThrottleTests(unittest.TestCase):
    def _run_in_machine(self, env, term_fd, wire_fd, monotonic_fn=None, select_fn=None):
        real_os_open = os.open

        def fake_open(path, *args, **kwargs):
            if path == "/dev/ttyS1":
                return wire_fd
            return real_os_open(path, *args, **kwargs)

        stack = [
            mock.patch.object(check_qemu, "answers_dns", return_value=False),
            mock.patch.object(check_qemu, "connects", return_value=False),
            mock.patch.object(check_qemu.os, "open", side_effect=fake_open),
            mock.patch.object(check_qemu.tty, "setraw"),
            mock.patch.object(check_qemu.pty, "fork", return_value=(4242, term_fd)),
            mock.patch.object(check_qemu.os, "waitpid", return_value=(4242, 0)),
            mock.patch.object(check_qemu.fcntl, "ioctl", side_effect=env.fake_ioctl),
            mock.patch.object(check_qemu.pathlib, "Path", env.make_path_class()),
        ]
        if monotonic_fn is not None:
            stack.append(mock.patch.object(check_qemu.time, "monotonic", side_effect=monotonic_fn))
        if select_fn is not None:
            stack.append(mock.patch.object(check_qemu.select, "select", side_effect=select_fn))

        with contextlib.ExitStack() as exit_stack:
            for p in stack:
                exit_stack.enter_context(p)
            return check_qemu.in_machine("test-image")

    def test_initial_resize_before_shell_ready_and_burst_throttled(self):
        """Initial resize runs before shell.ready; a 1,000-chunk burst within interval does only 1 winsize read."""
        with tempfile.TemporaryDirectory() as tmp:
            env = FakeJobEnv(pathlib.Path(tmp))
            env.winsize_path.write_text("40 120\n")

            term_a, term_b = socket.socketpair()
            wire_a, wire_b = socket.socketpair()

            chunks = 1000
            chunk_size = 64
            received = bytearray()
            chunk_ack = threading.Event()

            def drain_wire():
                expected = chunk_size
                while True:
                    data = wire_b.recv(65536)
                    if not data:
                        break
                    received.extend(data)
                    if len(received) >= expected:
                        expected += chunk_size
                        chunk_ack.set()

            def feed_terminal():
                payload = b"a" * chunk_size
                while not env.ready_path.exists():
                    threading.Event().wait(0.001)
                for _ in range(chunks):
                    chunk_ack.clear()
                    term_b.sendall(payload)
                    chunk_ack.wait(timeout=5)
                term_b.shutdown(socket.SHUT_WR)

            drainer = threading.Thread(target=drain_wire, daemon=True)
            feeder = threading.Thread(target=feed_terminal, daemon=True)
            drainer.start()
            feeder.start()

            # Monotonic clock stays within RESIZE_POLL_INTERVAL for the whole burst.
            now = 100.0
            try:
                rc = self._run_in_machine(env, term_a.fileno(), wire_a.fileno(), monotonic_fn=lambda: now)
            finally:
                wire_a.close()
                term_a.close()
                drainer.join(timeout=5)
                feeder.join(timeout=5)
                wire_b.close()
                term_b.close()

            self.assertEqual(rc, 0)
            self.assertEqual(env.winsize_reads, 1)
            self.assertEqual(env.ioctl_sizes, [(40, 120)])
            self.assertEqual(
                env.events[:3],
                ["winsize_read", ("tiocswinsz", 40, 120), "shell_ready"],
            )
            self.assertTrue(received.startswith(b"a" * (chunks * chunk_size)))
            self.assertIn(b"[the shell ended: the machine is powering off]", received)

    def test_resize_applies_after_interval_and_on_select_timeout(self):
        """TIOCSWINSZ updates once RESIZE_POLL_INTERVAL elapses or when select() times out."""
        with tempfile.TemporaryDirectory() as tmp:
            env = FakeJobEnv(pathlib.Path(tmp))
            env.winsize_path.write_text("24 80\n")

            term_a, term_b = socket.socketpair()
            wire_a, wire_b = socket.socketpair()

            clock = [10.0]
            real_select = select.select
            step = [0]

            def controlled_select(rlist, wlist, xlist, timeout):
                step[0] += 1
                if step[0] == 1:
                    # Active chunk before interval: should NOT trigger resize even if winsize changed.
                    env.winsize_path.write_text("30 100\n")
                    term_b.sendall(b"chunk1")
                    clock[0] = 10.0 + check_qemu.RESIZE_POLL_INTERVAL / 2
                    return real_select(rlist, wlist, xlist, timeout)
                if step[0] == 2:
                    # Active chunk after interval: SHOULD trigger resize to 30x100.
                    term_b.sendall(b"chunk2")
                    clock[0] = 10.0 + check_qemu.RESIZE_POLL_INTERVAL
                    return real_select(rlist, wlist, xlist, timeout)
                if step[0] == 3:
                    # Idle select() timeout (not ready) before next interval: SHOULD still trigger resize to 50x140.
                    env.winsize_path.write_text("50 140\n")
                    clock[0] += check_qemu.RESIZE_POLL_INTERVAL / 4
                    return ([], [], [])
                if step[0] == 4:
                    # Close terminal to exit loop.
                    term_b.shutdown(socket.SHUT_WR)
                    return real_select(rlist, wlist, xlist, timeout)
                return real_select(rlist, wlist, xlist, timeout)

            received = bytearray()

            def drain_wire():
                while True:
                    data = wire_b.recv(65536)
                    if not data:
                        break
                    received.extend(data)

            drainer = threading.Thread(target=drain_wire, daemon=True)
            drainer.start()

            try:
                rc = self._run_in_machine(
                    env,
                    term_a.fileno(),
                    wire_a.fileno(),
                    monotonic_fn=lambda: clock[0],
                    select_fn=controlled_select,
                )
            finally:
                wire_a.close()
                term_a.close()
                drainer.join(timeout=5)
                wire_b.close()
                term_b.close()

            self.assertEqual(rc, 0)
            self.assertEqual(env.winsize_reads, 3)
            self.assertEqual(env.ioctl_sizes, [(24, 80), (30, 100), (50, 140)])
            self.assertIn(b"chunk1chunk2", received)

    def test_unreadable_or_malformed_winsize_still_throttled(self):
        """Transient OSError/ValueError in resize() still advances last_resize and recovers next interval."""
        with tempfile.TemporaryDirectory() as tmp:
            env = FakeJobEnv(pathlib.Path(tmp))
            # Start with malformed winsize content.
            env.winsize_path.write_text("corrupt\n")

            term_a, term_b = socket.socketpair()
            wire_a, wire_b = socket.socketpair()

            clock = [50.0]
            real_select = select.select
            step = [0]

            def controlled_select(rlist, wlist, xlist, timeout):
                step[0] += 1
                if step[0] in (1, 2):
                    # Within interval: should NOT retry malformed winsize.
                    term_b.sendall(b"x")
                    clock[0] += 0.05
                    return real_select(rlist, wlist, xlist, timeout)
                if step[0] == 3:
                    # Interval elapsed, fix winsize: should recover and apply TIOCSWINSZ.
                    env.winsize_path.write_text("36 110\n")
                    term_b.sendall(b"y")
                    clock[0] = 50.0 + check_qemu.RESIZE_POLL_INTERVAL
                    return real_select(rlist, wlist, xlist, timeout)
                term_b.shutdown(socket.SHUT_WR)
                return real_select(rlist, wlist, xlist, timeout)

            def drain_wire():
                while wire_b.recv(65536):
                    pass

            drainer = threading.Thread(target=drain_wire, daemon=True)
            drainer.start()

            try:
                rc = self._run_in_machine(
                    env,
                    term_a.fileno(),
                    wire_a.fileno(),
                    monotonic_fn=lambda: clock[0],
                    select_fn=controlled_select,
                )
            finally:
                wire_a.close()
                term_a.close()
                drainer.join(timeout=5)
                wire_b.close()
                term_b.close()

            self.assertEqual(rc, 0)
            # 1 initial read (malformed) + 1 read after interval (recovered).
            self.assertEqual(env.winsize_reads, 2)
            self.assertEqual(env.ioctl_sizes, [(36, 110)])


if __name__ == "__main__":
    unittest.main()
