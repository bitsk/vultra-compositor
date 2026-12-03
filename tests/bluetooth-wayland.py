#!/usr/bin/python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Pass the xr-shell-direct Rust test executable and xr-window-server as arguments."""
from contextlib import ExitStack
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time


def client():
    import gi
    gi.require_version('Gtk', '3.0')
    from gi.repository import Gtk

    window = Gtk.Window(title='Bluetooth HID fixture')
    window.set_default_size(480, 320)
    entry = Gtk.Entry()
    window.add(entry)
    clicked = False

    def button(widget, event):
        nonlocal clicked
        clicked |= event.button == 1

    def changed(widget):
        if clicked and widget.get_text() == 'a':
            (Path(os.environ['XDG_RUNTIME_DIR']) / 'input-received').touch()

    window.connect('button-press-event', button)
    entry.connect('button-press-event', button)
    entry.connect('changed', changed)
    entry.grab_focus()
    window.show_all()
    Gtk.main()


def run(seat_test, window_server):
    with TemporaryDirectory() as directory, ExitStack() as stack:
        root = Path(directory)
        env = dict(os.environ, XDG_RUNTIME_DIR=directory, XR_HID_TEST_RUNTIME=directory,
                   WAYLAND_DISPLAY='hid-test', GDK_BACKEND='wayland', GTK_IM_MODULE='simple',
                   GIO_USE_VFS='local', NO_AT_BRIDGE='1')

        def start(*args):
            proc = stack.enter_context(subprocess.Popen(args, env=env))
            stack.callback(proc.terminate)
            return proc

        def wait_for(name, proc):
            deadline = time.monotonic() + 4
            while not (root / name).is_socket():
                if proc.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError(f'private {name} socket unavailable')
                time.sleep(.03)

        seat = start(seat_test, 'bluetooth_seat_reaches_wayland_client', '--include-ignored')
        wait_for('scene.sock', seat)
        server = start(window_server, '--socket-name', env['WAYLAND_DISPLAY'], '--shell-socket', root / 'scene.sock')
        wait_for(env['WAYLAND_DISPLAY'], server)
        start(sys.executable, __file__, '--client')
        if seat.wait(timeout=25) or not (root / 'input-received').exists():
            raise RuntimeError('private window did not receive the mouse click and typed character')


if __name__ == '__main__':
    if sys.argv[1:] == ['--client']:
        client()
    else:
        run(*sys.argv[1:])
