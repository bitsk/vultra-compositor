#!/usr/bin/python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Pass xr-shell-direct's test binary, xr-window-server and optionally --dialog and --x11.

Run the X11 case with private X sockets and an isolated network namespace.
"""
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
    gi.require_version('Gdk', '3.0')
    from gi.repository import Gdk, GLib, Gtk

    window = Gtk.Window(title='Bluetooth HID fixture')
    window.set_default_size(480, 320)
    dialog = 'XR_HID_TEST_DIALOG' in os.environ
    target = Gtk.Window(title='Transient entry', transient_for=window) if dialog else window
    if dialog:
        target.set_default_size(300, 180)
    entry = Gtk.Entry()
    target.add(entry)
    clicked = False

    def button(widget, event):
        nonlocal clicked
        clicked |= event.button == 1

    def changed(widget):
        if clicked and widget.get_text() == 'a':
            name = 'dialog-input' if dialog else 'input-received'
            (Path(os.environ['XDG_RUNTIME_DIR']) / name).touch()

    def escape(widget, event):
        if dialog and event.keyval == Gdk.KEY_Escape:
            target.destroy()
            (Path(os.environ['XDG_RUNTIME_DIR']) / 'input-received').touch()
            return True
        return False

    target.connect('key-press-event', escape)
    target.connect('button-press-event', button)
    entry.connect('button-press-event', button)
    entry.connect('changed', changed)
    entry.grab_focus()
    window.show_all()
    if dialog:
        GLib.timeout_add(350, target.show_all)
    Gtk.main()


def run(seat_test, window_server, *options):
    with TemporaryDirectory() as directory, ExitStack() as stack:
        root = Path(directory)
        env = dict(os.environ, XDG_RUNTIME_DIR=directory, XR_HID_TEST_RUNTIME=directory,
                   WAYLAND_DISPLAY='hid-test', GDK_BACKEND='wayland', GTK_IM_MODULE='simple',
                   GIO_USE_VFS='local', NO_AT_BRIDGE='1')

        if '--dialog' in options:
            env['XR_HID_TEST_DIALOG'] = '1'

        def start(*args, **kwargs):
            proc = stack.enter_context(subprocess.Popen(args, env=env, **kwargs))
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
        command = [window_server, '--socket-name', env['WAYLAND_DISPLAY'], '--shell-socket', root / 'scene.sock']
        if '--x11' in options:
            log = root / 'window-server.log'
            output = stack.enter_context(log.open('wb'))
            server = start(*command, '--xwayland=shm', stdout=output)
            deadline = time.monotonic() + 8
            while True:
                display = next((line.split('=', 1)[1] for line in log.read_text().splitlines()
                                if line.startswith('XR_XWAYLAND_DISPLAY=')), None)
                if display:
                    env.update(GDK_BACKEND='x11', DISPLAY=display)
                    break
                if server.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError('private Xwayland unavailable')
                time.sleep(.03)
        else:
            server = start(*command)
        wait_for(env['WAYLAND_DISPLAY'], server)
        start(sys.executable, __file__, '--client')
        if seat.wait(timeout=25) or not (root / 'input-received').exists():
            raise RuntimeError('private window did not receive the mouse click and typed character')


if __name__ == '__main__':
    if sys.argv[1:] == ['--client']:
        client()
    else:
        run(*sys.argv[1:])
