"""Entry point of the standalone ``unichart.exe``.

The same as the ``unichart`` command, except when it is started the way an app
is: double-clicked, or with data files dropped on its icon. Then the explorer
opens in its own window rather than a browser tab, and an error waits for a key
so that the console does not close before it can be read. Any option on the
command line (``unichart.exe runs.csv --info``) turns both off.
"""

import multiprocessing
import sys


def main():
    # Redirected to a file, output uses the Windows code page, which lacks some
    # of the characters unichart prints: show '?' rather than fail.
    for stream in (sys.stdout, sys.stderr):
        if stream is not None:
            stream.reconfigure(errors='replace')

    args = sys.argv[1:]
    as_app = not any(a.startswith('-') for a in args)
    if as_app:
        print('Starting unichart... Keep this window open while you use it; '
              'closing it stops unichart.', flush=True)

    code = 1
    try:
        from unichart.cli import main as cli_main
        code = cli_main([*args, '--app'] if as_app else args)
    except Exception:                                     # noqa: BLE001
        import traceback
        traceback.print_exc()
    if code and as_app and sys.stdin and sys.stdin.isatty():
        input('Press Enter to close.')
    return code


if __name__ == '__main__':
    multiprocessing.freeze_support()
    sys.exit(main())
