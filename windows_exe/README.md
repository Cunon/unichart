# Standalone Windows exe

`unichart.spec` builds `unichart.exe`: unichart, the explorer, Python and every
dependency in one file, for 64-bit Windows 10 or later. Nothing has to be
installed to run it.

## Build

**On GitHub**, with nothing to install: open the repo's **Actions** tab, pick
**Windows exe**, press **Run workflow**, and download `unichart-exe` from the
finished run's Artifacts. It is built and tried out on a Windows machine
(`.github/workflows/windows-exe.yml`).

**On your own Windows machine**, from the repo root, with Python 3.10 or later:

```bat
py -m venv exe-env
exe-env\Scripts\activate
pip install ".[all]" pyinstaller openpyxl xlrd pyarrow
pyinstaller windows_exe\unichart.spec
```

The result is `dist\unichart.exe`. PyInstaller builds for the system it runs
on, so on Linux this needs a Windows Python running under Wine.

## Use

- Double-click it for an empty explorer, or drop data files on its icon. The
  explorer opens in its own window (Edge, Chrome, Chromium or Brave).
- The console window next to it is the program: closing it, or the explorer's
  **✕ close**, stops unichart. Closing only the explorer's window does not.
- From a command prompt it takes everything the `unichart` command does:
  `unichart.exe runs.csv --info`. With any option on the line the explorer
  opens in a browser tab, unless `--app` is one of them.

It unpacks itself to a temporary folder on every start, so it takes a few
seconds to appear. The exe is not signed: Windows SmartScreen may warn the
first time ("More info", then "Run anyway").

Packages can't be added to an exe. Code typed in the explorer's terminal can
import the standard library and what unichart itself uses (pandas, numpy,
scipy, plotly, statsmodels, pyarrow).
