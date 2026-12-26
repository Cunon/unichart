# PyInstaller recipe for a one-file unichart.exe. See README.md in this folder.
import os
import sys

from PyInstaller.utils.hooks import (collect_data_files, collect_submodules,
                                     copy_metadata)

ROOT = os.path.dirname(SPECPATH)

# Code typed in the explorer's terminal, and readers for other file types, can
# import modules that unichart itself never does, and nothing can be installed
# into an exe: carry the standard library and the usual scipy file readers.
SKIP = {'antigravity', 'this', 'idlelib', 'turtledemo', 'ensurepip', 'test',
        'lib2to3'}
stdlib = [m for m in sys.stdlib_module_names
          if m not in SKIP and not m.startswith('_')]

a = Analysis(
    [os.path.join(SPECPATH, 'launcher.py')],
    pathex=[ROOT],
    datas=[
        # Next to the package, where a source checkout has it: the explorer's
        # Gallery link and --gallery look there.
        (os.path.join(ROOT, 'gallery', 'index.html'), 'gallery'),
        *copy_metadata('unichart'),                       # for --version
        *collect_data_files('kaleido'),
        *collect_data_files('choreographer'),
    ],
    hiddenimports=[
        *collect_submodules('unichart'),
        *stdlib,
        'openpyxl', 'xlrd', 'pyarrow.parquet', 'kaleido',
        'scipy.io', 'scipy.optimize', 'scipy.signal',
        'statsmodels.nonparametric.smoothers_lowess',
    ],
    excludes=['pytest', 'pip', 'setuptools', 'PyInstaller', 'matplotlib'],
)
# Part of Windows 10 and later. Left in, a build made under Wine would carry
# Wine's stand-ins for them.
a.binaries = [b for b in a.binaries
              if not os.path.basename(b[0].replace('\\', '/')).lower()
              .startswith(('api-ms-win-', 'ucrtbase'))]
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, a.binaries, a.datas, name='unichart',
          console=True, upx=False)
