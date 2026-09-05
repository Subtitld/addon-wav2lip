# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for the Subtitld Wav2Lip (offline lip-sync) add-on.

Produces `dist/wav2lip-addon/` — a self-contained --onedir bundle holding the
launcher binary (`wav2lip-addon[.exe]`) plus the bundled onnxruntime / OpenCV /
librosa runtimes. No system Python, no torch, no tensorflow.

Run from the addon root:

    pyinstaller pyinstaller.spec --noconfirm

The release workflow zips `dist/wav2lip-addon/` together with manifest.json /
LICENSE / README.md into the platform-tagged archive that Subtitld's
AddonsDialog installs.
"""

# ruff: noqa: F821  # PyInstaller injects Analysis/PYZ/EXE/COLLECT at runtime.

from __future__ import annotations

import os
from pathlib import Path

from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
)

SPEC_ROOT = Path(SPECPATH).resolve()

# onnxruntime / OpenCV / soundfile / llvmlite ship compiled extension modules and
# shared libraries next to their Python packages; collect them explicitly so the
# frozen bundle can import and load them. librosa pulls in numba/llvmlite,
# scikit-learn (sklearn), soundfile and audioread at runtime.
binaries = (
    collect_dynamic_libs('onnxruntime')
    + collect_dynamic_libs('cv2')
    + collect_dynamic_libs('soundfile')
    + collect_dynamic_libs('llvmlite')
    + collect_dynamic_libs('sklearn')
)

# librosa and soundfile carry data files (version markers, bundled libsndfile).
datas = (
    collect_data_files('librosa')
    + collect_data_files('soundfile')
    + collect_data_files('sklearn')
)

hiddenimports = (
    ['onnxruntime', 'cv2', 'numpy', 'scipy', 'scipy.signal']
    + collect_submodules('onnxruntime')
    + collect_submodules('librosa')
    + collect_submodules('sklearn')
    + collect_submodules('numba')
    + collect_submodules('llvmlite')
    + ['soundfile', 'audioread', 'pooch', 'lazy_loader', 'decorator', 'joblib']
)

a = Analysis(
    [str(SPEC_ROOT / 'wav2lip_addon' / '__main__.py')],
    pathex=[str(SPEC_ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        # The add-on speaks stdio JSON only — no GUI, no torch, no tensorflow.
        'torch', 'torchvision', 'tensorflow',
        'PySide6', 'PyQt6', 'PyQt5', 'PySide2',
        'tkinter', 'Tkinter', '_tkinter',
        'matplotlib', 'pandas',
        'IPython', 'notebook',
    ],
    noarchive=False,
)


# Strip the bundled libexpat: PyInstaller copies the build host's copy, which on
# modern Ubuntu is linked against expat >= 2.6 (exposes
# XML_SetReparseDeferralEnabled). Older systems lack that symbol and libpython
# then fails to load. Removing our copy lets the dynamic linker use the system
# expat (present on every distro). No-op on macOS / Windows.
def _drop_bundled_libexpat(entries):
    keep = []
    for entry in entries:
        base = os.path.basename(entry[0] if entry else '')
        if base.startswith('libexpat.so') or base.startswith('libexpat.dylib'):
            continue
        keep.append(entry)
    return keep


a.binaries = _drop_bundled_libexpat(a.binaries)

pyz = PYZ(a.pure, a.zipped_data)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='wav2lip-addon',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,  # stdio protocol — no window.
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name='wav2lip-addon',
)
