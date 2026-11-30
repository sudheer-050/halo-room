# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import collect_submodules
from PyInstaller.utils.hooks import collect_all

datas = [('C:/Users/gsudh/Projects/halo-room/packaging/app.ico', '.'), ('C:/Users/gsudh/Projects/halo-room/static', 'static'), ('C:/Users/gsudh/Projects/halo-room/halo/stem_worker.py', 'halo'), ('C:/Users/gsudh/Projects/halo-room/stems_lib', 'stems_lib')]
binaries = []
hiddenimports = ['pystray._win32', 'comtypes.stream']
hiddenimports += collect_submodules('halo')
hiddenimports += collect_submodules('winrt')
hiddenimports += collect_submodules('uvicorn')
tmp_ret = collect_all('webview')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]


a = Analysis(
    ['launcher.py'],
    pathex=['C:/Users/gsudh/Projects/halo-room'],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['torch', 'matplotlib', 'pytest', 'IPython'],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='Halo Room',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=['C:/Users/gsudh/Projects/halo-room/packaging/app.ico'],
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='Halo Room',
)
