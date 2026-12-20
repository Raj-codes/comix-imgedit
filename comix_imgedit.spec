# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller one-folder spec for Comix ImgEdit (Windows offline prototype)."""

from pathlib import Path

ROOT = Path(SPECPATH).resolve()

a = Analysis(
    [str(ROOT / "src" / "comix_imgedit" / "__main__.py")],
    pathex=[str(ROOT / "src")],
    binaries=[],
    datas=[
        (
            str(ROOT / "docs" / "schema" / "manifest.v1.schema.json"),
            "docs/schema",
        ),
    ],
    hiddenimports=[
        "png",
        "jsonschema",
        "jsonschema_specifications",
        "referencing",
        "rpds",
        "PIL.PngImagePlugin",
        "PIL.JpegImagePlugin",
        "numpy",
        "PySide6.QtCore",
        "PySide6.QtGui",
        "PySide6.QtWidgets",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["pytest", "hypothesis", "ruff", "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets"],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="comix_imgedit",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="comix_imgedit",
)
