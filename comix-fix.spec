# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller single-file spec for comix-fix.exe (Windows offline desktop app)."""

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
        (
            str(ROOT / "assets" / "comix-fix.ico"),
            "assets",
        ),
        (
            str(ROOT / "assets" / "comix-fix.png"),
            "assets",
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
    excludes=[
        "pytest",
        "hypothesis",
        "ruff",
        "mcp",
        "uvicorn",
        "starlette",
        "PySide6.QtWebEngineCore",
        "PySide6.QtWebEngineWidgets",
    ],
    noarchive=False,
)

# Exclude Conda/PATH ICU DLLs so Windows resolves native System32\icuuc.dll (Qt 6.12 requirement)
a.binaries = [
    b
    for b in a.binaries
    if not Path(b[0]).name.lower().startswith(("icuuc", "icudt", "icuin"))
]

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="comix-fix",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    runtime_tmpdir=None,
    console=False,
    icon=str(ROOT / "assets" / "comix-fix.ico"),
)
