"""CLI entry point for Comix ImgEdit."""

from __future__ import annotations

import argparse
import sys


def _build_empty_window():
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QLabel, QMainWindow, QPushButton, QVBoxLayout, QWidget

    win = QMainWindow()
    win.setWindowTitle("Comix ImgEdit")
    win.resize(1100, 720)
    win.setStyleSheet(
        "QMainWindow { background: #1e1f22; color: #e6e7eb; }"
        "QLabel { color: #b8bcc6; font-size: 14px; }"
        "QPushButton { background: #3b82f6; color: white; border: none; "
        "border-radius: 6px; padding: 10px 22px; font-size: 14px; font-weight: 600; }"
        "QPushButton:hover { background: #2563eb; }"
    )
    central = QWidget()
    layout = QVBoxLayout(central)
    layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
    layout.setSpacing(12)
    title = QLabel("Comix ImgEdit")
    title.setStyleSheet("color: #f3f4f6; font-size: 24px; font-weight: 700;")
    title.setAlignment(Qt.AlignmentFlag.AlignCenter)
    subtitle = QLabel("Drop an image here or open a file to start pixel-exact editing.")
    subtitle.setAlignment(Qt.AlignmentFlag.AlignCenter)
    open_btn = QPushButton("Open image")
    layout.addWidget(title)
    layout.addWidget(subtitle)
    layout.addWidget(open_btn, alignment=Qt.AlignmentFlag.AlignCenter)
    win.setCentralWidget(central)
    return win


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="comix-imgedit")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify Qt window construction and exit immediately.",
    )
    args = parser.parse_args(argv)

    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication(sys.argv[:1])
    window = _build_empty_window()
    if args.check:
        window.close()
        return 0
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
