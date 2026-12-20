"""CLI entry point for Comix ImgEdit."""

from __future__ import annotations

import argparse
import sys


def build_main_window():
    from comix_imgedit.core import Engine
    from comix_imgedit.io import Codec, ProjectStore
    from comix_imgedit.ui.main_window import MainWindow

    return MainWindow(engine=Engine(), codec=Codec(), store=ProjectStore())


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
    window = build_main_window()
    if args.check:
        window.close()
        return 0
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
