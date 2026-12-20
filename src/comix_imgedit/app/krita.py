"""Krita discovery, external process launching, and atomic-save piece file watcher."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from PySide6.QtCore import QFileSystemWatcher, QObject, QTimer, Signal


def detect_krita_path() -> Path | None:
    """Auto-detect Krita executable across configured/standard Windows roots and PATH."""
    candidates: list[Path] = []

    env_override = os.environ.get("COMIX_KRITA_PATH")
    if env_override:
        candidates.append(Path(env_override))

    candidates.extend(
        [
            Path(r"B:\apps\Krita\bin\krita.exe"),
            Path(r"B:\apps\Krita\krita.exe"),
            Path(r"C:\Program Files\Krita (x64)\bin\krita.exe"),
        ]
    )

    prog_files = Path(r"C:\Program Files")
    if prog_files.is_dir():
        candidates.extend(sorted(prog_files.glob("Krita*/bin/krita.exe")))

    local_appdata = os.environ.get("LOCALAPPDATA")
    if local_appdata:
        local_programs = Path(local_appdata) / "Programs"
        if local_programs.is_dir():
            candidates.extend(sorted(local_programs.glob("Krita*/bin/krita.exe")))

    which_krita = shutil.which("krita")
    if which_krita:
        candidates.append(Path(which_krita))

    for path in candidates:
        try:
            if path.is_file():
                return path
        except OSError:
            continue
    return None


def launch_krita(krita_path: Path | str, file_path: Path | str) -> subprocess.Popen[bytes]:
    """Launch Krita asynchronously with a clean Qt environment (no Qt6/offscreen leakage)."""
    exe = Path(krita_path)
    target = Path(file_path)
    env = os.environ.copy()
    for key in ("QT_QPA_PLATFORM", "QT_QPA_FONTDIR", "QT_PLUGIN_PATH", "QML2_IMPORT_PATH"):
        env.pop(key, None)
    return subprocess.Popen([str(exe), str(target)], env=env)


class PieceFileWatcher(QObject):
    """Watches an exported piece PNG across atomic temp-file + rename saves (300 ms debounce)."""

    file_saved = Signal(str)

    def __init__(
        self,
        file_path: Path | str | None = None,
        *,
        debounce_ms: int = 300,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._debounce_ms = debounce_ms
        self._target_path: Path | None = None
        self._baseline_stat: tuple[int, int] | None = None
        self._direct_file_event = False

        self._watcher = QFileSystemWatcher(self)
        self._watcher.fileChanged.connect(self._on_file_changed)
        self._watcher.directoryChanged.connect(self._on_directory_changed)

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._on_debounce_timeout)

        if file_path is not None:
            self.watch(file_path)

    @property
    def watched_file(self) -> Path | None:
        return self._target_path

    def watch(self, file_path: Path | str) -> None:
        """Start watching ``file_path`` and its parent directory."""
        self.stop()
        target = Path(file_path).resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        self._target_path = target
        self._baseline_stat = self._read_stat(target)
        self._direct_file_event = False

        self._watcher.addPath(str(target.parent))
        if target.is_file():
            self._watcher.addPath(str(target))

    def stop(self) -> None:
        """Stop debounce timer and clear all filesystem watches."""
        self._timer.stop()
        files = self._watcher.files()
        if files:
            self._watcher.removePaths(files)
        dirs = self._watcher.directories()
        if dirs:
            self._watcher.removePaths(dirs)
        self._target_path = None
        self._baseline_stat = None
        self._direct_file_event = False

    def _on_file_changed(self, _changed_path: str) -> None:
        if self._target_path is None:
            return
        self._direct_file_event = True
        self._reattach_file_watch()
        self._timer.start(self._debounce_ms)

    def _on_directory_changed(self, _dir_path: str) -> None:
        if self._target_path is None:
            return
        was_watched = str(self._target_path) in self._watcher.files()
        self._reattach_file_watch()
        current_stat = self._read_stat(self._target_path)
        if current_stat is not None and (
            current_stat != self._baseline_stat or not was_watched
        ):
            self._timer.start(self._debounce_ms)

    def _reattach_file_watch(self) -> None:
        if self._target_path is None:
            return
        target_str = str(self._target_path)
        if self._target_path.is_file() and target_str not in self._watcher.files():
            self._watcher.addPath(target_str)

    def _on_debounce_timeout(self) -> None:
        target = self._target_path
        if target is None:
            return
        self._reattach_file_watch()
        current_stat = self._read_stat(target)
        if current_stat is None:
            return
        _mtime_ns, size = current_stat
        if size <= 0:
            return
        if not self._direct_file_event and current_stat == self._baseline_stat:
            return
        try:
            with target.open("rb") as fh:
                chunk = fh.read(16)
            if not chunk:
                return
        except OSError:
            return

        self._baseline_stat = current_stat
        self._direct_file_event = False
        self.file_saved.emit(str(target))

    @staticmethod
    def _read_stat(path: Path) -> tuple[int, int] | None:
        try:
            if not path.is_file():
                return None
            st = path.stat()
            return (st.st_mtime_ns, st.st_size)
        except OSError:
            return None
