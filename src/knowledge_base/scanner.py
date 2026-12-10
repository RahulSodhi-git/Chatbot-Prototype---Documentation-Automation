from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

from .config import KnowledgeConfig


class DocumentScanner:
    """Safely discovers supported files without following links or changing sources."""

    def __init__(self, config: KnowledgeConfig) -> None:
        self.config = config

    def scan(self, root: Path) -> Iterator[Path]:
        root = root.expanduser().resolve()
        if not root.exists():
            raise FileNotFoundError(root)
        if root.is_file():
            if self._is_allowed_file(root):
                yield root
            return

        yielded = 0
        for current, directories, filenames in os.walk(root, followlinks=False):
            directories[:] = [
                name
                for name in directories
                if name.casefold() not in self.config.excluded_directories
                and not (Path(current) / name).is_symlink()
            ]
            for filename in filenames:
                path = Path(current) / filename
                if self._is_allowed_file(path):
                    yield path
                    yielded += 1
                    if yielded >= self.config.maximum_files:
                        return

    def _is_allowed_file(self, path: Path) -> bool:
        if path.is_symlink() or not path.is_file():
            return False
        if path.name.casefold() in self.config.excluded_filenames:
            return False
        if path.suffix.casefold() not in self.config.allowed_extensions:
            return False
        try:
            return path.stat().st_size <= self.config.maximum_file_bytes
        except OSError:
            return False

