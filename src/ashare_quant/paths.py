"""定位仓库根目录与运行时数据目录。"""

from __future__ import annotations

import os
from pathlib import Path


def repo_root() -> Path:
    env = os.environ.get("ASHARE_QUANT_HOME")
    if env:
        return Path(env).expanduser().resolve()
    here = Path(__file__).resolve()
    for candidate in here.parents:
        if (candidate / "pyproject.toml").exists() and (candidate / "src").exists():
            return candidate
    return Path.cwd().resolve()


def fixture_dir() -> Path:
    env = os.environ.get("ASHARE_FIXTURES")
    if env:
        return Path(env).expanduser().resolve()
    return repo_root() / "fixtures"


def store_dir() -> Path:
    return repo_root() / "data" / "store"


def runs_dir() -> Path:
    return repo_root() / "runs"
