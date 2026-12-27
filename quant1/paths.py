"""全项目**唯一**的路径来源。

所有模块一律从这里取路径，**禁止**在业务代码里写死绝对路径
或自己拼 ``../data`` —— 那会让「换一台机器就跑不起来」变成常态。

数据根目录可用环境变量 ``QUANT1_DATA_DIR`` 覆盖：

.. code-block:: bash

    export QUANT1_DATA_DIR=/mnt/quant_data      # Linux / macOS
    set QUANT1_DATA_DIR=D:\\quant_data          # Windows cmd
    $env:QUANT1_DATA_DIR = "D:\\quant_data"     # PowerShell

覆盖的动机是**数据与代码分离**：行情 parquet + DuckDB 往往有数十 GB
（实测 757MB 库 + 1900+ 份 parquet），放在代码仓库里会让 ``git status``、
备份、多机同步都变难。

为什么不改成函数
----------------
路径是常量，全仓有上百处 ``from quant1.paths import stocks_database``。
改成函数调用会波及所有调用点，且失去「一个名字就是一条路径」的简洁性。

模块级只读 ``os.environ`` 并拼 ``Path``，**不碰文件系统、不发请求、不建目录** ——
所以仓库卫生测试对「模块级副作用」的禁令不覆盖本模块。

默认位置的推导
--------------
默认值向上寻找含 ``quant_data.duckdb`` 的 ``data/`` 目录（兼容 worktree 布局），
不写死任何盘符或用户名；仍可用 ``QUANT1_DATA_DIR`` 环境变量覆盖。
"""

from __future__ import annotations

import os
from pathlib import Path

#: 数据根目录的环境变量名。
DATA_ROOT_ENV = "QUANT1_DATA_DIR"

def _default_data_dir() -> str:
    """默认数据目录：向上寻找含 ``quant_data.duckdb`` 的 ``data/`` 目录（兼容 worktree）。"""
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "data"
        if (candidate / "quant_data.duckdb").exists():
            return str(candidate)
    return str(here.parents[3] / "data")


#: 默认数据根目录（向上查找 data/，兼容 worktree）。
DEFAULT_DATA_ROOT = _default_data_dir()


def resolve_data_root() -> Path:
    """按环境变量或默认位置确定数据根目录。

    Returns:
        Path: 数据根目录的绝对路径。

    Note:
        **环境变量为空串时视为未设置。** ``os.environ.get`` 会返回 ``""``，
        而 ``Path("")`` 得到的是**当前目录** —— 那是个很难排查的静默错位：
        所有数据文件会散落在「你碰巧运行的目录」里。
    """
    override = os.environ.get(DATA_ROOT_ENV, "").strip()
    if override:
        return Path(override).expanduser().resolve()
    return Path(DEFAULT_DATA_ROOT)


def project_root() -> Path:
    """本项目（``quant1`` 包）的仓库根目录。

    Returns:
        Path: ``<repo>``，即 ``quant1/`` 的上一级。
    """
    return Path(__file__).resolve().parent.parent


#: 数据根目录。
project_data_path = resolve_data_root()
#: 行情 parquet 目录。
stocks_data_path = project_data_path / "stocks_data"
#: 财务 parquet 目录。
stocks_data_finance_path = project_data_path / "stocks_data_finance"
#: DuckDB 文件。
stocks_database_path = project_data_path / "quant_data.duckdb"
#: 输出目录。
outputs_path = project_data_path / "outputs"


def file_size_mb(path: str | Path) -> float:
    """返回文件体积（MiB）；文件不存在时返回 ``0.0``。

    Args:
        path: 文件路径。

    Returns:
        float: 文件体积（MiB，按 1024 进制）。

    Note:
        维护脚本在裁剪 / 重建前后都要报告体积。``Path.stat()`` 在文件不存在
        时会抛 ``FileNotFoundError``，所以先 ``exists()`` 再 ``stat()``。
        这个「缺失即 0」的口径由多个维护脚本共用，避免各自复制一份实现。
    """
    p = Path(path)
    return p.stat().st_size / 1024 / 1024 if p.exists() else 0.0


__all__ = [
    "DEFAULT_DATA_ROOT",
    "DATA_ROOT_ENV",
    "file_size_mb",
    "outputs_path",
    "project_data_path",
    "project_root",
    "resolve_data_root",
    "stocks_data_finance_path",
    "stocks_data_path",
    "stocks_database_path",
]
