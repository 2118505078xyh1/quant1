"""行业分类抓取与入库。

从旧项目 ``data/fetch_industry.py``（334 行）迁移。

旧实现的问题
------------
1. **DDL 写在数据抓取模块里**（``INDUSTRY_MAP_SCHEMA`` / ``INDUSTRY_DICT_SCHEMA``），
   与 ``duckdb_database`` 的建表逻辑重复。现在统一到 :mod:`quant1.data.schema`。
2. **``assign_industry_ids`` 的编号依赖行业名排序**（已修，保留）—— 用抓取
   顺序编号会让历史回测与缓存全部失效。
3. **失败板块只记 warning 不回传** —— 调用方拿到一张缺了几个行业的表，
   完全不知道少了什么。现在返回 ``(表, 失败列表)``。

新设计
------
* :func:`fetch_industry_map` 返回 ``(DataFrame, 失败板块列表)``；
* :func:`assign_industry_ids` 保持「按名称排序编号」的稳定性；
* :func:`save_industry` 走 :func:`quant1.data.database.upsert`。
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from quant1.data import database as db
from quant1.data.schema import TABLE_INDUSTRY_DICT, TABLE_INDUSTRY_MAP
from quant1.data.sectors import UNKNOWN_SECTOR, sector_names
from quant1.data.sectors import coverage as sector_coverage

if TYPE_CHECKING:  # pragma: no cover
    pass

logger = logging.getLogger(__name__)

#: 并发线程数。东方财富会限流，8 是实测的可用上限。
DEFAULT_WORKERS = 8
#: 单板块重试次数（不含首次）。
DEFAULT_RETRIES = 2


def _require_akshare():
    """惰性导入 akshare（可选依赖）。

    Returns:
        module: akshare 模块。

    Raises:
        RuntimeError: 未安装，附带安装提示。

    Note:
        **必须惰性导入。** 数据层的其他模块（schema / database / codes）
        不该因为 akshare 没装就跑不起来 —— 旧项目把 akshare 放在模块级，
        CI 只装 ``[dev]`` 时连行业测试都跑不了。
    """
    try:
        import akshare as ak
    except ImportError as exc:  # pragma: no cover - 依赖缺失
        raise RuntimeError("需要 akshare 抓行业数据：pip install akshare") from exc
    return ak


def fetch_board_names() -> list[str]:
    """取东方财富「行业板块」全部名称。

    Returns:
        list[str]: 排序去重的板块名。

    Raises:
        RuntimeError: akshare 未安装或接口返回空表。
    """
    ak = _require_akshare()
    frame = ak.stock_board_industry_name_em()
    if frame is None or frame.empty or "板块名称" not in frame.columns:
        raise RuntimeError("东方财富行业板块列表为空（接口改版或被限流）")
    names = sorted({str(n).strip() for n in frame["板块名称"].dropna() if str(n).strip()})
    logger.info("行业板块 %d 个", len(names))
    return names


def fetch_one_board(name: str, retries: int = DEFAULT_RETRIES) -> tuple[str, pd.DataFrame | None]:
    """抓一个板块的成分股。

    Args:
        name: 板块名。
        retries: 重试次数（不含首次）。

    Returns:
        tuple: ``(板块名, 成分股表或 None)``。表含 ``代码``/``名称``。

    Note:
        **接口被限流时返回空表而不是报错** —— 必须当成失败重试，否则这个
        行业的股票会静默变成「无行业」。这是旧项目已修的问题。
    """
    import time

    ak = _require_akshare()
    last: BaseException | None = None
    for attempt in range(retries + 1):
        try:
            frame = ak.stock_board_industry_cons_em(symbol=name)
            if frame is None or frame.empty or "代码" not in frame.columns:
                raise ValueError(f"板块 {name} 返回空表")
            return name, frame
        except Exception as exc:  # noqa: BLE001 - akshare 内部异常类型不稳定
            last = exc
            if attempt < retries:
                time.sleep(1.0 + attempt)
    logger.warning("板块 %s 抓取失败（%s: %s），跳过", name, type(last).__name__, last)
    return name, None


def fetch_industry_map(workers: int = DEFAULT_WORKERS, retries: int = DEFAULT_RETRIES) -> tuple[pd.DataFrame, list[str]]:
    """抓全市场行业映射，并归并到 20 类粗行业。

    Args:
        workers: 并发线程数。
        retries: 单板块重试次数。

    Returns:
        tuple: ``(mapping, failed)``。``mapping`` 含 ``code``/``industry_name``；
        ``failed`` 是抓取失败的板块名列表。

    Raises:
        RuntimeError: 一个板块都没抓到。

    Note:
        **一只股票理论上只属于一个粗行业。** 东财偶尔有跨板块重叠，按
        **板块名排序**取第一个 —— 保证结果可复现，而不是随抓取顺序变化。
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    names = fetch_board_names()
    frames: list[pd.DataFrame] = []
    failed: list[str] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(fetch_one_board, n, retries) for n in names]
        for future in as_completed(futures):
            name, frame = future.result()
            if frame is None:
                failed.append(name)
                continue
            part = frame[["代码", "名称"]].copy()
            part["board_name"] = name
            frames.append(part)

    if not frames:
        raise RuntimeError(f"所有 {len(names)} 个板块都抓取失败，检查网络或 akshare 版本")
    if failed:
        logger.warning("%d/%d 个板块失败：%s", len(failed), len(names), ", ".join(sorted(failed)[:8]))

    merged = pd.concat(frames, ignore_index=True).rename(columns={"代码": "code", "名称": "name"})
    merged["code"] = merged["code"].astype(str).str.strip().str.zfill(6)

    from quant1.data.sectors import build_sector_map

    sector_map = build_sector_map(sorted(merged["board_name"].unique()))
    merged["industry_name"] = merged["board_name"].map(sector_map)

    merged = merged.sort_values(["code", "board_name"]).drop_duplicates("code", keep="first")
    out = merged[["code", "industry_name"]].reset_index(drop=True)

    report = sector_coverage(sorted(merged["board_name"].unique()))
    logger.info(
        "抓取完成：%d 只股票 / %d 个粗行业（板块匹配 %d/%d）",
        len(out),
        out["industry_name"].nunique(),
        report["matched"],
        report["total"],
    )
    if report["unmatched"]:
        # 有板块落到「其他」时必须暴露 —— 行业中性化会因此少一类
        from quant1.data.sectors import unmatched as _unmatched

        logger.warning("未归并的板块 %d 个：%s", report["unmatched"], _unmatched(merged["board_name"].unique())[:8])
    return out, sorted(failed)


def assign_industry_ids(mapping: pd.DataFrame, existing: dict[str, int] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """给行业分配**稳定**的整数编号。

    Args:
        mapping: ``code`` / ``industry_name`` 两列。
        existing: 已有 ``{行业名: id}``。给定时**优先复用**这些 id，
            新行业接在最大 id 之后编号。

    Returns:
        tuple: ``(industry_map, industry_dict)``。

    Note:
        **不传 ``existing`` 时编号只对「一次抓全」稳定。** 编号规则是
        「行业名排序后的名次 + 1」，所以分两次抓并 ``upsert`` 会把同一个
        行业写成两个 id：

        >>> 只抓食品饮料: id=1
        >>> 再抓三个行业: 食品饮料 id=3   # 同一个行业，id 变了

        增量抓取必须把库内已有的 ``{name: id}`` 传进来，这样旧 id 全部
        保留，只有**真正的新行业**才拿新编号。

        ``industry_id`` 用 ``int32`` —— 只有 20 类，不需要 int64。
    """
    names = sorted(mapping["industry_name"].dropna().unique())
    id_of: dict[str, int] = dict(existing or {})
    next_id = max(id_of.values(), default=0) + 1
    for name in names:
        if name not in id_of:
            id_of[name] = next_id
            next_id += 1

    out = mapping.copy()
    out["industry_id"] = out["industry_name"].map(id_of).astype("int32")
    out = out[["code", "industry_id", "industry_name"]]
    out["updated"] = pd.Timestamp.today().normalize()

    # 字典要包含**已有但本次没出现**的行业 —— 它们仍在库里，不能从字典里消失
    all_names = sorted(id_of)
    industry_dict = pd.DataFrame({"industry_id": np.array([id_of[n] for n in all_names], dtype=np.int32), "industry_name": all_names}).sort_values(
        "industry_id", ignore_index=True
    )
    return out, industry_dict


def save_industry(con, industry_map: pd.DataFrame, industry_dict: pd.DataFrame) -> dict[str, int]:
    """写入行业两张表。

    Args:
        con: 可写连接。
        industry_map: ``code``/``industry_id``/``industry_name``/``updated``。
        industry_dict: ``industry_id``/``industry_name``。

    Returns:
        dict: ``{"map": 行数, "dict": 行数}``。

    Note:
        幂等靠 :func:`quant1.data.database.upsert`。旧实现是整表 ``DELETE``
        再插 —— 中途失败就两张表不一致。
    """
    n_map = db.upsert(con, TABLE_INDUSTRY_MAP, industry_map, keys=("code",))
    n_dict = db.upsert(con, TABLE_INDUSTRY_DICT, industry_dict, keys=("industry_id",))
    return {"map": n_map, "dict": n_dict}


def load_industry_map(con) -> pd.DataFrame:
    """读行业映射。

    Args:
        con: 连接。

    Returns:
        pd.DataFrame: ``code``/``industry_id``/``industry_name``；
        表不存在或为空时返回空表。

    Note:
        表不存在返回空表而不是抛 —— 可选数据源。但记 info 让调用方看得出
        「不是没数据，是表还没建」。
    """
    if not db.table_exists_quiet(con, TABLE_INDUSTRY_MAP):
        logger.info("表 %s 不存在（还没跑过 fetch_industry），返回空表", TABLE_INDUSTRY_MAP)
        return pd.DataFrame(columns=["code", "industry_id", "industry_name"])
    return db.load_frame(con, TABLE_INDUSTRY_MAP)


def load_industry_dict(con) -> dict[str, int]:
    """读 ``{行业名: id}``。

    Args:
        con: 连接。

    Returns:
        dict[str, int]: 空表时返回 ``{}``。

    Note:
        增量抓行业时用来复用旧编号 —— 不传会让同一个行业拿到新 id。
    """
    if not db.table_exists_quiet(con, TABLE_INDUSTRY_DICT):
        return {}
    rows = db.run(con, f"SELECT industry_name, industry_id FROM {TABLE_INDUSTRY_DICT}")
    return {str(r[0]): int(r[1]) for r in rows if r[0] is not None}


def industry_id_of(con) -> dict[str, int]:
    """``{code: industry_id}`` 映射（行业中性化用）。

    Args:
        con: 连接。

    Returns:
        dict[str, int]: 代码到行业编号。
    """
    frame = load_industry_map(con)
    if frame.empty:
        return {}
    return {str(r["code"]): int(r["industry_id"]) for _, r in frame.iterrows() if pd.notna(r["industry_id"])}


def stale_codes(con, mapping: pd.DataFrame, table: str = "stocks_data") -> list[str]:
    """找出「库里有行情但没行业」的代码。

    Args:
        con: 连接。
        mapping: :func:`fetch_industry_map` 的结果。
        table: 行情表名。

    Returns:
        list[str]: 缺行业的代码（排序）。

    Note:
        新增股票、或某个板块抓取失败，都会导致这个不为空。
        旧项目只记 warning 不列出代码，排查时得自己写 SQL。
    """
    rows = db.run(con, f"SELECT DISTINCT code FROM {table}")
    have_quote = {str(r[0]) for r in rows if r[0]}
    have_industry = set(mapping["code"].astype(str))
    return sorted(have_quote - have_industry)


def run(con, dry_run: bool = False, workers: int = DEFAULT_WORKERS) -> dict[str, Any]:
    """完整流程：抓取 -> 归并 -> 编号 -> 入库。

    Args:
        con: 可写连接。
        dry_run: 为 ``True`` 时只抓不算不写（用于检查覆盖率）。
        workers: 并发数。

    Returns:
        dict: ``n_codes`` / ``n_industries`` / ``failed_boards`` /
        ``stray_sectors`` / ``written``。
    """
    mapping, failed = fetch_industry_map(workers=workers)
    # 读库内已有行业字典 —— **不传会让同一个行业拿到新 id**（见
    # assign_industry_ids 的 Note）。增量抓取的正确姿势。
    existing = load_industry_dict(con)
    industry_map, industry_dict = assign_industry_ids(mapping, existing=existing)
    expected = set(sector_names()) | {UNKNOWN_SECTOR}
    stray = sorted(set(industry_map["industry_name"]) - expected)
    report: dict[str, Any] = {
        "n_codes": len(industry_map),
        "n_industries": len(industry_dict),
        "failed_boards": failed,
        "stray_sectors": stray,
        "written": None,
    }
    if stray:  # pragma: no cover - 规则表被改坏才触发
        logger.warning("出现未声明的粗行业：%s", stray)
    if not dry_run:
        report["written"] = save_industry(con, industry_map, industry_dict)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    """命令行入口。

    Args:
        argv: 参数（``--dry-run`` / ``--workers N``）。

    Returns:
        int: 退出码。
    """
    import argparse

    parser = argparse.ArgumentParser(description="抓取东财行业分类并入库")
    parser.add_argument("--dry-run", action="store_true", help="只抓取不写库")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help="并发数")
    args = parser.parse_args(list(argv) if argv is not None else None)

    con = db.connect(read_only=args.dry_run)
    try:
        report = run(con, dry_run=args.dry_run, workers=args.workers)
    finally:
        if not args.dry_run:
            db.close_all()
    logger.info("完成：%s", report)
    return 0


__all__ = [
    "DEFAULT_RETRIES",
    "DEFAULT_WORKERS",
    "assign_industry_ids",
    "fetch_board_names",
    "fetch_industry_map",
    "fetch_one_board",
    "industry_id_of",
    "load_industry_dict",
    "load_industry_map",
    "main",
    "run",
    "save_industry",
    "stale_codes",
]
