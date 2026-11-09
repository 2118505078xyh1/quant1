"""仓库卫生：文档格式与行数限制。

迁移期间最容易失控的两件事：

1. **README 被写成 Python 字符串**。旧版本整个 README 是
   ``\"\"\"quant1 —— ...\"\"\"`` + ``__version__ = "0.1.0"`` —— 看起来像 Python
   文件，GitHub 上不渲染，而且 ``__version__`` 混在文档里有误导性。
   这条测试把它锁住。

2. **文档行数无上限**。README 一旦突破 500 行就会开始塞历史细节，
   而真正的历史应该在 ``MIGRATION.md``。有上限才会做取舍。
"""

from __future__ import annotations

from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

#: 文档行数上限。
DOC_LINE_LIMITS = {
    "README.md": 500,
    "MIGRATION.md": 400,
}

#: 允许出现在仓库根的 Markdown 文件。
ALLOWED_ROOT_DOCS = {"README.md", "MIGRATION.md"}


def test_readme_is_not_a_python_string() -> None:
    """README 不能是 Python 字符串字面量。

    旧版本以 ``\"\"\"`` 开头，GitHub 不渲染、且混入 ``__version__``。
    """
    text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert not text.lstrip().startswith('"""'), "README 被写成了 Python 字符串字面量"
    assert "__version__" not in text, "README 里不该有 __version__（那是 Python 代码）"


def test_readme_starts_with_h1() -> None:
    """README 以一级标题开头（GitHub 靠它渲染页面标题）。"""
    first = (REPO_ROOT / "README.md").read_text(encoding="utf-8").lstrip().splitlines()[0]
    assert first.startswith("# "), f"README 第一行应是 '# 标题'，实际: {first!r}"


@pytest.mark.parametrize(("name", "limit"), sorted(DOC_LINE_LIMITS.items()))
def test_doc_line_limit(name: str, limit: int) -> None:
    """文档行数不超上限。

    超了说明在往文档里塞细节 —— 该迁移到更专门的文档或删掉。
    """
    path = REPO_ROOT / name
    if not path.exists():
        pytest.skip(f"{name} 不存在")
    lines = len(path.read_text(encoding="utf-8").splitlines())
    assert lines <= limit, f"{name} 有 {lines} 行，超过上限 {limit}"


def test_no_stray_root_docs() -> None:
    """仓库根只放 README 与 MIGRATION。"""
    found = {p.name for p in REPO_ROOT.glob("*.md")}
    stray = found - ALLOWED_ROOT_DOCS
    assert not stray, f"仓库根有未登记 Markdown: {sorted(stray)}"


def test_migration_has_status_markers() -> None:
    """MIGRATION.md 用 ``[x]`` / ``[ ]`` / ``[-]`` 标记状态。

    没有标记就无法机读进度，也就无法判断「能不能删旧项目」。
    """
    text = (REPO_ROOT / "MIGRATION.md").read_text(encoding="utf-8")
    assert "`[x]`" in text
    assert "`[-]`" in text or "`[ ]`" in text


def test_migration_has_no_pending_files() -> None:
    """**迁移已全部结案**：表格里不应再留 ``[ ]``。

    这是「能不能删旧项目」的机读判据。新增待迁移项时这条会变红 ——
    那时应同时更新 README 的「继续迁移」一节，而不是先把这条改绿。
    """
    text = (REPO_ROOT / "MIGRATION.md").read_text(encoding="utf-8")
    pending = [line for line in text.splitlines() if line.startswith("| `[ ]`")]
    assert not pending, f"仍有 {len(pending)} 个未迁移文件：\n" + "\n".join(pending)


def test_readme_documents_legacy_deletion() -> None:
    """README 必须记录旧项目是怎么删的，以及删前做了什么。

    要求不是「宣布删完了」，而是**留下可核查的清单**：
    搬迁了什么数据、基线冻结在哪、历史归档在哪、决定性验证是什么。
    少写任何一条，下次都无从确认「删掉的东西还能不能拿回来」。
    """
    text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    for needle in ("旧项目已删除", "bench/", "tests/baseline/", "archives/", "1,760 passed"):
        assert needle in text, f"README 未记录「{needle}」"


def test_archived_assets_exist() -> None:
    """归档资产必须真的存在（README 承诺了它们）。

    * 旧测试快照：``docs/legacy_tests.tar.gz``
    * 旧规则原文：``docs/legacy/AGENT_quant_code.md``
    * 冻结基线：``tests/baseline/*.npz``

    历史 git bundle 放在仓库外 ``../archives/``（11 MB 不进 git），
    不存在时只警告不失败 —— 但它必须被 README 提到。
    """
    docs = REPO_ROOT / "docs"
    assert (docs / "legacy_tests.tar.gz").is_file(), "缺少旧测试归档"
    assert (docs / "legacy" / "AGENT_quant_code.md").is_file(), "缺少旧规则原文"
    baselines = list((REPO_ROOT / "tests" / "baseline").glob("*.npz"))
    assert len(baselines) >= 10, f"基线文件只有 {len(baselines)} 个"


def test_no_pycache_committed() -> None:
    """``__pycache__`` 不该被 git 跟踪。"""
    import subprocess

    try:
        out = subprocess.run(
            ["git", "ls-files"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pytest.skip("git 不可用")
    if out.returncode != 0:
        pytest.skip("不是 git 仓库")
    bad = [line for line in out.stdout.splitlines() if "__pycache__" in line or line.endswith(".pyc")]
    assert not bad, f"有 {len(bad)} 个编译产物被跟踪"
