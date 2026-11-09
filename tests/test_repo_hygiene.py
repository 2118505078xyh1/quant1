"""仓库卫生：文档格式、数量与行数限制。

迁移期间与之后最容易失控的三件事：

1. **README 被写成 Python 字符串**。旧版本整个 README 是
   ``\"\"\"quant1 —— ...\"\"\"`` + ``__version__ = "0.1.0"`` —— 看起来像 Python
   文件，GitHub 上不渲染，而且 ``__version__`` 混在文档里有误导性。
2. **文档数量膨胀**。旧项目一度有 8 个以上的 ``.md``（README / AGENT /
   MIGRATION / docs/portfolio_target / docs/capacity_and_pricing / ...），
   读者不知道先看哪个，同一事实被抄在三处然后互相矛盾。
   现在的规则是**全项目只有两个 Markdown**：``README.md``（是什么、怎么用）
   与 ``HISTORY.md``（为什么、踩过什么）。
3. **文档行数无上限**。有上限才会做取舍。
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

#: 文档行数上限。
DOC_LINE_LIMITS = {
    "README.md": 500,
    "HISTORY.md": 2000,
}

#: **全项目唯一允许的两份 Markdown**（不只是仓库根，是整棵树）。
ALLOWED_DOCS = frozenset(DOC_LINE_LIMITS)

#: 扫描时要跳过的目录（git 元数据、构建缓存）。
_SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache", "node_modules", "build", "dist"}


def _all_markdown() -> set[str]:
    """整棵树里的 ``.md`` 相对路径（跳过 git 元数据与缓存目录）。"""
    out: set[str] = set()
    for path in REPO_ROOT.rglob("*.md"):
        rel = path.relative_to(REPO_ROOT)
        if any(part in _SKIP_DIRS for part in rel.parts):
            continue
        out.add(rel.as_posix())
    return out


def test_only_two_markdown_files_in_whole_repo() -> None:
    """**全项目只有 README.md 与 HISTORY.md 两个 Markdown。**

    ``docs/`` 下只允许放二进制归档（``legacy_tests.tar.gz``）。新增 ``.md``
    时必须先说明它为什么不能并进这两个 —— 默认答案是「并进去」。

    这条取代了原先的「仓库根只放 README 与 MIGRATION」：那条只管仓库根，
    于是 ``docs/`` 里长出了 6 个文件也没人拦。
    """
    found = _all_markdown()
    stray = found - ALLOWED_DOCS
    assert not stray, f"全项目只允许 {sorted(ALLOWED_DOCS)}，多出：{sorted(stray)}"


def test_both_allowed_docs_exist() -> None:
    """两份文档都必须真的存在 —— 否则「只有两份」这条会被空集满足。"""
    missing = [name for name in ALLOWED_DOCS if not (REPO_ROOT / name).is_file()]
    assert not missing, f"缺少文档：{missing}"


def test_docs_dir_has_no_markdown() -> None:
    """``docs/`` 只放二进制归档，不放 Markdown。

    单独一条是为了在失败时报出更具体的原因：``docs/`` 是历史上最容易
    长出子文档的地方（``docs/AGENT.md`` / ``docs/portfolio_target.md`` /
    ``docs/legacy/*.md`` 都曾在这里）。
    """
    docs = REPO_ROOT / "docs"
    if not docs.exists():
        return
    stray = sorted(p.relative_to(REPO_ROOT).as_posix() for p in docs.rglob("*.md"))
    assert not stray, f"docs/ 下不该有 Markdown：{stray}。内容应并入 README 或 HISTORY"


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

    超了说明在往文档里塞细节 —— 该压缩，或删掉已经失效的内容。
    """
    path = REPO_ROOT / name
    if not path.exists():
        pytest.skip(f"{name} 不存在")
    lines = len(path.read_text(encoding="utf-8").splitlines())
    assert lines <= limit, f"{name} 有 {lines} 行，超过上限 {limit}"


def test_history_has_the_four_parts() -> None:
    """``HISTORY.md`` 必须有四个部分 —— 它是原先 8 个文件的合并目标。

    少任何一部分都说明合并没做完（内容丢了），而不是「简化了」。
    """
    text = (REPO_ROOT / "HISTORY.md").read_text(encoding="utf-8")
    for needle in ("第一部分：仍然生效的硬规则", "第二部分：迁移记录", "第三部分：决策推导与实测数字", "第四部分：迁移中发现并修复的 bug"):
        assert needle in text, f"HISTORY.md 缺「{needle}」"


def test_migration_has_status_markers() -> None:
    """迁移表用 ``[x]`` / ``[ ]`` / ``[-]`` 标记状态。

    没有标记就无法机读进度，也就无法判断「能不能删旧项目」。
    """
    text = (REPO_ROOT / "HISTORY.md").read_text(encoding="utf-8")
    assert "`[x]`" in text
    assert "`[-]`" in text or "`[ ]`" in text


def test_migration_has_no_pending_files() -> None:
    """**迁移已全部结案**：表格里不应再留 ``[ ]``。

    这是「能不能删旧项目」的机读判据。新增待迁移项时这条会变红 ——
    那时应同时更新 README 的「继续迁移」一节，而不是先把这条改绿。
    """
    text = (REPO_ROOT / "HISTORY.md").read_text(encoding="utf-8")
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
    * 冻结基线：``tests/baseline/*.npz``
    * 旧项目历史：``../archives/legacy_quant_code.bundle``

    旧规则原文（``docs/legacy/*.md``）已删除，但内容在 bundle 里 ——
    所以这里断言 **bundle 存在**，而不是断言那两份 md 存在。
    """
    docs = REPO_ROOT / "docs"
    assert (docs / "legacy_tests.tar.gz").is_file(), "缺少旧测试归档"
    baselines = list((REPO_ROOT / "tests" / "baseline").glob("*.npz"))
    assert len(baselines) >= 10, f"基线文件只有 {len(baselines)} 个"
    bundle = REPO_ROOT.parent / "archives" / "legacy_quant_code.bundle"
    if not bundle.is_file():
        pytest.skip(f"历史 bundle 不在 {bundle}（仓库外，不进 git）")


def test_no_pycache_committed() -> None:
    """``__pycache__`` 不该被 git 跟踪。"""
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
