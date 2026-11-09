"""启动 Web 服务。

用法::

    python -m quant1.web                # 默认 127.0.0.1:8000
    python -m quant1.web --port 8080
    python -m quant1.web --open         # 起服务并自动打开浏览器

为什么绑 ``127.0.0.1``
----------------------
这是本机单用户工具。这些接口**没有鉴权** —— 暴露到 ``0.0.0.0`` 等于把
「任何人都能提交全市场回测」变成一个局域网内可用的算力消耗接口。真需要远程
访问时请自己加反向代理与鉴权，**不要把本服务直接暴露**。
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
import webbrowser


def main(argv: list[str] | None = None) -> int:
    """解析参数并启动 uvicorn。

    Args:
        argv: 命令行参数；``None`` 表示用 ``sys.argv``。

    Returns:
        int: 进程退出码（缺 uvicorn 时 1）。
    """
    from quant1.web import WEB_HOST, WEB_PORT

    parser = argparse.ArgumentParser(description="quant1 Web 服务")
    parser.add_argument("--host", default=WEB_HOST, help=f"监听地址(默认 {WEB_HOST})")
    parser.add_argument("--port", type=int, default=WEB_PORT, help=f"监听端口(默认 {WEB_PORT})")
    parser.add_argument("--open", action="store_true", help="启动后自动打开浏览器")
    parser.add_argument("--reload", action="store_true", help="代码变更自动重载(开发用)")
    args = parser.parse_args(argv)

    try:
        import uvicorn
    except ModuleNotFoundError:
        print(
            "缺少 uvicorn。安装 Web 依赖:\n" '    pip install -e ".[web]"\n' "(或直接 pip install fastapi uvicorn)",
            file=sys.stderr,
        )
        return 1

    if args.open:

        def _open_later() -> None:
            """等服务起好再开浏览器，否则会先看到一个「无法连接」。"""
            time.sleep(1.5)
            webbrowser.open(f"http://{args.host}:{args.port}")

        threading.Thread(target=_open_later, daemon=True).start()

    uvicorn.run("quant1.web.server:app", host=args.host, port=args.port, reload=args.reload, log_level="info")
    return 0


if __name__ == "__main__":
    sys.exit(main())
