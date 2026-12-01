"""单批梯度抽检示例：调用 ``POST /gradcheck`` 或直接走引擎。

用法：
    python examples/gradcheck_demo.py             # 走 HTTP（需先 docker compose up 或 uvicorn 启动）
    python examples/gradcheck_demo.py --local     # 不走 HTTP，直接调用 app.gradcheck
    python examples/gradcheck_demo.py --url http://localhost:8000

脚本会演示两件事：
1. 对 5 个权重层的 W/b 坐标做中心差分抽检，打印反传梯度、差分值、误差与判定；
2. 构造一个 ReLU 折点场景，展示坐标被标记为 ``undecidable``（无法判定）。
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

# 允许从仓库根目录直接运行：python examples/gradcheck_demo.py --local
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

EPSILON = 1e-6
TOLERANCE = 1e-5


def build_spot_payload(seed: int = 7) -> dict:
    """构造常规抽检请求：1 个批次 + 覆盖 5 层 W/b 的坐标。"""
    rng = np.random.default_rng(seed)
    batch_size, input_dim, num_classes = 12, 6, 4
    hidden_sizes = [16, 16, 16, 16]
    x = rng.normal(size=(batch_size, input_dim)).tolist()
    y = rng.integers(0, num_classes, size=batch_size).tolist()

    dims = [input_dim, *hidden_sizes, num_classes]
    coordinates = []
    for layer in range(1, 6):
        fan_in, fan_out = dims[layer - 1], dims[layer]
        coordinates.append({"layer": layer, "param": "W", "row": 0, "col": 0})
        coordinates.append({
            "layer": layer, "param": "W",
            "row": min(2, fan_in - 1), "col": min(3, fan_out - 1),
        })
        coordinates.append({"layer": layer, "param": "b", "col": min(2, fan_out - 1)})

    return {
        "seed": seed,
        "batch": {"x": x, "y": y},
        "coordinates": coordinates,
        "epsilon": EPSILON,
        "tolerance": TOLERANCE,
        "mode": "full",
        "hidden_sizes": hidden_sizes,
        "num_classes": num_classes,
        # 示例使用 keep_prob=1.0：掩码全 1，避免零初始化网络里的大量精确折点，
        # 让常规抽检稳定展示 matched；掩码复用逻辑与 0.5 时完全相同。
        "keep_prob": 1.0,
    }


def build_branch_switch_payload() -> dict:
    """构造大步长请求：足以让层 1 某 ReLU 在正负扰动间切换分支。"""
    return {
        "seed": 0,
        "batch": {"x": [[1.0, 1.0]], "y": [0]},
        "coordinates": [{"layer": 1, "param": "W", "row": 0, "col": 0}],
        "epsilon": 5.0,
        "mode": "full",
        "hidden_sizes": [2, 2, 2, 2],
        "num_classes": 2,
        "keep_prob": 1.0,
    }


def print_report(body: dict, title: str) -> None:
    print(f"\n===== {title} =====")
    print(f"mode={body['mode']} epsilon={body['epsilon']} "
          f"tolerance={body['tolerance']} layer_sizes={body['layer_sizes']} "
          f"base_loss={body['base_loss']:.6f}")
    header = f"{'坐标':<16}{'反传梯度':>16}{'中心差分':>16}{'绝对误差':>12}  判定"
    print(header)
    print("-" * len(header) + "--------------------------------")
    for c in body["coordinates"]:
        coord = c["coordinate"]
        label = (f"L{coord['layer']}{coord['param']}"
                 + (f"[{coord['row']},{coord['col']}]" if coord["param"] == "W"
                    else f"[{coord['col']}]"))
        extra = ""
        if c["verdict"] == "undecidable":
            locs = ", ".join(
                f"L{ch['layer']}(s{ch['sample']},u{ch['unit']})"
                for ch in c["branch_changes"][:3]
            )
            extra = f"  分支切换 {c['branch_change_count']} 处: {locs}"
        print(f"{label:<16}{c['backprop_grad']:>16.6e}{c['central_diff']:>16.6e}"
              f"{c['abs_error']:>12.2e}  {c['verdict']}{extra}")
    s = body["summary"]
    print(f"汇总: 共 {s['total']} 个坐标 -> matched={s['matched']} "
          f"mismatch={s['mismatch']} undecidable={s['undecidable']}")


def call_http(url: str, payload: dict, path: str = "/gradcheck") -> dict:
    req = urllib.request.Request(
        url.rstrip("/") + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise SystemExit(f"HTTP {exc.code} from {path}: {detail}") from exc


def run_local() -> None:
    from app.gradcheck import check_coordinates, grad_check
    from app.model import _init_params

    payload = build_spot_payload()
    engine_batch = {"x": np.asarray(payload["batch"]["x"]),
                    "y": np.asarray(payload["batch"]["y"])}
    result = grad_check(
        batch=engine_batch,
        seed=payload["seed"],
        coordinates=payload["coordinates"],
        epsilon=payload["epsilon"],
        tolerance=payload["tolerance"],
        mode=payload["mode"],
        hidden_sizes=payload["hidden_sizes"],
        num_classes=payload["num_classes"],
        keep_prob=payload["keep_prob"],
    )
    print_report(result.to_dict(), "常规抽检（引擎直调，full 反传）")

    # 确定性 ReLU 折点：手工把层 1 单元 0 的预激活在基线上置为 0
    # layer_sizes = [输入dim, 隐藏x4, 类别数]，共 6 项 -> 5 个权重层
    layer_sizes = [2, 2, 2, 2, 2, 2]
    xk = np.array([[1.0, 1.0]])
    yk = np.array([0])
    params = _init_params(layer_sizes, np.random.default_rng(0))
    params[0]["W"][:, 0] = 0.0
    params[0]["b"][0] = 0.0  # z1[0,0] = 1*0 + 1*0 + 0 = 0
    masks = [np.ones((1, 2), dtype=np.float64) for _ in range(4)]
    kink = check_coordinates(
        xk, yk, params, masks,
        [{"layer": 1, "param": "W", "row": 0, "col": 0}],
        epsilon=0.1, mode="full",
    )
    print_report(kink.to_dict(), "ReLU 分支切换演示（构造精确折点，ε=0.1）")


def main() -> None:
    parser = argparse.ArgumentParser(description="单批梯度抽检示例")
    parser.add_argument("--local", action="store_true", help="直接调用引擎，不走 HTTP")
    parser.add_argument("--url", default="http://localhost:8000",
                        help="服务地址（默认 http://localhost:8000）")
    args = parser.parse_args()

    if args.local:
        run_local()
        return

    spot = call_http(args.url, build_spot_payload())
    print_report(spot, "常规抽检（POST /gradcheck，full 反传）")

    kink = call_http(args.url, build_branch_switch_payload())
    print_report(kink, "ReLU 分支切换演示（大步长 ε=5.0）")

    print("\n提示：也可使用别名路径 POST /train/gradcheck；"
          "checkpoint 反传只需在请求中设置 \"mode\": \"checkpoint\" 与 \"keep_layers\"。")


if __name__ == "__main__":
    main()
