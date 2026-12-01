"""单批梯度抽检：反传梯度 vs 中心差分。

用途
----
改动反传代码后，训练工程师用一个带标签批次和若干权重坐标，核对现有
``full`` / ``checkpoint`` 反传路径给出的梯度是否正确。

口径（与需求逐条对应）
----------------------
* **同一份初始参数**：``grad_check`` 按 ``seed`` 用与 ``train`` 完全相同的
  RNG 序列初始化 5 个权重层（He 正态 + 零偏置）；所有坐标都从这同一份
  ``params`` 出发，抽检过程中不做任何 SGD 更新。
* **掩码复用**：本批 4 层 dropout 掩码在初始化后按层顺序一次性抽取，反传与
  每个坐标的正负两次差分前向都复用同一批掩码，绝不重新抽样。
* **反传沿用现有路径**：基线上的反传只执行一次（所有坐标共享同一份初始
  参数与梯度），``mode="full"`` 走 :func:`app.model._full_batch`，
  ``mode="checkpoint"`` 走 :func:`app.model._checkpoint_batch`。
* **每个坐标只做两次差分前向**：``(θ+ε)`` 与 ``(θ−ε)`` 各一次轻量前向，
  只取标量损失与 ReLU 分支标记，不构建完整激活缓存。
* **ReLU 分支切换判定**：比较两次扰动下每个隐藏层 ``z > 0`` 的布尔分支；
  任一 ReLU（任一样本、任一单元）在两次扰动间分支不同，该坐标判为
  ``undecidable``（中心差分跨过折点，不再作为梯度吻合证据）。
* **checkpoint 释放纪律**：差分前向的 z/a/logits 全部登记到
  :class:`~app.memory.MemoryTracker`，逐层消费后立即释放，前向结束时
  存活条目为 0；只有 ReLU 布尔分支标记允许暂存到正负对比完成。
* **判定阈值**：``|g_backprop − (L+ − L−)/(2ε)| <= 1e-5`` 记为
  ``matched``，否则 ``mismatch``；分支切换优先于数值判定。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .memory import MemoryTracker
from .model import (
    NUM_HIDDEN_LAYERS,
    NUM_WEIGHT_LAYERS,
    _checkpoint_batch,
    _draw_mask,
    _full_batch,
    _init_params,
    _softmax_cross_entropy,
)

#: 需求规定的吻合阈值：绝对误差不超过 1e-5。
GRADCHECK_TOLERANCE = 1e-5

VERDICT_MATCHED = "matched"
VERDICT_MISMATCH = "mismatch"
VERDICT_UNDECIDABLE = "undecidable"

#: 响应中最多回显多少个分支切换位置（总数仍在 branch_change_count 中给出）。
MAX_REPORT_BRANCH_CHANGES = 20

_PARAM_ALIASES = {
    "w": "W",
    "weight": "W",
    "weights": "W",
    "kernel": "W",
    "b": "b",
    "bias": "b",
    "biases": "b",
    "bias_term": "b",
}

_COORD_KEY_ALIASES = {
    "layer": "layer",
    "layer_id": "layer",
    "l": "layer",
    "param": "param",
    "param_name": "param",
    "name": "param",
    "kind": "param",
    "type": "param",
    "row": "row",
    "i": "row",
    "r": "row",
    "col": "col",
    "column": "col",
    "j": "col",
    "c": "col",
    "index": "index",
    "flat_index": "index",
}


@dataclass
class CoordinateResult:
    """单个权重坐标的抽检结果。"""

    layer: int
    param: str  # "W" 或 "b"
    row: int
    col: int
    backprop_grad: float
    central_diff: float
    abs_error: float
    tolerance: float
    verdict: str
    relu_branch_changed: bool
    branch_change_count: int
    branch_changes: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "coordinate": {"layer": self.layer, "param": self.param,
                           "row": self.row, "col": self.col},
            "backprop_grad": self.backprop_grad,
            "central_diff": self.central_diff,
            "abs_error": self.abs_error,
            "tolerance": self.tolerance,
            "verdict": self.verdict,
            "matched": self.verdict == VERDICT_MATCHED,
            "relu_branch_changed": self.relu_branch_changed,
            "branch_change_count": self.branch_change_count,
            "branch_changes": self.branch_changes,
        }


@dataclass
class GradCheckResult:
    """一次单批梯度抽检的完整结果。"""

    seed: Optional[int]
    mode: str
    keep_layers: list[int]
    epsilon: float
    tolerance: float
    layer_sizes: list[int]
    batch_size: int
    base_loss: float
    recompute_count: int
    fd_peak_activation_bytes: int
    coordinates: list[CoordinateResult]

    @property
    def summary(self) -> dict:
        """按判定类型汇总的计数与总体结论。"""
        verdicts = [c.verdict for c in self.coordinates]
        return {
            "total": len(self.coordinates),
            "matched": verdicts.count(VERDICT_MATCHED),
            "mismatch": verdicts.count(VERDICT_MISMATCH),
            "undecidable": verdicts.count(VERDICT_UNDECIDABLE),
            "all_decidable_matched": all(
                v != VERDICT_MISMATCH for v in verdicts
            ),
            "all_coordinates_matched": all(
                v == VERDICT_MATCHED for v in verdicts
            ),
        }

    def to_dict(self) -> dict:
        return {
            "seed": self.seed,
            "mode": self.mode,
            "keep_layers": list(self.keep_layers),
            "epsilon": self.epsilon,
            "tolerance": self.tolerance,
            "layer_sizes": list(self.layer_sizes),
            "batch_size": self.batch_size,
            "base_loss": self.base_loss,
            "backprop_path": self.mode,
            "backprop_recompute_count": self.recompute_count,
            "finite_diff_peak_activation_bytes": self.fd_peak_activation_bytes,
            "coordinates": [c.to_dict() for c in self.coordinates],
            "summary": self.summary,
        }


# --------------------------------------------------------------------------- #
# 请求归一化与坐标解析
# --------------------------------------------------------------------------- #
def normalize_coordinate(raw: object) -> dict:
    """把多种常见坐标写法归一化为 ``{layer, param, row, col, index}``。"""
    if not isinstance(raw, dict):
        raise ValueError(f"坐标必须是对象，收到 {type(raw).__name__}")
    normalized: dict = {}
    for key, value in raw.items():
        canon = _COORD_KEY_ALIASES.get(str(key).lower())
        if canon is not None and value is not None:
            normalized[canon] = value
    return normalized


def resolve_coordinate(raw: dict, layer_sizes: list[int]) -> tuple[int, str, int, int]:
    """校验并解析一个坐标，返回 ``(layer, param, row, col)``。

    * W 坐标需要 ``row``/``col``（或按行主序的扁平 ``index``）；
    * b 坐标只使用 ``col``（或扁平 ``index``），``row`` 一律归一为 0。
    """
    c = normalize_coordinate(raw)

    if "layer" not in c:
        raise ValueError("坐标缺少 layer（权重层号 1..5）")
    try:
        layer = int(c["layer"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"坐标 layer 必须是整数，收到 {c['layer']!r}") from exc
    if not 1 <= layer <= NUM_WEIGHT_LAYERS:
        raise ValueError(f"layer 必须在 1..{NUM_WEIGHT_LAYERS}，收到 {layer}")

    param_raw = str(c.get("param", "W")).strip().lower()
    if param_raw not in _PARAM_ALIASES:
        raise ValueError(
            f"坐标 param 必须是 'W'（权重矩阵）或 'b'（偏置），收到 {param_raw!r}"
        )
    param = _PARAM_ALIASES[param_raw]

    fan_in = layer_sizes[layer - 1]
    fan_out = layer_sizes[layer]

    def _as_int(value, name: str) -> int:
        try:
            return int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"坐标 {name} 必须是整数，收到 {value!r}") from exc

    if param == "W":
        row = c.get("row")
        col = c.get("col")
        if row is None or col is None:
            if c.get("index") is not None:
                flat = _as_int(c["index"], "index")
                row, col = divmod(flat, fan_out)
            else:
                raise ValueError(
                    f"层 {layer} 的 W 坐标需要 row 与 col"
                    f"（W 形状 [{fan_in}, {fan_out}]），或提供扁平 index"
                )
        row, col = _as_int(row, "row"), _as_int(col, "col")
        if not 0 <= row < fan_in or not 0 <= col < fan_out:
            raise ValueError(
                f"层 {layer} W 坐标越界：row={row} col={col}，"
                f"合法范围 row∈[0,{fan_in - 1}]、col∈[0,{fan_out - 1}]"
            )
        return layer, "W", row, col

    # 偏置 b：形状 (fan_out,)
    col = c.get("col")
    if col is None:
        col = c.get("index", c.get("row"))
    if col is None:
        raise ValueError(f"层 {layer} 的 b 坐标需要 col（偏置单元号）")
    col = _as_int(col, "col")
    if not 0 <= col < fan_out:
        raise ValueError(
            f"层 {layer} b 坐标越界：col={col}，合法范围 [0,{fan_out - 1}]"
        )
    return layer, "b", 0, col


def _validate_config(
    batch: dict,
    mode: str,
    keep_layers: Optional[list[int]],
    hidden_sizes: list[int],
    num_classes: Optional[int],
    keep_prob: float,
    epsilon: float,
    tolerance: float,
) -> tuple[np.ndarray, np.ndarray, list[int], set[int]]:
    if mode not in ("full", "checkpoint"):
        raise ValueError("mode 必须是 'full' 或 'checkpoint'")
    if len(hidden_sizes) != NUM_HIDDEN_LAYERS:
        raise ValueError(f"hidden_sizes 长度必须为 {NUM_HIDDEN_LAYERS}")
    if not 0.0 < keep_prob <= 1.0:
        raise ValueError("keep_prob 必须位于 (0, 1]")
    if not np.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError("epsilon（差分步长）必须是正的有限数")
    if not np.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("tolerance 必须是正的有限数")

    X = np.asarray(batch["x"], dtype=np.float64)
    y = np.asarray(batch["y"], dtype=np.int64)
    if X.ndim != 2:
        raise ValueError("批次 x 必须是二维数组 [batch_size, input_dim]")
    if y.ndim != 1 or y.shape[0] != X.shape[0]:
        raise ValueError("批次 y 必须与 x 行数相同的一维标签数组")
    if X.shape[0] == 0:
        raise ValueError("批次不能为空")

    if num_classes is None:
        num_classes = int(y.max()) + 1
    if int(y.min()) < 0 or int(y.max()) >= num_classes:
        raise ValueError(f"标签必须落在 [0, {num_classes - 1}]")

    keep_set = set(keep_layers or [])
    invalid = [k for k in keep_set if not 1 <= k <= NUM_WEIGHT_LAYERS]
    if invalid:
        raise ValueError(
            f"keep_layers 层号必须在 1..{NUM_WEIGHT_LAYERS}，收到 {invalid}"
        )

    layer_sizes = [X.shape[1], *hidden_sizes, num_classes]
    return X, y, layer_sizes, keep_set


# --------------------------------------------------------------------------- #
# 差分前向与 ReLU 分支标记
# --------------------------------------------------------------------------- #
def _fd_forward(
    X: np.ndarray,
    y: np.ndarray,
    params: list[dict],
    masks: list[np.ndarray],
    tracker: MemoryTracker,
) -> tuple[float, list[np.ndarray]]:
    """一次差分前向：返回 ``(平均交叉熵损失, 逐层 ReLU 分支标记)``。

    与训练前向完全相同的数学（同一份 masks、inverted dropout 缩放），但
    **不做反传、不保留激活**：每个 z/a/logits 登记进 tracker，消费后立即
    释放；返回的 ``branches`` 是新分配的布尔数组（``z > 0``），属于允许
    暂存的 ReLU 分支标记，由调用方在正负两次前向后对比并丢弃。
    """
    a_prev = X  # 输入由调用方持有，不在此登记/释放
    branches: list[np.ndarray] = []

    for l in range(1, NUM_WEIGHT_LAYERS):
        W, b = params[l - 1]["W"], params[l - 1]["b"]
        z = tracker.allocate(
            f"gc_z{l}", np.empty((X.shape[0], W.shape[1]), dtype=np.float64)
        )
        np.matmul(a_prev, W, out=z)
        z += b

        # ReLU 分支标记：独立布尔数组，后续用于两次扰动的分支比对
        branches.append(np.asarray(z > 0, dtype=bool))

        a = tracker.allocate(
            f"gc_a{l}", np.empty_like(z)
        )
        np.maximum(z, 0.0, out=a)
        a *= masks[l - 1]  # 复用本批掩码（含 1/keep_prob 缩放）

        tracker.free(f"gc_z{l}")  # z 已物化为分支标记与 ReLU 激活
        if l > 1:
            tracker.free(f"gc_a{l - 1}")  # 上一层激活已完成本层 matmul
        a_prev = a

    W5, b5 = params[-1]["W"], params[-1]["b"]
    logits = tracker.allocate(
        "gc_z5", np.empty((X.shape[0], W5.shape[1]), dtype=np.float64)
    )
    np.matmul(a_prev, W5, out=logits)
    logits += b5

    loss, _ = _softmax_cross_entropy(logits, y)

    tracker.free("gc_z5")
    tracker.free(f"gc_a{NUM_WEIGHT_LAYERS - 1}")
    tracker.reset_batch()  # 兜底释放，返回时 tracker 存活条目为 0
    return float(loss), branches


def _compare_branches(
    branches_plus: list[np.ndarray],
    branches_minus: list[np.ndarray],
) -> tuple[int, list[dict]]:
    """比较两次扰动的 ReLU 分支，返回 (切换位置总数, 回显位置列表)。"""
    changes: list[dict] = []
    total = 0
    for l, (bp, bm) in enumerate(zip(branches_plus, branches_minus), start=1):
        if bp.shape != bm.shape:
            # 同批同结构，形状必然一致；防御性处理
            raise ValueError(f"第 {l} 层 ReLU 分支标记形状不一致")
        diff_rows, diff_cols = np.nonzero(bp != bm)
        total += int(diff_rows.size)
        for sample, unit in zip(diff_rows.tolist(), diff_cols.tolist()):
            if len(changes) < MAX_REPORT_BRANCH_CHANGES:
                changes.append({"layer": l, "sample": int(sample), "unit": int(unit)})
    return total, changes


def _clone_params(params: list[dict]) -> list[dict]:
    """深拷贝参数结构（每个 W/b 都复制），保证扰动不污染基线参数。"""
    return [{"W": p["W"].copy(), "b": p["b"].copy()} for p in params]


def _set_coordinate(
    work: list[dict], layer: int, param: str, row: int, col: int, value: float
) -> None:
    if param == "W":
        work[layer - 1]["W"][row, col] = value
    else:
        work[layer - 1]["b"][col] = value


def _coord_value(params: list[dict], layer: int, param: str, row: int, col: int) -> float:
    if param == "W":
        return float(params[layer - 1]["W"][row, col])
    return float(params[layer - 1]["b"][col])


# --------------------------------------------------------------------------- #
# 核心抽检
# --------------------------------------------------------------------------- #
def check_coordinates(
    X: np.ndarray,
    y: np.ndarray,
    params: list[dict],
    masks: list[np.ndarray],
    coordinates: list[dict],
    epsilon: float,
    *,
    mode: str = "full",
    keep_layers: Optional[list[int]] = None,
    tolerance: float = GRADCHECK_TOLERANCE,
    seed: Optional[int] = None,
) -> GradCheckResult:
    """在已准备好的参数与掩码上执行抽检（测试与配置入口共用）。

    ``params`` 是所有坐标共享的**同一份初始参数**；``masks`` 是本批一次性
    抽取的 4 个逐层 dropout 掩码。函数不会修改 ``params`` 与 ``masks``。
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    layer_sizes = [X.shape[1], *[p["W"].shape[1] for p in params[:-1]],
                   params[-1]["W"].shape[1]]
    keep_set = set(keep_layers or [])

    resolved = [resolve_coordinate(c, layer_sizes) for c in coordinates]
    if not resolved:
        raise ValueError("coordinates 不能为空")
    if not np.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError("epsilon（差分步长）必须是正的有限数")
    if not np.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("tolerance 必须是正的有限数")
    if mode not in ("full", "checkpoint"):
        raise ValueError("mode 必须是 'full' 或 'checkpoint'")

    # ---- 反传：基线只执行一次，沿用现有 full / checkpoint 路径 ----------
    bp_tracker = MemoryTracker()
    for l, mask in enumerate(masks, start=1):
        bp_tracker.allocate(f"m{l}", mask)

    if mode == "full":
        base_loss, grads = _full_batch(X, y, params, masks, bp_tracker)
        recompute_count = 0
    else:
        base_loss, grads, recompute_count = _checkpoint_batch(
            X, y, params, masks, keep_set, bp_tracker
        )
    bp_tracker.reset_batch()

    # ---- 每个坐标：正负两次差分前向 + 分支比对 --------------------------
    fd_tracker = MemoryTracker()
    results: list[CoordinateResult] = []

    for layer, param, row, col in resolved:
        base_value = _coord_value(params, layer, param, row, col)

        work = _clone_params(params)
        _set_coordinate(work, layer, param, row, col, base_value + epsilon)
        loss_plus, branches_plus = _fd_forward(X, y, work, masks, fd_tracker)

        _set_coordinate(work, layer, param, row, col, base_value - epsilon)
        loss_minus, branches_minus = _fd_forward(X, y, work, masks, fd_tracker)

        branch_count, branch_changes = _compare_branches(
            branches_plus, branches_minus
        )
        central_diff = (loss_plus - loss_minus) / (2.0 * epsilon)
        backprop_grad = _coord_value(grads, layer, param, row, col)
        abs_error = abs(backprop_grad - central_diff)

        if branch_count > 0:
            verdict = VERDICT_UNDECIDABLE
        elif abs_error <= tolerance:
            verdict = VERDICT_MATCHED
        else:
            verdict = VERDICT_MISMATCH

        results.append(CoordinateResult(
            layer=layer,
            param=param,
            row=row,
            col=col,
            backprop_grad=backprop_grad,
            central_diff=float(central_diff),
            abs_error=float(abs_error),
            tolerance=float(tolerance),
            verdict=verdict,
            relu_branch_changed=branch_count > 0,
            branch_change_count=branch_count,
            branch_changes=branch_changes,
        ))

    fd_tracker.reset_batch()

    return GradCheckResult(
        seed=seed,
        mode=mode,
        keep_layers=sorted(keep_set),
        epsilon=float(epsilon),
        tolerance=float(tolerance),
        layer_sizes=layer_sizes,
        batch_size=X.shape[0],
        base_loss=float(base_loss),
        recompute_count=int(recompute_count),
        fd_peak_activation_bytes=fd_tracker.peak_bytes,
        coordinates=results,
    )


def grad_check(
    batch: dict,
    seed: int,
    coordinates: list[dict],
    epsilon: float = 1e-6,
    *,
    tolerance: float = GRADCHECK_TOLERANCE,
    mode: str = "full",
    keep_layers: Optional[list[int]] = None,
    hidden_sizes: Optional[list[int]] = None,
    num_classes: Optional[int] = None,
    keep_prob: float = 0.5,
) -> GradCheckResult:
    """配置驱动的抽检入口：按 seed 构建同一份初始参数与本批掩码后执行。

    随机序列约定与 :func:`app.model.train` 的首个批次完全一致：
    先 ``default_rng(seed)`` 做 5 次 He 初始化 normal 抽样，再按层顺序
    抽取 4 个 dropout 掩码。因此同 seed/配置下，抽检基线参数、掩码与
    ``/train`` 第一批完全相同。
    """
    if hidden_sizes is None:
        hidden_sizes = [16, 16, 16, 16]

    X, y, layer_sizes, keep_set = _validate_config(
        batch, mode, keep_layers, hidden_sizes, num_classes, keep_prob,
        epsilon, tolerance,
    )

    rng = np.random.default_rng(seed)
    params = _init_params(layer_sizes, rng)
    masks = [
        _draw_mask(rng, (X.shape[0], layer_sizes[l]), keep_prob)
        for l in range(1, NUM_WEIGHT_LAYERS)
    ]

    return check_coordinates(
        X, y, params, masks, coordinates, epsilon,
        mode=mode,
        keep_layers=sorted(keep_set),
        tolerance=tolerance,
        seed=seed,
    )
