"""FastAPI 训练试跑与梯度抽检接口。

端点
----
``GET  /health``             健康检查
``POST /train``              单次训练试跑（full / checkpoint 两种模式，执行 SGD）
``POST /train/compare``      相同种子与批次下同时跑两种模式，核对逐步损失与最终权重，
                             并返回内存峰值与重算次数对比
``POST /gradcheck``          单批梯度抽检：指定权重坐标，核对反传梯度与中心差分
                             （等价别名 ``POST /grad_check`` 与 ``POST /train/gradcheck``）；
                             不执行 SGD
"""

from __future__ import annotations

from typing import Any, List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .gradcheck import GRADCHECK_TOLERANCE, grad_check, normalize_coordinate
from .model import NUM_WEIGHT_LAYERS, TrainResult, train

app = FastAPI(
    title="训练试跑 API（激活留存 / 重算对比）",
    version="1.0.0",
    description="四层隐藏层全连接网络，比较全激活留存与选择性留存（重算）的内存与计算量。",
)


class Batch(BaseModel):
    x: List[List[float]] = Field(..., description="特征，形状 [batch_size, input_dim]")
    y: List[int] = Field(..., description="类别标签，形状 [batch_size]")


class TrainRequest(BaseModel):
    seed: int = Field(..., description="随机种子，同时控制初始化与 dropout 掩码")
    batches: List[Batch] = Field(..., min_length=1, description="按训练顺序排列的带标签批次")
    mode: str = Field("full", description="full=保留全部激活；checkpoint=只保留指定层")
    keep_layers: Optional[List[int]] = Field(
        None,
        description=f"checkpoint 模式下长期保留输出的层号（1..{NUM_WEIGHT_LAYERS}）；"
        "输入始终保留；空列表/缺省表示除输入外不留任何层",
    )
    hidden_sizes: List[int] = Field(
        default_factory=lambda: [16, 16, 16, 16],
        description="四个隐藏层的宽度（必须恰好 4 个）",
    )
    num_classes: Optional[int] = Field(None, description="类别数；缺省由标签自动推断")
    keep_prob: float = Field(0.5, description="dropout 保留概率，范围 (0, 1]")
    learning_rate: float = Field(0.01, description="SGD 学习率")

    @field_validator("mode")
    @classmethod
    def _check_mode(cls, v: str) -> str:
        if v not in ("full", "checkpoint"):
            raise ValueError("mode 必须是 'full' 或 'checkpoint'")
        return v


class CompareRequest(BaseModel):
    seed: int
    batches: List[Batch]
    keep_layers: List[int] = Field(
        default_factory=lambda: [2],
        description="checkpoint 模式保留输出的层号；缺省只保留第 2 层",
    )
    hidden_sizes: List[int] = Field(default_factory=lambda: [16, 16, 16, 16])
    num_classes: Optional[int] = None
    keep_prob: float = 0.5
    learning_rate: float = 0.01


class GradCoordinateIn(BaseModel):
    """权重坐标：层号 + 参数类型（W/b）+ 行列号。

    为方便调用，入口兼容常见别名（``name/kind/type`` → ``param``，
    ``i/r`` → ``row``，``j/c/column`` → ``col``，``flat_index`` → ``index``），
    别名归一在引擎的 ``resolve_coordinate`` 中完成。
    """

    model_config = ConfigDict(extra="ignore")

    layer: Optional[int] = Field(None, ge=1, le=NUM_WEIGHT_LAYERS)
    param: Optional[str] = Field("W", description="'W'=权重矩阵，'b'=偏置")
    row: Optional[int] = Field(None, ge=0)
    col: Optional[int] = Field(None, ge=0)
    index: Optional[int] = Field(None, ge=0)

    @model_validator(mode="before")
    @classmethod
    def _normalize_aliases(cls, data: Any) -> Any:
        # 把 name/kind/type、i/r、j/c/column、flat_index 等别名归一为规范字段
        if isinstance(data, dict):
            return normalize_coordinate(data)
        return data


class GradCheckRequest(BaseModel):
    seed: int = Field(..., description="随机种子，同时控制初始参数与本批 dropout 掩码")
    batch: Optional[Batch] = Field(None, description="单个带标签批次 {x, y}")
    # 兼容 /train 风格的 batches（只取第一个批次）或顶层 x/y 写法
    batches: Optional[List[Batch]] = None
    x: Optional[List[List[float]]] = None
    y: Optional[List[int]] = None
    coordinates: List[GradCoordinateIn] = Field(
        ..., min_length=1, description="待抽检的权重坐标列表"
    )
    epsilon: float = Field(1e-6, gt=0.0, description="中心差分步长 ε（正实数）")
    tolerance: float = Field(
        GRADCHECK_TOLERANCE, gt=0.0,
        description="吻合阈值，默认 1e-5：|反传梯度−中心差分| ≤ 阈值记吻合",
    )
    mode: str = Field("full", description="反传路径：full=全激活留存；checkpoint=分段重算")
    keep_layers: Optional[List[int]] = Field(
        None,
        description=f"checkpoint 模式长期保留输出的层号（1..{NUM_WEIGHT_LAYERS}）",
    )
    hidden_sizes: List[int] = Field(
        default_factory=lambda: [16, 16, 16, 16],
        description="四个隐藏层的宽度（必须恰好 4 个）",
    )
    num_classes: Optional[int] = Field(None, description="类别数；缺省由本批标签推断")
    keep_prob: float = Field(0.5, description="dropout 保留概率，范围 (0, 1]")
    learning_rate: Optional[float] = Field(
        None, description="抽检不执行 SGD，该字段仅为训练配置兼容而接收并忽略"
    )

    @field_validator("mode")
    @classmethod
    def _check_mode(cls, v: str) -> str:
        if v not in ("full", "checkpoint"):
            raise ValueError("mode 必须是 'full' 或 'checkpoint'")
        return v

    @model_validator(mode="before")
    @classmethod
    def _normalize_aliases(cls, data: Any) -> Any:
        """兼容 epsilon/eps/step、coordinates/coords 以及批次的多种传法。"""
        if not isinstance(data, dict):
            return data
        out = dict(data)
        for alias in ("eps", "step", "step_size", "h", "diff_step"):
            if out.get("epsilon") is None and data.get(alias) is not None:
                out["epsilon"] = data[alias]
        for alias in ("coords", "coordinate_list", "weight_coordinates", "weight_coords"):
            if out.get("coordinates") is None and data.get(alias) is not None:
                out["coordinates"] = data[alias]
        if out.get("batch") is None:
            batches = data.get("batches")
            if isinstance(batches, list) and batches:
                out["batch"] = batches[0]
            elif data.get("x") is not None and data.get("y") is not None:
                out["batch"] = {"x": data["x"], "y": data["y"]}
        return out


def _to_engine_batches(batches: List[Batch]) -> list[dict]:
    return [{"x": np.asarray(b.x, dtype=np.float64),
             "y": np.asarray(b.y, dtype=np.int64)} for b in batches]


def _serialize(result: TrainResult) -> dict:
    return {
        "losses": result.losses,
        "final_weights": result.weights,
        "peak_activation_bytes": result.peak_bytes,
        "recompute_count": result.recompute_count,
        "layer_sizes": result.layer_sizes,
    }


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/train")
def run_train(req: TrainRequest) -> dict:
    try:
        result = train(
            batches=_to_engine_batches(req.batches),
            seed=req.seed,
            mode=req.mode,
            keep_layers=req.keep_layers,
            hidden_sizes=req.hidden_sizes,
            num_classes=req.num_classes,
            keep_prob=req.keep_prob,
            learning_rate=req.learning_rate,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _serialize(result)


@app.post("/train/compare")
def compare_train(req: CompareRequest) -> dict:
    engine_batches = _to_engine_batches(req.batches)
    common = dict(
        batches=engine_batches,
        seed=req.seed,
        keep_layers=req.keep_layers,
        hidden_sizes=req.hidden_sizes,
        num_classes=req.num_classes,
        keep_prob=req.keep_prob,
        learning_rate=req.learning_rate,
    )
    try:
        full = train(mode="full", **common)
        ckpt = train(mode="checkpoint", **common)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    losses_equal = np.allclose(np.asarray(full.losses), np.asarray(ckpt.losses), rtol=0.0,
                               atol=0.0)
    weights_equal = all(
        np.array_equal(np.asarray(p1["W"]), np.asarray(p2["W"]))
        and np.array_equal(np.asarray(p1["b"]), np.asarray(p2["b"]))
        for p1, p2 in zip(full.weights, ckpt.weights)
    )

    return {
        "keep_layers": req.keep_layers,
        "full": _serialize(full),
        "checkpoint": _serialize(ckpt),
        "losses_bitwise_equal": bool(losses_equal),
        "weights_bitwise_equal": bool(weights_equal),
        "peak_bytes_saved": full.peak_bytes - ckpt.peak_bytes,
        "extra_recomputations": ckpt.recompute_count - full.recompute_count,
    }


@app.post("/gradcheck")
@app.post("/grad_check")
@app.post("/train/gradcheck")
def gradcheck_endpoint(req: GradCheckRequest) -> dict:
    """单批梯度抽检：反传梯度 vs 中心差分（不执行 SGD）。

    每个坐标返回 ``backprop_grad``、``central_diff``、``abs_error`` 与
    ``verdict``（``matched`` / ``mismatch`` / ``undecidable``）；
    绝对误差 ≤ 1e-5 且两次扰动未跨 ReLU 折点时判为吻合。
    """
    if req.batch is None:
        raise HTTPException(
            status_code=400,
            detail="必须提供单个带标签批次 batch={x,y}（或 batches 数组的首项，"
                   "或顶层 x/y）",
        )
    try:
        result = grad_check(
            batch={
                "x": np.asarray(req.batch.x, dtype=np.float64),
                "y": np.asarray(req.batch.y, dtype=np.int64),
            },
            seed=req.seed,
            coordinates=[c.model_dump(exclude_none=True) for c in req.coordinates],
            epsilon=req.epsilon,
            tolerance=req.tolerance,
            mode=req.mode,
            keep_layers=req.keep_layers,
            hidden_sizes=req.hidden_sizes,
            num_classes=req.num_classes,
            keep_prob=req.keep_prob,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return result.to_dict()
