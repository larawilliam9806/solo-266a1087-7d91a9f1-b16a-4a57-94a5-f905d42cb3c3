"""单批梯度抽检引擎（app.gradcheck）的单元测试。

覆盖：
* 反传梯度与中心差分在全网络各层 W/b 坐标上吻合（阈值 1e-5），
  full 与 checkpoint 两条反传路径结果一致；
* 所有坐标共享同一份初始参数，抽检不修改参数、不额外抽取随机数；
* ReLU 两次扰动分支切换 -> 该坐标 undecidable（含精确折点构造）；
* 线性区域内的确定性吻合，并用测试内独立朴素前向复核梯度；
* checkpoint 差分前向的激活用完即释放（tracker 存活条目归零）。
"""

import numpy as np
import pytest
from unittest.mock import MagicMock

from app.gradcheck import (
    GRADCHECK_TOLERANCE,
    VERDICT_MATCHED,
    VERDICT_MISMATCH,
    VERDICT_UNDECIDABLE,
    _fd_forward,
    check_coordinates,
    grad_check,
)
from app.memory import MemoryTracker
from app.model import NUM_WEIGHT_LAYERS, _init_params


def _spot_batch(seed=7, batch_size=12, input_dim=6, num_classes=4):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(batch_size, input_dim))
    y = rng.integers(0, num_classes, size=batch_size)
    return {"x": x, "y": y}, [16, 16, 16, 16]


def _all_layer_coordinates(input_dim=6, hidden_sizes=None, num_classes=4):
    hidden_sizes = hidden_sizes or [16, 16, 16, 16]
    dims = [input_dim, *hidden_sizes, num_classes]
    coords = []
    for layer in range(1, NUM_WEIGHT_LAYERS + 1):
        fan_in, fan_out = dims[layer - 1], dims[layer]
        coords.append({"layer": layer, "param": "W", "row": 0, "col": 0})
        coords.append({
            "layer": layer, "param": "W",
            "row": min(2, fan_in - 1), "col": min(3, fan_out - 1),
        })
        coords.append({"layer": layer, "param": "b", "col": min(2, fan_out - 1)})
    return coords


def test_tolerance_constant_is_1e5():
    assert GRADCHECK_TOLERANCE == 1e-5


@pytest.mark.parametrize("mode,keep", [
    ("full", None),
    ("checkpoint", []),
    ("checkpoint", [2]),
    ("checkpoint", [1, 3, 5]),
])
def test_gradcheck_matches_central_difference_all_layers(mode, keep):
    batch, hidden = _spot_batch()
    coords = _all_layer_coordinates()
    result = grad_check(
        batch=batch, seed=7, coordinates=coords, epsilon=1e-6,
        mode=mode, keep_layers=keep, hidden_sizes=hidden,
        num_classes=4, keep_prob=1.0,
    )
    assert result.batch_size == 12
    assert len(result.coordinates) == len(coords)

    grads_by_key = {}
    for c in result.coordinates:
        key = (c.layer, c.param, c.row, c.col)
        grads_by_key[key] = c.backprop_grad
        # 需求口径：绝对误差 <= 1e-5 算吻合；本载荷无 ReLU 折点切换
        assert c.relu_branch_changed is False
        assert c.verdict == VERDICT_MATCHED, (key, c)
        assert c.abs_error <= 1e-5
        # 实际精度远高于阈值（float64 中心差分，误差 ~1e-10 量级）
        assert c.abs_error < 1e-8

    assert result.summary["total"] == 15
    assert result.summary["matched"] == 15
    assert result.summary["mismatch"] == 0
    assert result.summary["undecidable"] == 0
    assert result.summary["all_coordinates_matched"] is True

    if mode == "checkpoint":
        # checkpoint 反传沿用重算路径，梯度必须与 full 完全一致
        full = grad_check(
            batch=batch, seed=7, coordinates=coords, epsilon=1e-6,
            mode="full", hidden_sizes=hidden, num_classes=4, keep_prob=1.0,
        )
        for c_full, c_ckpt in zip(full.coordinates, result.coordinates):
            assert c_full.backprop_grad == c_ckpt.backprop_grad
            assert c_full.central_diff == c_ckpt.central_diff
        # 单批：每批重算层数 = 5 - 留存层数
        assert result.recompute_count == NUM_WEIGHT_LAYERS - len(set(keep))


def test_checkpoint_recompute_count_in_gradcheck_backprop():
    batch, hidden = _spot_batch(batch_size=3)
    coords = [{"layer": 1, "param": "b", "col": 0}]
    res = grad_check(
        batch=batch, seed=1, coordinates=coords, epsilon=1e-6,
        mode="checkpoint", keep_layers=[2, 4], hidden_sizes=hidden,
        num_classes=4, keep_prob=1.0,
    )
    # 每批 5 - 2 = 3 层重算；单批 -> 3
    assert res.recompute_count == 3


def test_gradcheck_base_loss_matches_train_first_batch():
    # 同 seed/配置下，抽检的基线参数与掩码必须与 /train 第一批完全同源
    from app.model import train

    batch, hidden = _spot_batch(seed=11, batch_size=5)
    single = [batch]
    train_res = train(
        batches=single, seed=11, mode="full", keep_layers=None,
        hidden_sizes=hidden, num_classes=4, keep_prob=0.5, learning_rate=0.01,
    )
    gc = grad_check(
        batch=batch, seed=11,
        coordinates=[{"layer": 5, "param": "W", "row": 0, "col": 0}],
        epsilon=1e-6, mode="full", hidden_sizes=hidden,
        num_classes=4, keep_prob=0.5,
    )
    assert gc.base_loss == train_res.losses[0]


def test_gradcheck_does_not_mutate_shared_params():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(4, 3))
    y = rng.integers(0, 2, size=4)
    sizes = [3, 5, 5, 5, 5, 2]
    params = _init_params(sizes, np.random.default_rng(3))
    masks = [np.ones((4, 5)) for _ in range(4)]
    before = [{"W": p["W"].copy(), "b": p["b"].copy()} for p in params]

    check_coordinates(
        x, y, params, masks,
        [{"layer": 2, "param": "W", "row": 1, "col": 2},
         {"layer": 4, "param": "b", "col": 3}],
        epsilon=1e-6, mode="full",
    )
    for p, b in zip(params, before):
        assert np.array_equal(p["W"], b["W"])
        assert np.array_equal(p["b"], b["b"])


def test_gradcheck_draws_no_extra_random_numbers():
    # 初始化 5 次 normal + 单批 4 次掩码 binomial；差分前向与反传不得再抽随机数
    import app.gradcheck as gc_mod

    real_default = np.random.default_rng
    calls = {"normal": 0, "binomial": 0}

    def counting_rng(seed):
        real = real_default(seed)
        wrapped = MagicMock(wraps=real)

        def fake_normal(*a, **k):
            calls["normal"] += 1
            return real.normal(*a, **k)

        def fake_binomial(*a, **k):
            calls["binomial"] += 1
            return real.binomial(*a, **k)

        wrapped.normal.side_effect = fake_normal
        wrapped.binomial.side_effect = fake_binomial
        return wrapped

    batch, hidden = _spot_batch(seed=5, batch_size=4, input_dim=4, num_classes=3)
    coords = _all_layer_coordinates(input_dim=4, hidden_sizes=[8, 8, 8, 8], num_classes=3)
    try:
        np.random.default_rng = counting_rng  # type: ignore[assignment]
        grad_check(
            batch=batch, seed=99, coordinates=coords, epsilon=1e-6,
            mode="checkpoint", keep_layers=[2], hidden_sizes=[8, 8, 8, 8],
            num_classes=3, keep_prob=0.5,
        )
    finally:
        np.random.default_rng = real_default  # type: ignore[assignment]

    assert calls == {"normal": 5, "binomial": 4}


def test_crafted_exact_relu_kink_is_undecidable():
    # 手工构造精确折点：层 1 单元 0 的基线预激活 z1[0,0] = 0
    layer_sizes = [2, 2, 2, 2, 2, 2]  # 输入2 + 4 隐藏层(宽2) + 2 类
    x = np.array([[1.0, 1.0]])
    y = np.array([0])
    params = _init_params(layer_sizes, np.random.default_rng(0))
    params[0]["W"][:, 0] = 0.0
    params[0]["b"][0] = 0.0
    masks = [np.ones((1, 2), dtype=np.float64) for _ in range(4)]

    result = check_coordinates(
        x, y, params, masks,
        [{"layer": 1, "param": "W", "row": 0, "col": 0}],
        epsilon=0.1, mode="full",
    )
    c = result.coordinates[0]
    assert c.verdict == VERDICT_UNDECIDABLE
    assert c.relu_branch_changed is True
    assert c.branch_change_count >= 1
    # 首个切换位置必须是构造的 (层1, 样本0, 单元0)
    assert c.branch_changes[0] == {"layer": 1, "sample": 0, "unit": 0}
    # 数值字段仍然返回（差分本身照算，只是不作为吻合证据）
    assert np.isfinite(c.backprop_grad)
    assert np.isfinite(c.central_diff)


def _naive_central_diff(x, y, params, coord, eps):
    """测试内独立的朴素前向 + 中心差分（不经过 app.gradcheck 的差分实现）。"""
    layer, param, row, col = coord

    def loss_of(work):
        a = x
        for l in range(NUM_WEIGHT_LAYERS - 1):  # 4 个隐藏层：线性 + ReLU + 全 1 掩码
            z = a @ work[l]["W"] + work[l]["b"]
            a = np.maximum(z, 0.0)
        logits = a @ work[-1]["W"] + work[-1]["b"]
        shifted = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(shifted)
        probs /= probs.sum(axis=1, keepdims=True)
        return float(-np.log(probs[np.arange(x.shape[0]), y]).mean())

    def clone():
        return [{"W": p["W"].copy(), "b": p["b"].copy()} for p in params]

    base_value = params[layer - 1][param][row, col] if param == "W" \
        else params[layer - 1]["b"][col]
    p_plus, p_minus = clone(), clone()
    if param == "W":
        p_plus[layer - 1]["W"][row, col] = base_value + eps
        p_minus[layer - 1]["W"][row, col] = base_value - eps
    else:
        p_plus[layer - 1]["b"][col] = base_value + eps
        p_minus[layer - 1]["b"][col] = base_value - eps
    return (loss_of(p_plus) - loss_of(p_minus)) / (2.0 * eps)


def test_random_region_match_with_independent_reference_and_mismatch_branch():
    # 固定种子的随机网络 + keep_prob=1（掩码全 1），所选坐标梯度非平凡且无折点切换
    batch, hidden = _spot_batch(seed=7)
    x, y = batch["x"], batch["y"]
    layer_sizes = [6, *hidden, 4]
    params = _init_params(layer_sizes, np.random.default_rng(7))
    masks = [np.ones((x.shape[0], hidden[l - 1])) for l in range(1, 5)]
    coord = {"layer": 1, "param": "W", "row": 2, "col": 3}
    eps = 1e-6

    result = check_coordinates(x, y, params, masks, [coord], eps, mode="full")
    c = result.coordinates[0]
    assert c.relu_branch_changed is False
    assert c.verdict == VERDICT_MATCHED
    assert abs(c.backprop_grad) > 1e-6  # 非平凡梯度，避免对称网络零梯度的平凡吻合
    assert c.abs_error <= 1e-5
    assert c.abs_error < 1e-8

    ref_cd = _naive_central_diff(x, y, params, (1, "W", 2, 3), eps)
    assert abs(c.backprop_grad - ref_cd) < 1e-8
    assert abs(c.central_diff - ref_cd) < 1e-8

    # 把阈值收紧到 1e-12：该坐标 ~1e-10 量级的差分误差必然超过阈值 -> mismatch，
    # 且无分支切换，证明 mismatch 是数值判定分支而非折点分支
    tight = check_coordinates(
        x, y, params, masks, [coord], eps, mode="full", tolerance=1e-12,
    )
    tc = tight.coordinates[0]
    assert tc.relu_branch_changed is False
    assert tc.verdict == VERDICT_MISMATCH
    assert tc.abs_error > 1e-12


def test_fd_forward_releases_all_activations_immediately():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(3, 5))
    y = rng.integers(0, 2, size=3)
    sizes = [5, 6, 6, 6, 6, 2]
    params = _init_params(sizes, rng)
    masks = [rng.binomial(1, 0.5, size=(3, 6)).astype(np.float64) / 0.5
             for _ in range(4)]
    tracker = MemoryTracker()
    loss, branches = _fd_forward(x, y, params, masks, tracker)

    assert np.isfinite(loss)
    # 差分激活（gc_z*/gc_a*/gc_z5）必须全部释放，tracker 存活条目为 0
    assert tracker.alive_names() == []
    assert tracker.current_bytes == 0
    assert tracker.peak_bytes > 0  # 峰值仍被统计
    assert len(branches) == 4
    for l, b in enumerate(branches, start=1):
        assert b.dtype == bool
        assert b.shape == (3, sizes[l])


def test_each_coordinate_does_exactly_two_diff_forwards():
    # 3 个坐标 -> 恰好 6 次差分前向；基线反传（full 路径）只执行 1 次
    from unittest.mock import patch

    batch, hidden = _spot_batch(seed=8, batch_size=4, input_dim=4, num_classes=3)
    coords = [
        {"layer": 1, "param": "W", "row": 0, "col": 0},
        {"layer": 3, "param": "b", "col": 1},
        {"layer": 5, "param": "W", "row": 0, "col": 0},
    ]
    import app.gradcheck as gc_mod

    with patch.object(gc_mod, "_fd_forward", wraps=gc_mod._fd_forward) as fd_mock, \
         patch.object(gc_mod, "_full_batch", wraps=gc_mod._full_batch) as bp_mock:
        result = grad_check(
            batch=batch, seed=2, coordinates=coords, epsilon=1e-6,
            mode="full", hidden_sizes=[8, 8, 8, 8], num_classes=3, keep_prob=1.0,
        )
    assert fd_mock.call_count == 2 * len(coords)
    assert bp_mock.call_count == 1
    assert all(c.verdict == VERDICT_MATCHED for c in result.coordinates)

    # checkpoint 路径同理：基线反传走一次 _checkpoint_batch
    with patch.object(gc_mod, "_fd_forward", wraps=gc_mod._fd_forward) as fd_mock, \
         patch.object(gc_mod, "_checkpoint_batch", wraps=gc_mod._checkpoint_batch) as ck_mock:
        grad_check(
            batch=batch, seed=2, coordinates=coords, epsilon=1e-6,
            mode="checkpoint", keep_layers=[2], hidden_sizes=[8, 8, 8, 8],
            num_classes=3, keep_prob=1.0,
        )
    assert fd_mock.call_count == 2 * len(coords)
    assert ck_mock.call_count == 1


def test_invalid_coordinates_raise():
    batch, hidden = _spot_batch(input_dim=4)
    with pytest.raises(ValueError):
        grad_check(batch=batch, seed=1,
                   coordinates=[{"layer": 6, "param": "W", "row": 0, "col": 0}],
                   epsilon=1e-6, hidden_sizes=[8, 8, 8, 8], num_classes=3)
    with pytest.raises(ValueError):
        grad_check(batch=batch, seed=1,
                   coordinates=[{"layer": 1, "param": "W", "row": 99, "col": 0}],
                   epsilon=1e-6, hidden_sizes=hidden, num_classes=4)
    with pytest.raises(ValueError):
        grad_check(batch=batch, seed=1,
                   coordinates=[{"layer": 1, "param": "W"}],
                   epsilon=1e-6, hidden_sizes=hidden, num_classes=4)
    with pytest.raises(ValueError):
        grad_check(batch=batch, seed=1,
                   coordinates=_all_layer_coordinates(),
                   epsilon=0.0, hidden_sizes=hidden, num_classes=4)
    with pytest.raises(ValueError):
        grad_check(batch=batch, seed=1,
                   coordinates=[], epsilon=1e-6, hidden_sizes=hidden, num_classes=4)
