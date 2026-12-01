"""``POST /gradcheck``（含别名路径 ``/train/gradcheck``）的端到端测试。"""

import numpy as np
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def _spot_payload(mode="full", keep_layers=None):
    rng = np.random.default_rng(7)
    batch = {
        "x": rng.normal(size=(12, 6)).tolist(),
        "y": rng.integers(0, 4, size=12).tolist(),
    }
    dims = [6, 16, 16, 16, 16, 4]
    coordinates = []
    for layer in range(1, 6):
        fan_in, fan_out = dims[layer - 1], dims[layer]
        coordinates.append({"layer": layer, "param": "W", "row": 0, "col": 0})
        coordinates.append({
            "layer": layer, "param": "W",
            "row": min(2, fan_in - 1), "col": min(3, fan_out - 1),
        })
        coordinates.append({"layer": layer, "param": "b", "col": min(2, fan_out - 1)})
    payload = {
        "seed": 7,
        "batch": batch,
        "coordinates": coordinates,
        "epsilon": 1e-6,
        "tolerance": 1e-5,
        "mode": mode,
        "hidden_sizes": [16, 16, 16, 16],
        "num_classes": 4,
        "keep_prob": 1.0,
    }
    if keep_layers is not None:
        payload["keep_layers"] = keep_layers
    return payload


def test_gradcheck_endpoint_full_matches():
    resp = client.post("/gradcheck", json=_spot_payload(mode="full"))
    assert resp.status_code == 200, resp.text
    body = resp.json()

    assert body["tolerance"] == 1e-5
    assert body["epsilon"] == 1e-6
    assert body["mode"] == "full"
    assert body["backprop_path"] == "full"
    assert body["batch_size"] == 12
    assert body["layer_sizes"] == [6, 16, 16, 16, 16, 4]
    assert len(body["coordinates"]) == 15

    for c in body["coordinates"]:
        assert {"backprop_grad", "central_diff", "abs_error", "verdict",
                "relu_branch_changed", "branch_changes"} <= set(c)
        assert c["verdict"] == "matched"
        assert c["matched"] is True
        assert c["abs_error"] <= 1e-5
        assert c["relu_branch_changed"] is False

    summary = body["summary"]
    assert summary == {
        "total": 15, "matched": 15, "mismatch": 0, "undecidable": 0,
        "all_decidable_matched": True, "all_coordinates_matched": True,
    }
    assert body["finite_diff_peak_activation_bytes"] > 0


def test_gradcheck_endpoint_checkpoint_uses_same_grads():
    full = client.post("/gradcheck", json=_spot_payload(mode="full")).json()
    ckpt_resp = client.post(
        "/gradcheck", json=_spot_payload(mode="checkpoint", keep_layers=[2])
    )
    assert ckpt_resp.status_code == 200, ckpt_resp.text
    ckpt = ckpt_resp.json()

    assert ckpt["mode"] == "checkpoint"
    assert ckpt["backprop_recompute_count"] == 4  # 单批 5 层 - 留存第 2 层
    assert ckpt["summary"]["all_coordinates_matched"] is True
    for c_f, c_c in zip(full["coordinates"], ckpt["coordinates"]):
        assert c_f["coordinate"] == c_c["coordinate"]
        assert c_f["backprop_grad"] == c_c["backprop_grad"]
        assert c_c["verdict"] == "matched"


def test_gradcheck_endpoint_branch_switch_is_undecidable():
    # 大步长 + 确定性小批次：层 1 W[0,0] 的正负扰动必然让某个 ReLU 换分支
    payload = {
        "seed": 0,
        "batch": {"x": [[1.0, 1.0]], "y": [0]},
        "coordinates": [{"layer": 1, "param": "W", "row": 0, "col": 0}],
        "epsilon": 5.0,
        "mode": "full",
        "hidden_sizes": [2, 2, 2, 2],
        "num_classes": 2,
        "keep_prob": 1.0,
    }
    resp = client.post("/gradcheck", json=payload)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    c = body["coordinates"][0]
    assert c["verdict"] == "undecidable"
    assert c["matched"] is False
    assert c["relu_branch_changed"] is True
    assert c["branch_change_count"] >= 1
    assert c["branch_changes"][0] == {"layer": 1, "sample": 0, "unit": 0}
    assert body["summary"]["undecidable"] == 1
    assert body["summary"]["all_coordinates_matched"] is False


def test_gradcheck_alias_path_and_field_aliases():
    payload = {
        "seed": 1,
        "batches": [{"x": [[0.5, -0.5], [0.2, 0.8]], "y": [0, 1]}],
        "coords": [
            {"layer": 1, "name": "W", "i": 0, "j": 0},
            {"layer": 5, "name": "b", "j": 1},
        ],
        "eps": 1e-6,
        "mode": "full",
        "hidden_sizes": [4, 4, 4, 4],
        "num_classes": 2,
        "keep_prob": 1.0,
    }
    resp = client.post("/train/gradcheck", json=payload)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert [c["coordinate"] for c in body["coordinates"]] == [
        {"layer": 1, "param": "W", "row": 0, "col": 0},
        {"layer": 5, "param": "b", "row": 0, "col": 1},
    ]
    assert body["summary"]["mismatch"] == 0
    assert all(c["verdict"] == "matched" for c in body["coordinates"])

    # 另一个 snake_case 别名路径 /grad_check 同样可用
    resp2 = client.post("/grad_check", json=payload)
    assert resp2.status_code == 200, resp2.text
    assert resp2.json()["summary"]["all_coordinates_matched"] is True


def test_gradcheck_validation_errors():
    # 坐标越界 -> 引擎 ValueError -> 400
    bad_coord = {
        "seed": 1,
        "batch": {"x": [[0.1, 0.2], [0.3, 0.4]], "y": [0, 1]},
        "coordinates": [{"layer": 1, "param": "W", "row": 99, "col": 0}],
        "epsilon": 1e-6,
        "hidden_sizes": [4, 4, 4, 4],
        "num_classes": 2,
    }
    resp = client.post("/gradcheck", json=bad_coord)
    assert resp.status_code == 400
    assert "越界" in resp.json()["detail"]

    # 非法 mode -> pydantic 422
    bad_mode = _spot_payload()
    bad_mode["mode"] = "bogus"
    assert client.post("/gradcheck", json=bad_mode).status_code == 422

    # epsilon 非正 -> pydantic 422
    zero_eps = _spot_payload()
    zero_eps["epsilon"] = 0.0
    assert client.post("/gradcheck", json=zero_eps).status_code == 422

    # 缺少批次 -> 400
    no_batch = {"seed": 1, "coordinates": [{"layer": 1, "param": "b", "col": 0}],
                "epsilon": 1e-6}
    resp = client.post("/gradcheck", json=no_batch)
    assert resp.status_code == 400


def test_train_endpoint_still_works_after_gradcheck_added():
    resp = client.post("/train", json={
        "seed": 42,
        "batches": [{"x": [[0.1, -0.2], [0.3, 0.4]], "y": [0, 1]}],
        "mode": "full",
    })
    assert resp.status_code == 200
    assert len(resp.json()["losses"]) == 1
