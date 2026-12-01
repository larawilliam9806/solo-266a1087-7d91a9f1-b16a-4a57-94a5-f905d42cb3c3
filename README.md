# 训练试跑 API：激活留存 vs 重算（FastAPI + NumPy）

一个纯 NumPy 实现的小型全连接网络训练试跑服务，用来回答：**少留几层激活能省多少
内存、要多算多少次前向？**

- 网络：输入 → `[全连接 → ReLU → Dropout] × 4` → 全连接 → Softmax 交叉熵
- 共 **5 个权重层**（编号 1..5），层 1..4 为隐藏层（ReLU + inverted dropout），
  层 5 为输出层；优化器为固定学习率 SGD，权重 He 正态初始化、偏置置零
- 所有计算使用 `float64`，相同种子与批次下两种模式结果按位一致

## 两种激活留存模式

| 模式 | 前向留存内容 | 缺失激活如何取得 |
| --- | --- | --- |
| `full` | 全部预激活 `z`、激活 `a` 与 dropout 掩码 | 不需要重算 |
| `checkpoint` | 输入 `a0`、`keep_layers` 指定层的 `a_l` 与 `z_l`（留存层反传所需的前向状态），以及全部 dropout 掩码 | 反传时从前面**最近的留存层**输出开始重算；没有留存层就从网络输入开始 |

约定与口径：

- **重算次数**：每执行一层计一次。每个未留存层每批恰好重算一次，因此每批重算
  次数 = `5 − len(keep_layers)`；返回值为跨所有批次的累计值。
- **重算暂存**：重算产生的临时激活只在当前段内存活，段末立即释放，但其字节数
  计入峰值统计。
- **字节峰值**：仅统计**激活与 dropout 掩码**两类张量（含输入、含重算暂存），
  权重、偏置、梯度、优化器状态不计入；峰值取整个训练过程中的最大值，不回落。
- **随机序列**：权重初始化与所有 dropout 掩码共用一个
  `numpy.random.Generator`；掩码在每批首次前向时按层顺序一次性抽取，重算只
  复用已生成的掩码、**绝不重新抽样**，因此重算不会改变下一批使用的随机序列。

## 启动（Docker Compose）

```bash
docker compose up --build
# 服务监听 http://localhost:8000，交互文档 http://localhost:8000/docs
```

## API

### `POST /train`

请求体：

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `seed` | int | 随机种子（同时控制初始化与 dropout 掩码） |
| `batches` | 数组 | 按训练顺序排列的批次，每项含 `x`（`[B, D]` 二维）与 `y`（长度 `B` 的标签） |
| `mode` | string | `full`（默认）或 `checkpoint` |
| `keep_layers` | int 数组 / null | checkpoint 模式留存输出的层号（1..5）；缺省/空数组表示除输入外不留层 |
| `hidden_sizes` | 4 个 int | 四个隐藏层宽度，默认 `[16,16,16,16]` |
| `num_classes` | int / null | 类别数，缺省由标签自动推断 |
| `keep_prob` | float | dropout 保留概率，范围 `(0, 1]`，默认 0.5 |
| `learning_rate` | float | SGD 学习率，默认 0.01 |

响应体：`losses`（逐步损失）、`final_weights`（各层 W/b）、
`peak_activation_bytes`（激活与掩码合计字节峰值）、`recompute_count`（累计重算
次数）、`layer_sizes`。

### `POST /train/compare`

同一份种子与批次同时跑 `full` 与 `checkpoint`，返回两种模式的峰值、重算次数、
`peak_bytes_saved`、`extra_recomputations`，以及逐步损失与最终权重的
**按位一致**判定（`losses_bitwise_equal` / `weights_bitwise_equal`）。

### `POST /gradcheck`（单批梯度抽检，不执行 SGD）

改动反传代码后，用一个带标签批次和若干权重坐标，核对现有反传路径给出的梯度。
请求体：

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `seed` | int | 随机种子；按与 `/train` 首批相同的序列初始化参数并抽取本批 dropout 掩码 |
| `batch` | 对象 | **单个**带标签批次 `{x: [B,D], y: [B]}`；也兼容 `/train` 风格的 `batches`（取首项）或顶层 `x`/`y` |
| `coordinates` | 数组 | 权重坐标列表，每项 `{layer: 1..5, param: "W"\|"b", row, col}`；`W` 用 `row`/`col`（也支持按行主序的扁平 `index`），`b` 只用 `col`（或 `index`）。兼容别名 `name/kind/type`、`i/r`、`j/c/column` |
| `epsilon` | float | 中心差分步长 ε，默认 `1e-6`，必须为正 |
| `tolerance` | float | 吻合阈值，默认 `1e-5`（需求口径：绝对误差 ≤ 1e-5 算吻合） |
| `mode` | string | 反传路径：`full`（默认）或 `checkpoint`，沿用现有两条反传实现 |
| `keep_layers` | int 数组 / null | checkpoint 模式留存层号，语义同 `/train` |
| `hidden_sizes` | 4 个 int | 四个隐藏层宽度，默认 `[16,16,16,16]` |
| `num_classes` | int / null | 类别数，缺省由本批标签推断 |
| `keep_prob` | float | dropout 保留概率，默认 0.5 |
| `learning_rate` | float | 仅为训练配置兼容而接收，**抽检不做 SGD，该字段被忽略** |

口径与保证：

- **同一份初始参数**：所有坐标都从 `seed` 初始化出的同一份参数出发；抽检全程
  不更新权重。基线反传只执行一次（所有坐标共享该梯度），每个坐标只额外做
  `(θ+ε)`、`(θ−ε)` 两次差分前向。
- **掩码复用**：本批 4 层 dropout 掩码在初始化后按层顺序抽取一次，基线反传与
  全部正负扰动前向复用同一批掩码，绝不重新抽样。
- **ReLU 分支切换 → 无法判定**：每次差分前向暂存各隐藏层的 `z > 0` 布尔分支
  标记；若任一 ReLU（任一样本、任一单元）在正负两次扰动下分支不同，该坐标
  `verdict="undecidable"`（中心差分跨过折点，不能作为梯度证据），并在
  `branch_changes` 给出切换位置（`layer/sample/unit`，`branch_change_count`
  为总数）。分支判定优先于数值判定。
- **checkpoint 释放纪律**：差分前向是轻量前向，只取标量损失与分支标记；
  z/a/logits 逐层登记到内存跟踪器、消费后立即释放，前向结束存活条目为 0，
  仅 ReLU 布尔标记暂存到正负对比完成。
- 响应每个坐标含 `backprop_grad`（反传梯度）、`central_diff`（中心差分）、
  `abs_error`、`tolerance`、`verdict`（`matched` / `mismatch` /
  `undecidable`）、`matched`（布尔）、`relu_branch_changed` 与分支位置；
  顶层 `summary` 给出四类计数与 `all_coordinates_matched` 等汇总，另有
  `base_loss`、`backprop_recompute_count`、
  `finite_diff_peak_activation_bytes`、`layer_sizes` 等上下文。
- 别名路径 `POST /grad_check`、`POST /train/gradcheck` 与规范路径 `/gradcheck`
  完全等价。

实测（`examples/gradcheck_demo.py` 的固定载荷，ε=1e-6）：15 个覆盖 5 层
W/b 的坐标在 full 与 checkpoint 下全部 `matched`，最大绝对误差约
3.3e-10；构造精确 ReLU 折点（或用大步长）时坐标正确返回 `undecidable`。

### `GET /health`

健康检查。

## curl 示例

```bash
# 全留存
curl -s localhost:8000/train -H 'Content-Type: application/json' -d '{
  "seed": 42,
  "batches": [
    {"x": [[0.1, -0.2], [0.3, 0.4]], "y": [0, 1]},
    {"x": [[-0.5, 0.2], [0.7, -0.1]], "y": [1, 0]}
  ],
  "mode": "full"
}'

# 只留第 2 层输出，其余反传时重算
curl -s localhost:8000/train -H 'Content-Type: application/json' -d '{
  "seed": 42,
  "batches": [
    {"x": [[0.1, -0.2], [0.3, 0.4]], "y": [0, 1]},
    {"x": [[-0.5, 0.2], [0.7, -0.1]], "y": [1, 0]}
  ],
  "mode": "checkpoint",
  "keep_layers": [2]
}'

# 两种模式一键对比
curl -s localhost:8000/train/compare -H 'Content-Type: application/json' -d '{
  "seed": 42,
  "batches": [
    {"x": [[0.1, -0.2], [0.3, 0.4]], "y": [0, 1]}
  ],
  "keep_layers": [2]
}'

# 单批梯度抽检：5 个坐标，反传梯度 vs 中心差分（checkpoint 反传，留第 2 层）
curl -s localhost:8000/gradcheck -H 'Content-Type: application/json' -d '{
  "seed": 42,
  "batch": {
    "x": [[0.1, -0.2], [0.3, 0.4], [-0.5, 0.2], [0.7, -0.1]],
    "y": [0, 1, 2, 1]
  },
  "coordinates": [
    {"layer": 1, "param": "W", "row": 0, "col": 0},
    {"layer": 1, "param": "b", "col": 0},
    {"layer": 4, "param": "W", "row": 1, "col": 2},
    {"layer": 5, "param": "W", "row": 0, "col": 1},
    {"layer": 5, "param": "b", "col": 2}
  ],
  "epsilon": 1e-6,
  "mode": "checkpoint",
  "keep_layers": [2],
  "hidden_sizes": [8, 8, 8, 8],
  "num_classes": 3,
  "keep_prob": 1.0
}'

# ReLU 分支切换演示：大步长使层 1 某 ReLU 在正负扰动间换分支 -> undecidable
curl -s localhost:8000/gradcheck -H 'Content-Type: application/json' -d '{
  "seed": 0,
  "batch": {"x": [[1.0, 1.0]], "y": [0]},
  "coordinates": [{"layer": 1, "param": "W", "row": 0, "col": 0}],
  "epsilon": 5.0,
  "hidden_sizes": [2, 2, 2, 2],
  "num_classes": 2,
  "keep_prob": 1.0
}'
```

也可不经 HTTP 直接跑引擎对比：

```bash
python examples/run_demo.py --local
python examples/run_demo.py            # 走 HTTP（需先启动服务）
```

梯度抽检附带可直接调用的示例（常规 15 坐标吻合 + 折点 `undecidable` 演示，
HTTP 模式只用标准库，`--local` 直接调引擎）：

```bash
python examples/gradcheck_demo.py      # 走 HTTP（需先 docker compose up 或 uvicorn 启动）
python examples/gradcheck_demo.py --local
```

## 本地开发与自测

```bash
pip install -r requirements.txt
pip install -r requirements-dev.txt   # pytest 与 TestClient 所需 httpx
pytest                               # 40 个用例：数值一致性、重算计数、RNG、内存口径、
                                     # API，以及梯度抽检吻合 / ReLU 分支切换 / 释放纪律
python examples/gradcheck_demo.py --local   # 梯度抽检示例（引擎直调）
uvicorn app.main:app --reload
```

## 目录结构

```
app/
  main.py        FastAPI 路由与请求/响应模型（/train、/train/compare、/gradcheck）
  model.py       网络前向/反传、full 与 checkpoint 两条训练路径
  gradcheck.py   单批梯度抽检：坐标解析、中心差分、ReLU 分支比对、判定与结果序列化
  memory.py      激活与掩码的字节峰值跟踪器
examples/
  run_demo.py        HTTP / 本地两种试跑方式（训练对比）
  gradcheck_demo.py  梯度抽检可直接调用示例（HTTP / --local，含折点切换演示）
tests/
  test_model.py         训练引擎测试
  test_api.py           训练相关 API 测试
  test_gradcheck.py     梯度抽检引擎测试（吻合、分支切换、RNG、释放、边界）
  test_gradcheck_api.py 梯度抽检 HTTP 端到端测试（含别名与 400/422）
Dockerfile, docker-compose.yml, requirements.txt, requirements-dev.txt
```
