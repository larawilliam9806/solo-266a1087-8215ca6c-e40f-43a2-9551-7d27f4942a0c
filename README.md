# 共享推理主机（多条分拣线共用）

多条分拣线共用一台推理主机，各自使用自己的分类模型。本服务是一个 **单进程** FastAPI + NumPy 推理 API：客户端提交模型名和图像特征，服务用随附的本地权重（`.npz`）返回类别。

## 运行

### Docker Compose（推荐）

```bash
docker compose up --build
```

镜像构建时会用 `scripts/generate_weights.py` 生成三条演示分拣线的权重（`line_alpha` / `line_beta` / `line_gamma`），服务监听 `8000` 端口。挂载自己的权重目录即可替换：

```yaml
volumes:
  - ./weights:/data/weights:ro
```

### 本地开发

```bash
pip install -r requirements.txt
python -I scripts/generate_weights.py        # 生成 ./weights
MODEL_DIR=./weights uvicorn app.main:app --port 8000
```

## 配置（环境变量）

| 变量 | 默认值 | 说明 |
|---|---|---|
| `MODEL_DIR` | 容器内 `/data/weights`，本地 `./weights` | 权重文件目录（`<模型名>.npz`） |
| `MEMORY_LIMIT_BYTES` | `67108864`（镜像）/ `268435456`（代码默认） | 驻留 + 加载中模型的权重字节总限额 |

> 内存账本在单进程内维护，请勿用 `--workers >1` 扩容（每个进程会有各自独立的限额）。

## API

### `POST /infer`

```json
{"model": "line_alpha", "features": [0.12, -0.03, ...]}
```

响应：

```json
{"model": "line_alpha", "class_index": 4, "label": "paper", "scores": [...]}
```

错误码：

| 状态码 | 含义 |
|---|---|
| 400 | 特征维度与模型输入维度不符 |
| 404 | 未知模型名（无对应权重文件） |
| 500 | 权重加载失败（等待该次加载的所有请求都会收到此错误；同一份坏文件的后续请求直接返回缓存的同一错误） |
| 503 | 内存放不下且无可卸载的闲置模型（"忙"，带 `Retry-After: 1`） |

### 其他端点

- `GET /healthz` — 健康检查
- `GET /models` — 磁盘上的模型及其状态（`resident` / `loading` / `failed` / `absent`）与字节数；`failed` 表示该文件上次加载因内容问题失败且错误已被缓存
- `GET /stats` — 限额、已用、预留（加载中）字节数、已缓存的坏文件错误数（`cached_bad_files`）与各模型在途请求数

## 内存与并发语义

- **统一记账**：驻留模型和加载中的模型都按**实际打开的**权重文件的完整字节数计入 `MEMORY_LIMIT_BYTES`（`used + reserved ≤ limit`）。加载前先打开文件并 `fstat`，即使路径刚被原子替换，记账的也是真正读取的那份文件。
- **只卸载闲置模型**：空间不足时按 LRU 顺序卸载没有在途推理（`inflight == 0`）的驻留模型；腾出的空间仍不够时直接返回 503"忙"，绝不抢占正在推理的模型。
- **共享加载**：同一模型尚未驻留时，并发请求共享同一次加载（一个 asyncio Task）；加载在线程中执行，其他驻留模型的推理照常进行，互不阻塞。
- **坏文件错误缓存**：`.npz` 格式损坏、缺少必需数组或数组形状错误属于确定性内容错误——同一份文件重读多少次都不会成功。首次失败后，错误按**文件身份**（设备号 + inode + 大小 + mtime）缓存；后续请求命中缓存直接返回同一个 500，**跳过权重读取、内存预留和模型淘汰**，不会再反复挤掉其他产线已驻留的模型。
- **临时故障可重试**：打开文件或读盘遇到 `OSError`（临时 I/O 故障）时不写缓存，释放预留字节，后续请求正常重试。
- **原子替换即新版本**：部署请用"写临时文件 + 原子 rename"的方式更新同名 `.npz`（新 inode）。缓存按文件身份识别，下一次冷加载一定读新文件；若旧加载在替换后才失败，错误只记在它实际读取的旧文件上，不会误伤新文件。缓存容量有上限（1024 条，最久未更新先淘汰），不会无限增长。

## 权重格式

每个模型一个未压缩 `.npz` 文件（文件名即模型名），包含三个数组：

- `W`：`float32`，形状 `(n_features, n_classes)`
- `b`：`float32`，形状 `(n_classes,)`
- `labels`：字符串数组，形状 `(n_classes,)`

推理即 `argmax(features @ W + b)`。`scripts/generate_weights.py` 可生成演示权重。

## 试用

```bash
# 每条线各推理一次（脚本内置各模型的特征维度）
python scripts/client_demo.py

# 8 个并发请求打向同一条线（观察共享加载）
python scripts/client_demo.py --model line_alpha --parallel 8

# 观察内存状态
curl -s localhost:8000/stats | jq
```

**演示卸载与忙**：把限额调到只放得下一个模型（如 `MEMORY_LIMIT_BYTES=300000`），先后请求两个模型，`/stats` 里可以看到闲置模型被卸载；把限额调到小于最大模型（如 `100000`），请求该模型会返回 503。

**演示坏文件缓存**：往权重目录里写一个损坏的文件（如 `echo garbage > weights/line_beta.npz`，挂载了本地目录时），第一次请求返回 500 并缓存该错误；之后请求同一文件立即返回同样的 500（`/models` 中显示 `failed`，`/stats` 里 `cached_bad_files` 为 1），其他驻留模型不受影响。用原子替换修复（`python -I scripts/generate_weights.py` 重新生成后 `mv` 覆盖，或写临时文件再 `mv -T`），下一次请求即正常加载新文件。

## 测试

```bash
pip install -r requirements-dev.txt
pytest
```

测试覆盖：共享加载（并发只加载一次）、加载失败全员报错并释放预留、坏文件错误缓存（不重复读盘/预留/淘汰，同一错误原样返回）、临时 I/O 故障不缓存可重试、原子替换后下一次冷加载读新文件、替换期间旧加载失败的错误归属、按实际打开文件的字节数记账、LRU 卸载闲置模型、在途模型不可卸载时返回忙、加载中模型计入限额、驻留模型在他人加载期间照常推理，以及 API 层的状态码映射。

## 结构

```
app/
  manager.py   # 模型驻留/加载/卸载与内存账本（核心）
  main.py      # FastAPI 端点与错误码映射
scripts/
  generate_weights.py  # 生成演示权重
  client_demo.py       # 演示客户端（仅标准库）
tests/         # pytest 单元与 API 测试
Dockerfile / docker-compose.yml
```
