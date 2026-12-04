# Token Packing API —— 微调语言模型的单训练端打包 API

微调时短样本右侧补齐会浪费算力。本服务用 FastAPI 实现一个**单训练端打包接口**：
生产端陆续提交编号唯一的 token ID 序列，服务端按轮次配置把样本整条打包、
用“填充位最少”的组合算法凑包，返回补齐后的训练张量（token、样本内位置、
块内因果掩码、下一 token 标签、损失掩码），训练端凭包号领取与确认。

- 技术栈：FastAPI + Pydantic v2 + asyncio（进程内状态，单容器/单进程即可）
- 交互文档：启动后打开 <http://localhost:8000/docs>（根路径 `/` 会自动跳转 `/docs`）
- 附端到端样例：`examples/demo_client.py`（仅标准库）、`examples/curl_walkthrough.sh`

---

## 1. 需求实现对照

| 需求 | 实现位置 / 行为 |
| --- | --- |
| 开轮填包长，至多 256 | `POST /rounds` 的 `pack_len`，Pydantic 约束 `1..=256`，越界 422 |
| 期望最低 token 数 | `min_tokens`；当前最优组合真实 token ≥ 它时立即提前封包 |
| 领包最长等待时间 | `claim_wait_seconds`（秒，≥0）；既是凑包等新样本的预算，也是 claim 长轮询预算，到点用当前最优组合封包 |
| 未确认样本数上限 | `max_unconfirmed_samples`；未确认样本（待队列 + 唯一未确认包内）达限后，新提交返回 `409 unconfirmed_quota_exceeded` |
| 生产端陆续提交编号唯一的 token ID 序列，最后报送完 | `POST /rounds/{id}/samples`（`sample_id` 轮次内唯一，重复 409；不传则自动编号）；`POST /rounds/{id}/finish` |
| 样本整条入包，长度不超包长 | 提交时校验 `len(token_ids) <= pack_len`，超长 `422 sample_too_long`；打包从不拆分样本 |
| 样本数达限拒收 | 同上配额校验 |
| 每包纳入最早未领样本 | 选组合时强制包含队列队首（FIFO） |
| 封包时选填充位最少的组合 | 强制队首后，对其余样本做精确 0/1 子集和 DP（容量 `pack_len - head_len ≤ 255`），取可达最大总长度 = 最小填充 |
| 未达期望量时等新样本，等待期间照常接样 | claim 内基于 `asyncio.Condition` 等待；`POST samples` 随时入队并 `notify_all` |
| 满包、到时限或送完即发；达期望量可提前发 | 封包条件：`填充=0`（满包）/ `到达 deadline` / `finished` / `真实 token ≥ min_tokens` |
| 返回补齐 token ID | `token_ids`，长度恒为 `pack_len`，补齐位取 `pad_token_id`（默认 0，可开轮配置） |
| 样本内从零编号的位置 | `position_ids`：每条样本内部 `0..len-1` 重新计数；填充位为 0（已被掩码屏蔽） |
| 只允许看同一样本当前位置及前文的因果掩码 | `causal_mask[i][j] ∈ {0,1}`，1 当且仅当 `j` 与 `i` 同一样本且 `j ≤ i`；填充行/列全 0 |
| 同一样本下一 token 标签 | `labels[i] = token_ids[i+1]`（同样本内对齐）；样本末 token 与填充位为 `-100` |
| 末 token 和填充位不计损失，填充位全屏蔽 | `loss_mask` 仅在“非末 token 的真实位置”为 1；`labels` 忽略位为 `-100`；掩码屏蔽填充 |
| 另报填充位数和等包耗时 | `padding_count`、`wait_ms`（本次凑包从领包到封包的毫秒数；重领时回传原包值） |
| 只留一个未确认包 | 每轮 `claim_lock` + `outstanding` 单槽；有未确认包时 claim 直接返回原包 |
| 重领原包 | 重复 `GET /claim` 返回同一 `package_no`/同一载荷，`replayed=true`，`reclaim_count` 递增 |
| 凭包号确认才释放名额 | `POST /rounds/{id}/packages/{package_no}/ack`；只有确认号等于当前 outstanding 包才清槽并释放该包样本配额 |
| 重复确认不推进 | 对已确认/历史包的 ack 返回 `duplicate=true, advanced=false`，幂等，不重复释放、不动当前新包、不推进包号 |
| 无样本时区分暂空和已结束 | 进行中且等满窗口无样本：`HTTP 200 {"status":"empty",...}`；finish 且队列排空、无未确认包：`HTTP 410 {"status":"ended",...}` |
| 附样例 | `examples/demo_client.py`（63 项客户端自检）、`examples/curl_walkthrough.sh` |
| Docker Compose 启动，从 /docs 操作 | `Dockerfile` + `docker-compose.yml`，启动后访问 `/docs` |
| 自测晚到和重领 | `tests/test_api.py` 中 `test_late_arrival_*`、`test_happy_path_...`、`test_concurrent_claims_...` 等 21 个用例全部通过 |

---

## 2. 目录结构

```
/workspace
├── app/
│   ├── main.py        # FastAPI 路由、异常映射、OpenAPI 元数据
│   ├── models.py      # Pydantic 请求/响应模型与字段约束
│   ├── store.py       # 轮次状态机、asyncio 编排、配额、重领/确认
│   └── packing.py     # 选样 DP、补齐、位置/因果掩码/标签构造（纯函数）
├── tests/
│   ├── test_packing.py  # 选样算法与张量约定单测（7 个）
│   └── test_api.py      # HTTP 端到端/并发/晚到/重领/配额/空结束（14 个）
├── examples/
│   ├── demo_client.py     # 零依赖端到端样例（含客户端张量复核）
│   └── curl_walkthrough.sh# curl 全流程脚本
├── scripts/
│   └── run_selftest.sh    # pytest + 起服务 + 跑样例 的一键自测
├── Dockerfile
├── docker-compose.yml
├── requirements.txt       # 运行依赖（与实测版本对齐）
├── requirements-dev.txt   # 测试依赖（pytest、httpx）
├── TEST_REPORT.md         # 本次交付的实测记录与原始证据摘要
└── README.md
```

---

## 3. 快速启动

### 方式 A：Docker Compose（题目指定方式）

```bash
# 在 /workspace 下
docker compose up --build -d      # 旧版 Docker 可用：docker-compose up --build -d
docker compose ps                  # 健康检查通过后
# 浏览器打开
open http://localhost:8000/docs   # 或直接访问 http://localhost:8000/docs
docker compose logs -f packing-api
docker compose down                # 停止
```

容器内服务监听 `0.0.0.0:8000`，Compose 已映射 `8000:8000` 并配置
`/healthz` 健康检查。状态全部在进程内存，`down` 后数据清空（符合单训练端
短期打包场景；持久化见“待补事项”）。

### 方式 B：本地虚拟环境运行

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

> 本交付的自测环境为 Python 3.11.2 + fastapi 0.115.6 + uvicorn 0.34.0 +
> pydantic 2.14.4，详见 `TEST_REPORT.md`。

### 跑样例

```bash
# 先启动服务，然后：
python3 examples/demo_client.py http://127.0.0.1:8000
# 或：
bash examples/curl_walkthrough.sh
# 一键自测（自动跑 pytest、起临时服务、跑样例）：
PYTHON=python3 bash scripts/run_selftest.sh
```

---

## 4. 从 /docs 操作的标准流程

1. 打开 `http://localhost:8000/docs`，找到 **rounds** 分组的
   `POST /rounds`，点 “Try it out”，填入开轮参数后 Execute，记下 `round_id`。
2. 在 **samples** 分组用 `POST /rounds/{round_id}/samples` 逐条提交样本
   （`sample_id` 唯一、`token_ids` 为非负整数、长度 ≤ `pack_len`）。
   生产端可并发/陆续提交；想模拟“最后报送完”，调用
   `POST /rounds/{round_id}/finish`。
3. 在 **packages** 分组调用 `GET /rounds/{round_id}/claim` 领包：
   - 返回完整包体（含 `token_ids / position_ids / causal_mask / labels /
     loss_mask / padding_count / wait_ms`）即成功；
   - 返回 `status:"empty"` 说明暂时没样本，稍后再领；
   - 返回 410 `status:"ended"` 说明本轮结束，应停止领取。
4. 训练端用完该包后，调用
   `POST /rounds/{round_id}/packages/{package_no}/ack` 凭包号确认。
   若上一包未确认就再次 claim，会拿到同一个原包（`replayed:true`），
   直接用即可，不要重复训练/重复确认。
5. 重复 ack 同一包号是安全的幂等操作（`duplicate:true`，不推进）。
6. 可用 `GET /rounds/{round_id}` 查看队列、未确认包号、未确认样本计数等状态。

---

## 5. API 参考

### 5.1 `POST /rounds` —— 开轮

请求体：

| 字段 | 类型 | 必填 | 约束 / 默认 | 说明 |
| --- | --- | --- | --- | --- |
| `pack_len` | int | 是 | `1..256` | 每包补齐后的固定长度 |
| `min_tokens` | int | 是 | `≥1` | 期望最低真实 token 数；达到即可提前封包 |
| `claim_wait_seconds` | float | 是 | `0..3600` | 凑包/领包最长等待秒数，`0` 为不等待 |
| `max_unconfirmed_samples` | int | 是 | `≥1` | 未确认样本数上限（背压配额） |
| `pad_token_id` | int | 否 | 默认 `0`，`≥0` | 补齐 token ID |
| `round_id` | string | 否 | ≤128 | 自定义轮次 ID；重复用返回 409；不传自动生成 |
| `name` | string | 否 | ≤256 | 备注 |

```bash
curl -X POST http://localhost:8000/rounds -H 'Content-Type: application/json' -d '{
  "pack_len": 64,
  "min_tokens": 32,
  "claim_wait_seconds": 3.0,
  "max_unconfirmed_samples": 16
}'
```

### 5.2 `POST /rounds/{round_id}/samples` —— 提交样本

```json
{ "sample_id": "s-0001", "token_ids": [101, 102, 103, 104, 105, 106] }
```

- `sample_id` 可传字符串或整数（服务端归一为字符串）；省略时分配 `auto-<序号>`。
- 成功 `200`：`{"status":"accepted","sample_id":...,"seq":N,"length":L,
  "queued_samples":...,"inflight_sample_count":...,"max_unconfirmed_samples":...}`。
- 错误：`404 round_not_found`、`409 duplicate_sample_id`、
  `409 round_finished`（finish 后提交）、`409 unconfirmed_quota_exceeded`、
  `422 sample_too_long`、`422`（参数/类型校验）。

### 5.3 `POST /rounds/{round_id}/finish` —— 报送完成

幂等；置 `finished=true` 并唤醒等待中的 claim。此后提交样本被拒；
若队列还有样本，下一次 claim 会“送完即发”（不再等待期望量）。

### 5.4 `GET /rounds/{round_id}/claim` —— 领包 / 重领

三种结果：

1. **`200` 包体 `PackageOut`**：正常领包或重领原包（重领时 `replayed=true`）。
2. **`200 {"status":"empty","code":"ROUND_TEMPORARILY_EMPTY",
   "waited_ms":...,"round_id":...}`**：轮次进行中，但整个等待窗口内
   队列始终为空——“暂空”，客户端应退避后重试。
3. **`410 {"status":"ended","code":"ROUND_ENDED",
   "package_count":N,"acked_count":M}`**：已 finish、队列空且无未确认包
   ——“已结束”，客户端停止。

封包时序：claim 开始即记录 deadline=`now + claim_wait_seconds`；
先做一次最优组合选择，若不满足封包条件则在 Condition 上等待新样本
（每次被唤醒都重新选组合），直到满足任一封包条件。`wait_ms` 即该窗口耗时。

### 5.5 `POST /rounds/{round_id}/packages/{package_no}/ack` —— 确认包

- 确认号 == 当前唯一未确认包号：`200 {"duplicate":false,"advanced":true,
  "released_sample_count":K,"inflight_sample_count":...,"outstanding_package_no":null}`，
  清空未确认槽、释放 K 个样本的配额。
- 包号不存在：`404 package_not_found`。
- 对已确认包（或任何历史包）重复确认：`200 {"duplicate":true,"advanced":false,
  "released_sample_count":0,...}`，**不**清除可能存在的更新的未确认包。
- 另有请求体别名 `POST /rounds/{round_id}/ack`，body 为
  `{"package_no": 1}`，行为相同。

### 5.6 查询类

- `GET /rounds`：全部轮次摘要。
- `GET /rounds/{round_id}`：单轮状态（计数、`outstanding_package_no` 等）。
- `GET /rounds/{round_id}/packages/{package_no}`：按包号查看已封包内容
  （重领的官方路径仍是 `GET /claim`）。
- `GET /healthz`：健康检查；`GET /docs`：Swagger UI；`/openapi.json`：schema。

### 5.7 统一错误体

```json
{ "error": { "code": "unconfirmed_quota_exceeded",
            "message": "……", "details": { "limit": 16, "current_inflight": 16 } } }
```

---

## 6. 打包张量约定（训练侧对接）

一个包的长度恒为 `pack_len`。以两条样本 `A=[10,11,12]`、`B=[20,21]`、
`pack_len=8`、`pad_token_id=0` 为例：

```text
token_ids    = [10,11,12, 20,21, 0,0,0]
position_ids = [ 0, 1, 2,  0, 1, 0,0,0]      # 每条样本内部从 0 重新编号
loss_mask    = [ 1, 1, 0,  1, 0, 0,0,0]      # 仅非末 token 的真实位置
labels       = [11,12,-100,21,-100,-100,-100,-100]
padding_count = 3
```

`causal_mask`（8×8，行=查询位置，列=键位置）的结构：

```text
row 0 (A pos0): 1 0 0 0 0 0 0 0
row 1 (A pos1): 1 1 0 0 0 0 0 0
row 2 (A pos2): 1 1 1 0 0 0 0 0      # A 末 token 仍可看 A 全文
row 3 (B pos0): 0 0 0 1 0 0 0 0      # 块间互不可见
row 4 (B pos1): 0 0 0 1 1 0 0 0
row 5..7 (pad): 0 0 0 0 0 0 0 0      # 填充查询行全屏蔽
```

要点：

- 掩码是**按样本分段的块内因果掩码**（block-causal），不是全局因果掩码；
  这正是“只允许看同一样本当前位置及前文”。
- 填充位在注意力中既不能作为查询（行全 0）也不能作为键（列全 0）。
- `labels[i]` 已与位置 `i` 对齐为“同一样本的下一 token”；训练时直接
  对 `loss_mask==1` 的位置算交叉熵即可（或用 `labels != -100`）。
  若你的训练框架要求内部 shift，可自行取
  `logits[:, :-1]` 对 `labels[:, 1:]` 之外的约定——本服务采用
  “label 与当前位置对齐”的直观约定，并在 `loss_mask` 中给出权威损失位。
- `causal_mask` 以稠密 0/1 JSON 数组返回；`pack_len ≤ 256` 时单包最大
  约 65536 个整数，体积可接受。需要 bool/稀疏格式可在待补事项中扩展。

### 选包算法

```
强制组合 = [队列最早样本 head]
剩余容量 C = pack_len - len(head)
对队列其余样本做 0/1 子集和 DP：dp[c] = 能否/用哪些候选精确凑出长度 c
取最大的可达 c*，对应组合即“总真实 token 最大 ⇔ 填充位最少”
最终包 = [head] + DP 选中候选（按原队列顺序拼接）
```

这是**精确**最优（在“必须含队首”的约束下），不是贪心。单测中构造了
贪心会选错的反例（`L=10`、head=2、候选 6/4/3：最优为 4+3，填充 1；
按序贪心选 6，填充 2）。

---

## 7. 并发与一致性模型

- 单 uvicorn 进程 + asyncio；每个轮次有：
  - `lock`（`asyncio.Lock`，同时作为 `Condition` 的底层锁）保护队列/包状态；
  - `claim_lock` 串行化领包编排，保证两个并发 claim 不会各封一包；
  - `Condition` 让凑包等待可被新样本/finish 唤醒。
- “未确认包”单槽 `Round.outstanding`：封包即交付并占用该槽，ack 才清空。
- 配额计数 `inflight = len(queue) + len(outstanding.samples)`，
  即“已提交但尚未被包级确认”的全部样本；ack 按包号整包释放。
- 重复 ack、错误包号、ack 旧包但已有新包等场景均有测试覆盖
  （`test_historical_duplicate_ack_must_not_clear_new_outstanding`）。
- 客户端断开会取消正在等待的 claim，不会留下半成品包；未封包的样本仍在队列。

---

## 8. 自测结果（摘要，完整见 `TEST_REPORT.md`）

- `pytest tests/ -q`：**21 passed**（算法 7 + API 14），其中明确包含：
  - 晚到样本：claim 等待 0.5s 后提交长度 24 的样本，与队首 6 长度样本
    同包封包（合计 30 达到 `min_tokens=30`，`wait_ms≈801` 的真实样例见下）；
  - 晚到且更优填充：等待中出现零填充组合立即封包；
  - 重领：并发/串行两次 claim 得到同一包号，`replayed` 一 False 一 True；
  - 重复确认幂等不推进、旧包重复 ack 不清新包；
  - 配额达限 409、ack 释放后可再提交；
  - 暂空 200 / 结束 410；finish 把低于期望量的残余队列立即封包。
- 真实 uvicorn + `examples/demo_client.py`：**63 项检查全部 ✅，退出码 0**，
  其中晚到包实测 `wait_ms=801.0`、`padding_count=0`，并打印了 24×24
  块内因果掩码可视化；该样例用**系统 Python 3.11.2（无第三方包）**同样跑通。
- `examples/curl_walkthrough.sh` 打真实服务：全流程 exit 0；
  其中“无晚到样本 + `min_tokens=20` + 等待 3s”实测到时限封包
  `wait_ms=3000.0, padding=18`；重领 `replayed=true`；空响应
  `HTTP 200 status=empty waited_ms=3000`；结束 `HTTP 410 status=ended`。
- `/docs` 返回 200（Swagger UI 标题为中文服务名），`/openapi.json`
  含全部 9 个路径、10 个 schema；`docker-compose.yml` 通过 YAML 结构校验。

复现：

```bash
# 安装测试依赖后
pip install -r requirements.txt -r requirements-dev.txt
pytest -q
# 或一键：
PYTHON=python3 bash scripts/run_selftest.sh
```

---

## 9. 待补事项 / 已知限制（交付时如实说明）

1. **Docker 镜像未在本沙箱实际构建**：本环境没有 `docker`/compose 守护进程
   （也无 root 安装），因此只做了 Compose YAML 结构校验，并以
   `Dockerfile` 中完全相同的启动命令
   `uvicorn app.main:app --host 0.0.0.0 --port 8000` 在本机实测通过。
   在装有 Docker 的机器上 `docker compose up --build` 应可直接启动；
   首次构建需访问 PyPI 与 Docker Hub 拉取 `python:3.11-slim`。
2. **纯内存存储、单进程**：轮次/包状态不持久化，容器重启或多副本会丢状态，
   也不支持多 worker 共享。题目定位是“单训练端打包 API”，单容器足够；
   若要生产高可用，需把轮次状态迁到 Redis/Postgres 并用分布式锁/队列。
3. **选包 DP 复杂度**：每次封包 O(候选数 × pack_len)，`pack_len≤256`
   且测试/样例规模下很快；若单轮积压数万样本且频繁封包，可加
   bitset 可达性 + 父指针重构、候选窗口或按长度分桶优化。
4. **`min_tokens` 未强制 ≤ `pack_len`**：允许配置成大于包长
   （此时永远无法靠“达期望量”提前封包，只能到时限/finish 封包），
   这是刻意保留的宽松行为（题目只对包长给出 ≤256 的硬约束）；
   如希望开轮即报错，可在 `RoundCreate` 加跨字段校验。
5. **运维面未加**：尚无鉴权/API Key、速率限制、Prometheus 指标、
   结构化日志与轮次 TTL 清理；长期运行的轮次字典需要回收策略。
6. **掩码格式**：当前返回稠密 0/1 二维数组；若训练端需要，可再提供
   bool 矩阵、`(row,col)` 稀疏坐标或仅返回 `samples` 分段边界由客户端构造。
7. 未提交 git commit（按约定仅在用户明确要求时提交）；全部改动在工作区，
   可随时 `git add` / `git commit`。
