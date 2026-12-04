# Token Packing API —— 微调语言模型的单训练端打包 API（含显存不足短包拆包）

微调时短样本右侧补齐会浪费算力。本服务用 FastAPI 实现一个**单训练端打包接口**：
生产端陆续提交编号唯一的 token ID 序列，服务端按轮次配置把样本整条打包、
用“填充位最少”的组合算法凑包，返回补齐后的训练张量（token、样本内位置、
块内因果掩码、下一 token 标签、损失掩码），训练端凭包号领取与确认。

当训练端**显存不足（OOM）**时，可凭当前**未确认的普通包号**和一个**更小的包长**
请求**拆包**：服务端按原顺序把完整样本分到若干短包里、各包补齐到新包长，
回执列出短包号及对应样本编号与耗时；训练端随后仍用原 `GET /claim` 接口
按顺序续领短包、未确认重领同一包、逐包确认释放名额。

- 技术栈：FastAPI + Pydantic v2 + asyncio（进程内状态，单容器/单进程即可）
- 交互文档：启动后打开 <http://localhost:8000/docs>（根路径 `/` 会自动跳转 `/docs`），
  拆包接口在 **split** 分组（`POST /rounds/{id}/packages/{no}/split`）
- 附端到端样例：`examples/demo_client.py`（主流程 63 项检查）、
  `examples/split_demo.py`（拆包续领 92 项检查，均仅用标准库）、
  `examples/curl_walkthrough.sh`、`examples/curl_split_walkthrough.sh`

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
| **OOM 凭未确认普通包号 + 更小包长请求拆包** | `POST /rounds/{id}/packages/{no}/split`，body `{"short_pack_len": S}`（`S < 原 pack_len`，1..256）；另有别名 `POST /rounds/{id}/split`（body 带 `package_no`），并兼容 `new_pack_len/split_pack_len/short_len/pack_len` 等字段名与 `?short_pack_len=` 查询参数 |
| **按原顺序把完整样本分到短包，各包补齐到新包长** | `packing.partition_ordered_groups` 把原包样本切成连续分组（贪心最长可行前缀，分组数最少）；每个短包用同一 `build_package` 补齐到 `short_pack_len` 并生成全套张量；样本绝不二次拆分 |
| **拆包回执列出短包号及对应样本编号** | 回执 `SplitReceiptOut`：`packages[].package_no`（全局递增新包号）、`packages[].sample_ids` 与 `samples` 分段、`split_count`、`sample_ids`（全覆盖原序）、`split_ms`（拆包执行耗时）、`outstanding_package_no` |
| **单条样本超长就报出编号，原包仍可重领** | 分组前校验，任一 `样本长度 > short_pack_len` → `422 split_sample_too_long`，`details.sample_id` 为首个超长编号、`details.offending_samples` 列出全部；**零状态变更**，原包仍是 outstanding，`GET /claim` 重领原包内容不变 |
| **原包已确认就拒绝首次拆包** | 目标包已 ack 或不是当前 outstanding 普通包 → `409 split_rejected`（`details.package_acked`）；短包再拆 → `409 package_not_splittable`；包/轮次不存在 → 404 |
| **拆包生效后同请求重试返回原计划** | 同一原包 + 同一短包长的重试返回同一组短包号/映射与首次 `split_ms`，`replayed=true, replay_count+1`，不新建包；不同短包长 → `409 split_plan_conflict` |
| **再确认原包提示已被短包替换，名额不动** | ack 被替换的原包返回 `200` 且 `result="superseded", advanced=false, superseded=true, replaced_by_package_nos=[...]`、`released_sample_count=0`、`inflight` 不变；重复 ack 原包仍是该提示 |
| **训练端用原接口按顺序领短包，未确认重领同一包** | 拆包后 `outstanding` 切换为组内第 1 个短包；`GET /claim` 首次领取返回 `replayed=false`（此刻才构造该短包张量，`wait_ms/prepare_ms` 报耗时），再次 claim 返回同一短包 `replayed=true`；ack 后下一次 claim 自动交付组内下一个短包 |
| **只有当前已领到的短包能首次确认并释放本包名额** | ack 仅对 `outstanding` 且已首次领取（`delivered`）的包推进；未领取就 ack 首个短包 → `409 short_package_not_claimed`；提前 ack 组内后续短包 → `200 advanced=false/duplicate=true` 不释放；短包 ack 释放**本包**样本数，配额计数包含全部未确认短包 |
| **整组确认完才从普通队列领下一包** | claim 在普通凑包循环前优先交付拆包组内未确认短包；全部短包 ack 后才回到 `round.queue` 按原选包逻辑封普通包；拆包期间生产端提交的新样本照常入普通队列并受同一 `max_unconfirmed_samples` 配额约束 |
| **拆包回执与短包首次领取各报耗时，张量准备计入实际请求** | 回执 `split_ms`（校验+分组+分配短包号+建计划）；短包首次 claim 的 `wait_ms` 覆盖该请求内 `build_package` 张量准备，`prepare_ms` 单独给出张量构造毫秒数；重领回传首次 `wait_ms` |
| 附样例 | `examples/demo_client.py`（63 项客户端自检）、`examples/split_demo.py`（拆包续领 92 项自检）、`examples/curl_walkthrough.sh`、`examples/curl_split_walkthrough.sh` |
| Docker Compose 启动，从 /docs 操作 | `Dockerfile` + `docker-compose.yml`（compose v2 `config` 校验通过），启动后访问 `/docs`；拆包接口在 **split** 分组，附 `examples/curl_split_walkthrough.sh` 逐步脚本 |
| 自测晚到/重领/拆包两条主线 | `tests/test_api.py` 14 个（含 `test_late_arrival_*`）、`tests/test_split.py` 13 个（含 `test_split_sample_too_long_...` 单条超长、`test_split_full_flow_..._late_ack...` 迟到原包确认）、`tests/test_packing.py` 7 个，**合计 34 个用例全部通过** |

---

## 2. 目录结构

```
/workspace
├── app/
│   ├── main.py        # FastAPI 路由、异常映射、OpenAPI 元数据（含 /split 路由）
│   ├── models.py      # Pydantic 请求/响应模型与字段约束（含 SplitReceiptOut 等）
│   ├── store.py       # 轮次状态机、asyncio 编排、配额、重领/确认、拆包计划与短包续领
│   └── packing.py     # 选样 DP、有序拆包分组、补齐、位置/因果掩码/标签构造（纯函数）
├── tests/
│   ├── test_packing.py  # 选样算法与张量约定单测（7 个）
│   ├── test_api.py      # HTTP 端到端/并发/晚到/重领/配额/空结束（14 个）
│   └── test_split.py   # 拆包分组纯逻辑 + 拆包/重试/替换 ack/短包续领/超长/并发（13 个）
├── examples/
│   ├── demo_client.py          # 零依赖主流程端到端样例（含客户端张量复核，63 项检查）
│   ├── split_demo.py          # 零依赖拆包 OOM 续领样例（92 项检查，含两条指定自测主线）
│   ├── curl_walkthrough.sh    # curl 主流程脚本
│   └── curl_split_walkthrough.sh # curl 拆包全流程脚本（可对照 /docs 点击）
├── scripts/
│   └── run_selftest.sh    # pytest + 起服务 + 跑两个样例 的一键自测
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
python3 examples/demo_client.py http://127.0.0.1:8000        # 主流程（63 项检查）
python3 examples/split_demo.py http://127.0.0.1:8000         # 拆包短包续领（92 项检查）
# 或：
bash examples/curl_walkthrough.sh
bash examples/curl_split_walkthrough.sh http://127.0.0.1:8000
# 一键自测（自动跑 pytest、起临时服务、跑两个样例）：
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

### 4.1 显存不足时在 /docs 演示短包续领（split 分组）

1. 先用常规流程开轮、交样、`GET /claim` 领到一个**未确认的普通包**（记下 `package_no`，
   例如 `1`，以及开轮 `pack_len`，例如 24）。
2. 打开 **split** 分组的
   `POST /rounds/{round_id}/packages/{package_no}/split`，Try it out，
    body 填 `{"short_pack_len": 8}`（必须 **小于原包长**；也可改用
   `POST /rounds/{round_id}/split` 并在 body 里带 `"package_no": 1`）。
3. 查看回执 `SplitReceiptOut`：`packages` 按领取顺序列出每个**短包号**
   （全局递增，如 `[2,3,4]`）及其 `sample_ids`（如 `["sp-001"]`、
   `["sp-002"]`、`["sp-003","sp-004"]`）、补齐数与 `split_ms`。
   - 若返回 `422 split_sample_too_long`：看 `error.details.sample_id`
     与 `offending_samples`，就是超长单条样本编号；原包仍可 `GET /claim` 重领。
   - 若返回 `409 split_rejected`：原包已确认，不能首次拆包。
4. 用**同一个 split 请求再 Execute 一次**：得到 `replayed:true` 的同一原计划。
5. （可选）对原包号发 `POST .../packages/1/ack`：返回
   `result:"superseded"`、`replaced_by_package_nos:[2,3,4]`、
   `advanced:false`、`released_sample_count:0`——提示已被短包替换，名额不动。
6. 回到 **packages** 分组，反复调用 `GET /rounds/{round_id}/claim`：
   - 第 1 次返回短包 `p2`（`kind:"short"`、`split_index:1`、`replayed:false`，
     含补齐到 8 的全套张量与 `wait_ms/prepare_ms`）；
   - 不确认再调一次，返回同一 `p2`（`replayed:true`、`reclaim_count` 递增）；
   - 调 `POST .../packages/2/ack` 首次确认，只释放 p2 内样本名额；
   - 继续 `GET /claim` 领 `p3`、`p4`，逐包重领/确认，直到整组完成。
7. 整组确认完后再 `GET /claim`，才会从普通队列封下一个普通包
   （拆包期间生产端新提交的样本就在队列里等着）。

脚本化复现：`bash examples/curl_split_walkthrough.sh http://localhost:8000`
（与 /docs 点击发出的请求完全一致）；零依赖自动化演示：
`python3 examples/split_demo.py http://localhost:8000`。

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

> 拆包生效后，`GET /claim` 的语义不变但交付对象变为拆包组内的短包：
> 严格按回执短包号顺序，每个短包**首次领取**时构造张量并返回
> `replayed:false`（`wait_ms` 含张量准备、`kind:"short"`），
> 未确认再次领取返回同一短包 `replayed:true`；整组短包确认完后才恢复普通队列封包。
> 详见下文 **5.6 节《`POST .../packages/{package_no}/split` —— 显存不足拆短包》**。

### 5.5 `POST /rounds/{round_id}/packages/{package_no}/ack` —— 确认包

- 确认号 == 当前唯一未确认包号：`200 {"duplicate":false,"advanced":true,
  "released_sample_count":K,"inflight_sample_count":...,"outstanding_package_no":null}`，
  清空未确认槽、释放 K 个样本的配额。
- 包号不存在：`404 package_not_found`。
- 对已确认包（或任何历史包）重复确认：`200 {"duplicate":true,"advanced":false,
  "released_sample_count":0,...}`，**不**清除可能存在的更新的未确认包。
- 另有请求体别名 `POST /rounds/{round_id}/ack`，body 为
  `{"package_no": 1}`，行为相同。

### 5.6 `POST /rounds/{round_id}/packages/{package_no}/split` —— 显存不足拆短包

请求体：

| 字段 | 类型 | 必填 | 约束 / 默认 | 说明 |
| --- | --- | --- | --- | --- |
| `short_pack_len` | int | 是* | `1..256` 且 **< 原包 `pack_len`** | 短包补齐后的固定新包长 |

\* 也接受别名 `new_pack_len / split_pack_len / short_len / target_pack_len /
new_length / short_length / pack_len`，或查询参数 `?short_pack_len=`；
全部缺失返回 `422 missing_short_pack_len`。另有别名路由
`POST /rounds/{round_id}/split`，请求体改为 `{"package_no": N,
"short_pack_len": S}`（`package_no` 必填）。

```bash
curl -X POST http://localhost:8000/rounds/r1/packages/1/split \
  -H 'Content-Type: application/json' -d '{"short_pack_len": 8}'
```

成功 `200`（首次 `replayed:false`；同参重试 `replayed:true` 且返回同一计划）：

```json
{
  "status": "split",
  "round_id": "r1",
  "original_package_no": 1,
  "original_package_id": "r1-p0001",
  "original_pack_len": 24,
  "short_pack_len": 8,
  "split_count": 3,
  "replayed": false,
  "replay_count": 0,
  "split_ms": 0.046,
  "created_at": "2026-12-04T01:10:00+00:00",
  "packages": [
    {"package_no": 2, "package_id": "r1-p0002", "split_index": 1,
     "split_group_size": 3, "pack_len": 8, "pad_token_id": 0,
     "sample_count": 1, "real_token_count": 6, "padding_count": 2,
     "sample_ids": ["sp-001"],
     "samples": [{"sample_id": "sp-001", "seq": 1, "start": 0, "length": 6, "end": 6}]},
    {"package_no": 3, "..." : "..."},
    {"package_no": 4, "sample_ids": ["sp-003", "sp-004"], "padding_count": 0}
  ],
  "sample_ids": ["sp-001", "sp-002", "sp-003", "sp-004"],
  "inflight_sample_count": 5,
  "outstanding_package_no": 2,
  "message": "已按原顺序……"
}
```

分组规则：原包 `samples` 本就按队列原序；拆包再按该顺序做**连续切分**
（贪心“当前组放得下就继续，放不下就封组”，等价于最长可行前缀、分组数最少），
每条样本完整入一个短包，短包之间不重不漏；每个短包随后在首次
`GET /claim` 时由与普通包相同的 `build_package` 补齐到 `short_pack_len`
并构造 `token_ids/position_ids/causal_mask/labels/loss_mask`。

错误码（统一错误体）：

| HTTP | `error.code` | 触发条件 | 状态影响 |
| --- | --- | --- | --- |
| 404 | `round_not_found` / `package_not_found` | 轮次或原包号不存在 | 无 |
| 409 | `split_rejected` | 原包已 ack，或不是当前 outstanding 普通包（首次拆包被拒） | 无 |
| 409 | `package_not_splittable` | 对 `kind:"short"` 的短包再次拆包 | 无 |
| 409 | `split_plan_conflict` | 同一原包已按另一 `short_pack_len` 拆过 | 无（原计划保留） |
| 422 | `split_len_not_smaller` | `short_pack_len >= 原 pack_len` | 无 |
| 422 | `missing_short_pack_len` | body/查询均未给包长 | 无 |
| 422 | `split_sample_too_long` | 存在样本长度 > 新包长；`details.sample_id` 报首个编号、`details.offending_samples` 列全部 | **无任何变更**，原包仍 outstanding 可重领 |

拆包后的领取/确认完全复用原接口，响应在 `PackageOut`/`AckOut` 上增量字段：

- `PackageOut` 新增 `kind`（`normal`/`short`）、`split_of_package_no`、
  `split_index`、`split_group_size`、`prepare_ms`（张量准备毫秒）；
  短包首次 claim 的 `wait_ms` 从请求进入计到张量准备完成（含 `build_package`），
  重领回传首次值。
- `AckOut` 新增 `result`（`advanced`/`duplicate`/`superseded`）、
  `superseded`、`replaced_by_package_nos`、`short_pack_len`、
  `next_short_package_no`、`reason`、`message`；旧字段 `duplicate/advanced/...`
  语义不变，老客户端无需改动。
- 额外的顺序保护：短包尚未经 `GET /claim` 首次领取就直接 ack 其包号 →
  `409 short_package_not_claimed`；提前 ack 组内后续短包 →
  `200 {advanced:false, duplicate:true, reason:"not_current_outstanding"}`。
- `GET /rounds/{id}` 新增 `split_group_count`、`active_split_group_count`、
  `superseded_package_count`、`outstanding_kind`、`outstanding_split_of`；
  410 `ended` 响应新增 `superseded_count`（被替换而从未 ack 的原包数）。

### 5.7 查询类

- `GET /rounds`：全部轮次摘要。
- `GET /rounds/{round_id}`：单轮状态（计数、`outstanding_package_no`、拆包组计数等）。
- `GET /rounds/{round_id}/packages/{package_no}`：按包号查看已封包内容
  （对未首次领取的短包会即时构造张量；重领的官方路径仍是 `GET /claim`）。
- `GET /healthz`：健康检查；`GET /docs`：Swagger UI；`/openapi.json`：schema。

### 5.8 统一错误体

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
  - `claim_lock` 串行化领包/拆包编排（split 与 claim 取同一把锁），
    保证两个并发 claim 不会各封一包、两个并发 split 只建一个计划；
  - `Condition` 让凑包等待可被新样本/finish 唤醒。
- “未确认包”单槽 `Round.outstanding`：封包/拆包即交付并占用该槽，ack 才清空。
  拆包时该槽从原普通包切换为组内第 1 个短包；原包置 `superseded` 但保留在
  `packages` 中（其 ack 永远走 `result=superseded` 提示分支）。
- 配额计数 `inflight = len(queue) +（普通 outstanding 包样本数）
  + Σ 所有未确认拆包短包样本数`，即“已提交但尚未被包级确认”的全部样本；
  普通包 ack 整包释放；短包 ack 只释放本短包样本；被替换原包的 ack 不释放。
- 拆包计划 `Round.splits[原包号] = SplitPlan(有序短包列表)` 是幂等锚点：
  同参重试返回原计划，异参冲突；`first_pending_short()` 保证短包严格按组内顺序交付。
- 重复 ack、错误包号、ack 旧包但已有新包、迟到 ack 被替换原包、未领取先 ack 短包等
  场景均有测试覆盖（`tests/test_api.py`、`tests/test_split.py`）。
- 客户端断开会取消正在等待的 claim，不会留下半成品包；未封包的样本仍在队列。
  拆包请求本身只做纯规划与建计划（无长等待），失败（含单条超长）不产生任何状态变更。

---

## 8. 自测结果（摘要，完整见 `TEST_REPORT.md`）

- `pytest tests/ -q`：**34 passed**（算法 7 + API 14 + 拆包 13），其中明确包含：
  - 晚到样本：claim 等待 0.5s 后提交长度 24 的样本，与队首 6 长度样本
    同包封包（合计 30 达到 `min_tokens=30`）；真实服务实测 `wait_ms=800.78`；
  - 晚到且更优填充：等待中出现零填充组合立即封包；
  - 重领：并发/串行两次 claim 得到同一包号，`replayed` 一 False 一 True；
  - 重复确认幂等不推进、旧包重复 ack 不清新包；
  - 配额达限 409、ack 释放后可再提交；暂空 200 / 结束 410；
  - **拆包主流程**：24 长原包（样本 6/4/5/3）按 8 拆为 `[sp-001]→p2`、
    `[sp-002]→p3`、`[sp-003,sp-004]→p4`；回执 `split_ms≈0.045`；
    同参重试 `replayed=true` 且短包号不变；异长度 409；
  - **迟到的原包确认**：拆包后 ack p1 返回 `result=superseded`、
    `replaced_by_package_nos=[2,3,4]`、`advanced=false`、名额始终为 4+1；
    整组确认后再 ack 原包仍是替换提示且不会重复释放；
  - **单条超长**：len12 样本请求短包长 8 → `422 split_sample_too_long`
    且 `details.sample_id="too-long"`；失败后 `split_group_count=0`、
    原包 claim 重领内容逐 token 一致；改用 12 拆包成功；
  - 短包首次领取 `wait_ms≈0.04~0.06ms`（含 `prepare_ms≈0.03~0.04ms`
    张量准备），重领回传首次值；未领取先 ack 首个短包 409；
    提前 ack 后续短包不释放；并发两个 split 只建一个计划；
  - 整组确认完才领到拆包期间提交的普通队列新样本（p5，`kind=normal`）。
- 真实 uvicorn（与 Dockerfile CMD 相同的
  `uvicorn app.main:app --host 0.0.0.0 --port 8000`）+ 样例客户端：
  - `examples/demo_client.py`：**63 项检查全部 ✅，退出码 0**；
  - `examples/split_demo.py`：**92 项检查全部 ✅，退出码 0**
    （venv Python 3.11 与**系统 `/usr/bin/python3` 3.11.2 无第三方包**各跑一遍）；
  - `examples/curl_split_walkthrough.sh` 与 `examples/curl_walkthrough.sh`
    打真实服务均 `exit 0`，关键响应已留存日志；
  - 一键 `PYTHON=/tmp/packvenv/bin/python PORT=8012 bash scripts/run_selftest.sh`
    退出码 0：34 passed + 两个样例全过。
- `/docs` 返回 200（标题已含“显存不足短包拆包”），`/openapi.json`
  版本 `1.1.0`、**11 个路径**（含两个 split 路由）、14 个 schema、
  标签含独立的 `split` 分组。
- `docker-compose.yml` 经 Docker Compose v2.32.4 独立二进制
  `docker compose config` 校验渲染通过（exit 0）；本沙箱无 Docker daemon/
  socket/root，无法实际 `up --build`（详见 `TEST_REPORT.md` 第 4 节与第 9 节）。

复现：

```bash
# 安装测试依赖后
pip install -r requirements.txt -r requirements-dev.txt
pytest -q
# 或一键：
PYTHON=python3 bash scripts/run_selftest.sh
# Docker（在有 Docker 的机器上）：
docker compose up --build -d && open http://localhost:8000/docs
```

---

## 9. 待补事项 / 已知限制（交付时如实说明）

1. **Docker 镜像未在本沙箱实际构建/启动**：本环境没有 `docker`/compose 守护进程、
   没有 `/var/run/docker.sock`、无 root/sudo（与基线交付时相同）。已用 Docker Compose
   v2.32.4 独立二进制执行 `docker compose config` 对 `docker-compose.yml` 做完整 schema
   渲染校验（exit 0，服务/端口/健康检查均正确；`up --dry-run` 因无 daemon 报
   `Cannot connect to the Docker daemon`，与预期一致），并用 **Dockerfile 中完全相同的
   启动命令** `uvicorn app.main:app --host 0.0.0.0 --port 8000` 在本机
   Python 3.11.2 + 锁定依赖上实测全部流程（含 `/docs` 200、拆包样例 92 项）。
   在装有 Docker 的机器上 `docker compose up --build -d` 应可直接启动；
   首次构建需访问 PyPI 与 Docker Hub 拉取 `python:3.11-slim`。
2. **纯内存存储、单进程**：轮次/包/拆包计划状态不持久化，容器重启或多副本会丢状态，
   也不支持多 worker 共享。题目定位是“单训练端打包 API”，单容器足够；
   若要生产高可用，需把轮次状态（含 `splits` 计划与短包游标）迁到 Redis/Postgres
   并用分布式锁/队列。
3. **拆包分组是“保序连续切分 + 最长可行前缀”**：保证样本原顺序与最少分组数，
   但不做跨组重排/子集优化（拆包语义要求按原顺序分发完整样本）。若未来允许在短包间
   重新组合样本以进一步减少短包数/填充，需要另定义顺序约束并改用 DP 分区。
   拆包只接受**小于原包长**的新包长，且 `short_pack_len` 同样受 1..256 约束。
4. **选包 DP 复杂度**：普通封包每次 O(候选数 × pack_len)，`pack_len≤256`
   且测试/样例规模下很快；若单轮积压数万样本且频繁封包，可加
   bitset 可达性 + 父指针重构、候选窗口或按长度分桶优化。拆包分组为 O(样本数)。
5. **`min_tokens` 未强制 ≤ `pack_len`**：允许配置成大于包长
   （此时永远无法靠“达期望量”提前封包，只能到时限/finish 封包），
   这是刻意保留的宽松行为（题目只对包长给出 ≤256 的硬约束）；
   如希望开轮即报错，可在 `RoundCreate` 加跨字段校验。
6. **运维面未加**：尚无鉴权/API Key、速率限制、Prometheus 指标、
   结构化日志与轮次 TTL 清理；长期运行的轮次字典需要回收策略。
7. **掩码格式**：当前返回稠密 0/1 二维数组；若训练端需要，可再提供
   bool 矩阵、`(row,col)` 稀疏坐标或仅返回 `samples` 分段边界由客户端构造。
8. **拆包字段的宽容兼容**：`short_pack_len` 是主规范字段，同时接受若干别名
   （`new_pack_len` 等）与顶层别名路由、查询参数，便于不同调用方接入；
   若后续确定唯一契约，可收敛别名并在 OpenAPI 中隐藏。
9. 未提交 git commit（按约定仅在用户明确要求时提交）；全部改动在工作区，
   可随时 `git add` / `git commit`（当前 git 索引为空是归档解压时的状态，
   不影响工作区文件与测试）。
