# 交付自测报告（TEST_REPORT）—— 短包拆包（OOM 续领）

- 日期：2026-12-04（环境时间）
- 工作区：`/workspace`（git 仓库，分支 `main`；交付改动均在工作区，未提交 commit）
- 被测对象：FastAPI 打包 API（`app/`）新增**显存不足短包拆包**能力 + 既有打包/领确认主流程
- 上一版基线报告（21 用例 / 63 项样例检查）的环境与结论仍然成立；本报告记录本次
  新增拆包功能后的**全量复测与实测证据**。

---

## 1. 本次做成的功能（对照需求逐条）

| # | 需求（题面要点） | 实现 | 验证 |
| --- | --- | --- | --- |
| 1 | 训练端显存不足时，凭**当前未确认的普通包号**和**更小的包长**请求拆包 | 新增 `POST /rounds/{id}/packages/{no}/split`，body `{"short_pack_len": S}`（约束 1..256 且 `< 原 pack_len`）；别名路由 `POST /rounds/{id}/split`（body 带 `package_no`）；兼容 `new_pack_len/split_pack_len/short_len/target_pack_len/new_length/short_length/pack_len` 字段名与 `?short_pack_len=` 查询参数 | 测试 `test_split_accepts_length_aliases_query_and_top_level_route`；curl 走查 |
| 2 | 按原顺序把完整样本分到短包里，各包补齐到新包长 | 纯函数 `packing.partition_ordered_groups`：保序连续切分、贪心最长可行前缀（分组数最少）、样本不二次拆分；每个短包在首次领取时复用 `build_package` 补齐到 `short_pack_len` 并生成全套张量 | 4 个纯逻辑单测 + 每个短包的客户端张量复核（形状/块内因果掩码/标签） |
| 3 | 回执列出短包号及对应的样本编号 | `SplitReceiptOut`：`packages[].package_no`（全局递增新包号）、`packages[].sample_ids`/`samples`（含 start/length/end）、`split_count`、顶层 `sample_ids`（全覆盖原序）、`split_ms`、`outstanding_package_no` | `test_split_full_flow_...` 逐字段断言；实跑回执见第 3 节 |
| 4 | 单条样本超长就报出编号，原包仍可重领 | 分组前校验，超长 → `422 split_sample_too_long`，`details.sample_id`=首个超长编号、`details.offending_samples` 列全部；**先于任何状态变更**抛错；原包保持 outstanding，`GET /claim` 重领内容逐 token 一致 | 指定自测主线 B：`test_split_sample_too_long_reports_id_and_original_remains_reclaimable`；`examples/split_demo.py` 步骤 8；curl 步骤 10 |
| 5 | 原包已确认就拒绝首次拆包 | 目标包 `acked` 或不是当前 outstanding 普通包 → `409 split_rejected`（`details.package_acked`）；短包再拆 → `409 package_not_splittable`；未知轮次/包 → 404 | `test_split_rejected_after_original_acked_and_unknown_targets`、`test_split_short_package_cannot_be_split_again`；demo 步骤 9；curl 步骤 11 |
| 6 | 拆包生效后同样请求重试返回原计划 | 以 `Round.splits[原包号]` 为幂等锚点：同参重试返回同一组短包号/映射与首次 `split_ms`，`replayed=true, replay_count+1`，不新建包；不同长度 → `409 split_plan_conflict` | `test_split_full_flow_...`、`test_concurrent_split_requests_create_one_plan` |
| 7 | 再确认原包提示已被短包替换，名额不动 | ack 被替换原包 → `200`，`result="superseded"`、`advanced=false`、`superseded=true`、`replaced_by_package_nos=[...]`、`released_sample_count=0`、`inflight` 不变；整组完成后再 ack 仍是该提示 | **指定自测主线 A**：`test_split_full_flow_..._superseded_late_ack...` 与 demo 步骤 4；实测响应见第 3 节 |
| 8 | 训练端用原接口按顺序领短包，未确认时重领同一包 | 拆包后 `outstanding`=组内第 1 短包；`GET /claim` 首次领取 `replayed=false`（惰性构造张量），再领返回同一短包 `replayed=true`、`reclaim_count` 递增；ack 后下一次 claim 自动交付组内下一个 | 主流程测试循环断言 `[2,3,4]` 的首次/重领/内容一致；demo 步骤 6；curl 步骤 8 |
| 9 | 只有当前已领到的短包能首次确认并释放本包名额 | ack 仅对当前 outstanding 且 `delivered=True` 的包推进，释放**本包**样本数；未领取先 ack 首个短包 → `409 short_package_not_claimed`；提前 ack 后续短包 → `200 advanced=false` 不释放；配额计数含全部未确认短包 | `test_first_short_must_be_claimed_before_ack`、`test_ack_of_future_short_does_not_release` |
| 10 | 整组确认完才从普通队列领下一包 | claim 在普通凑包前优先 `first_pending_short()`；全部短包 ack 后才回 `round.queue` 选普通包；拆包期间新样本照常入队并受同一配额约束 | 主流程测试中拆包后提交 `new-during-split`，组完成后领到 p5=`["new-during-split"]`（`kind=normal, pack_len=20`）；demo 步骤 5/7 |
| 11 | 拆包回执和短包首次领取各报耗时，张量准备算入实际执行请求 | 回执 `split_ms`（校验/分组/分配/建计划，`perf_counter`）；短包首次 claim 的 `wait_ms` 覆盖请求内 `build_package`（用高分辨率 `perf_counter`，规避 uvloop `loop.time` 亚毫秒粒度问题），另出 `prepare_ms`；重领回传首次 `wait_ms` | 实测 `split_ms≈0.045~0.065ms`；短包 `wait_ms≈0.041~0.063ms`、`prepare_ms≈0.028~0.043ms`；客户端 wall time ≈ 0.9~2ms |
| 12 | Docker Compose 启动、/docs 演示短包续领 | `docker-compose.yml`/`Dockerfile` 未改启动方式；compose v2 `config` 校验通过；以 Dockerfile 相同 CMD 在 8000 端口实测，`/docs` 200 且含 split 分组；新增 `examples/curl_split_walkthrough.sh` 与 `examples/split_demo.py` 可对照 /docs 操作 | 第 4、5 节 |

既有能力（晚到样本并入包、DP 最小填充、重领/幂等确认、配额背压、
暂空/结束区分、块内因果掩码与标签约定）**零改动测试全部保持通过**：
`tests/test_api.py` 与 `tests/test_packing.py` 原文件未修改。

---

## 2. 测试环境

| 项 | 实际情况 |
| --- | --- |
| OS | Linux 7.0.0-44-generic（x86_64），非 root 用户 `node`（uid 1000） |
| Python | 系统 `/usr/bin/python3` = 3.11.2（无 pip/ensurepip/venv）；用 uv 0.13.12 建虚拟环境 `/tmp/packvenv`（`uv venv --python /usr/bin/python3` + `uv pip install`） |
| 依赖（实测版本，与 `requirements*.txt` 对齐） | fastapi 0.115.6、pydantic 2.14.4、uvicorn 0.34.0（含 uvloop 0.23.0）、starlette 0.41.3、pytest 8.3.4、httpx 0.28.1 |
| Docker | **本沙箱无 docker/podman 二进制、无 daemon、无 `/var/run/docker.sock`、无 sudo**；另行下载 Docker Compose v2.32.4 独立二进制到 `/tmp/tools/docker-compose` 做配置校验（见第 5 节） |
| 网络 | 可访问 PyPI / GitHub Releases（uv 安装依赖、下载 compose 二进制均成功） |

静态检查：`/tmp/packvenv/bin/python -m compileall -q app examples tests scripts` 退出码 0。

---

## 3. 自动化测试

命令：

```bash
/tmp/packvenv/bin/python -m pytest tests/ -v
```

结果：**34 passed, 1 warning in ~2.7s**（warning 仅为 Starlette TestClient 内部
anyio 别名 DeprecationWarning，与本项目代码无关）。

```
tests/test_api.py（14，基线，文件未改动）
  test_create_round_validation                                                  PASSED
  test_round_not_found                                                          PASSED
  test_happy_path_reclaim_ack_idempotent_empty_ended                            PASSED
  test_ack_unknown_package_404                                                  PASSED
  test_historical_duplicate_ack_must_not_clear_new_outstanding                   PASSED
  test_duplicate_sample_id_rejected                                             PASSED
  test_sample_longer_than_pack_rejected_but_boundary_accepted                   PASSED
  test_unconfirmed_quota_rejects_and_ack_releases                               PASSED
  test_submit_after_finish_rejected                                             PASSED
  test_finish_flushes_partial_package_below_min                                PASSED
  test_get_package_by_number                                                    PASSED
  test_concurrent_claims_return_same_package                                    PASSED
  test_late_arrival_sample_included_in_waiting_package            ← 晚到样本     PASSED
  test_late_sample_that_improves_fill_is_chosen_over_earlier_alternatives        PASSED
tests/test_packing.py（7，基线，文件未改动）
  test_select_forces_head_and_minimizes_padding                                 PASSED
  test_select_beats_greedy_first_fit                                             PASSED
  test_select_head_fills_whole_pack                                             PASSED
  test_select_preserves_queue_order                                             PASSED
  test_build_single_sample_mask_positions_labels                                PASSED
  test_build_two_samples_are_block_causal_and_independent                       PASSED
  test_mask_is_symmetric_invariant_for_demo_check                               PASSED
tests/test_split.py（13，本次新增）
  test_partition_groups_are_ordered_contiguous_and_fit                           PASSED
  test_partition_greedy_uses_minimum_groups                                     PASSED
  test_partition_exact_fit_single_group_boundary                                PASSED
  test_partition_too_long_raises_with_all_offending_ids                         PASSED
  test_split_full_flow_receipt_retry_superseded_late_ack_and_ordered_claims
        ← 拆包回执/重试/迟到原包确认/顺序短包续领/逐个释放/整组后领普通包        PASSED
  test_split_sample_too_long_reports_id_and_original_remains_reclaimable
        ← 指定自测主线：单条超长报编号 + 原包可重领                            PASSED
  test_split_rejected_after_original_acked_and_unknown_targets
        ← 原包已确认拒绝首次拆包                                               PASSED
  test_split_requires_smaller_len_and_valid_range                                PASSED
  test_split_accepts_length_aliases_query_and_top_level_route                  PASSED
  test_split_short_package_cannot_be_split_again                                PASSED
  test_ack_of_future_short_does_not_release                                     PASSED
  test_first_short_must_be_claimed_before_ack                                    PASSED
  test_concurrent_split_requests_create_one_plan                                 PASSED
======================== 34 passed, 1 warning in 2.67s ========================
```

交付前一键脚本 `PYTHON=/tmp/packvenv/bin/python PORT=8012 bash scripts/run_selftest.sh`
（已更新为 4 步：pytest → 起 uvicorn → 主样例 → 拆包样例）整脚本 **exit 0**，
其临时服务日志 `/tmp/pack-uvicorn-8012.log` 中 75 条 `200` 请求、
无任何 traceback/5xx，结束时健康关停。

---

## 4. 真实 HTTP 端到端实测

服务启动命令与 `Dockerfile` 的 `CMD` 完全一致
（`/tmp/packvenv/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 8000`，
另在 8010 端口做过同代码复测）。以下证据来自真实 HTTP（非 TestClient）。

### 4.1 拆包主流程（`examples/split_demo.py`，92 项 ✅，exit 0）

命令与日志：

```bash
/tmp/packvenv/bin/python examples/split_demo.py http://127.0.0.1:8000
# 日志 /tmp/split-demo-8000-compose-port.log：exit=0，92 个 ✅
/usr/bin/python3 examples/split_demo.py http://127.0.0.1:8010
# 日志 /tmp/split-demo-syspy.log：exit=0，92 个 ✅（系统 Python 3.11.2 无第三方包）
```

主轮次 `pack_len=24`，样本长度 6/4/5/3（合计 18，p1 填充 6），
`short_pack_len=8` 的真实回执（节选）：

```
拆包请求 HTTP 200；客户端实测 1.79 ms；回执 split_ms=0.045
拆包回执（短包号 -> 样本编号）：
  短包 p2 (组内 1/3, pack_len=8, real=6, pad=2) -> 样本 ['sp-001']
  短包 p3 (组内 2/3, pack_len=8, real=4, pad=4) -> 样本 ['sp-002']
  短包 p4 (组内 3/3, pack_len=8, real=8, pad=0) -> 样本 ['sp-003', 'sp-004']
✅ 回执短包号为全局递增的 [2,3,4]
✅ 按原顺序连续分组：[sp-001] / [sp-002] / [sp-003,sp-004]
✅ 同参数重试 replayed=true，短包号不变，split_ms 沿用首次值
✅ 不同短包长(6)重试 -> HTTP 409 split_plan_conflict
```

**迟到的原包确认（指定自测主线 A）** 真实响应：

```json
{"status":"acknowledged","round_id":"split-demo-1796345746","package_no":1,
 "duplicate":false,"advanced":false,"result":"superseded","released_sample_count":0,
 "inflight_sample_count":4,"outstanding_package_no":2,"kind":"normal",
 "superseded":true,"replaced_by_package_nos":[2,3,4],"short_pack_len":8,
 "next_short_package_no":2,"reason":"package_superseded_by_split",
 "message":"原包 1 已因显存不足被拆为 3 个短包（包号 [2, 3, 4]，新包长 8）替换；……"}
```

随后短包续领实测（含耗时与张量复核）：

```
claim -> p2 kind=short index=1 samples=['sp-001'] pack_len=8
        wait_ms=0.045 prepare_ms=0.034  （客户端 wall 0.89ms）
replay -> p2 replayed=True reclaim_count=1，token_ids/causal_mask 与首次完全一致
ack p2 -> result=advanced released=1 inflight=4 next_short=3
claim -> p3 ... wait_ms=0.041 prepare_ms=0.028；ack 后 inflight=3
claim -> p4 samples=['sp-003','sp-004'] wait_ms=0.048 prepare_ms=0.036
        8×8 掩码打印为三个块（sp-003 长度5 的 5×5 三角 + sp-004 长度3 的 3×3 三角）：
          #.......  ##......  ###.....  ####....  #####...
          .....#..  .....##.  .....###
ack p4 -> released=2 inflight=1 next_short=None
```

拆包期间提交 `sp-live`（len3）后配额计数 `5 = 4 条短包样本 + 1 队列样本`；
整组确认完：

```
GET /claim -> p5 kind=normal samples=['sp-live'] pack_len=24
ack p5 -> advanced, inflight=0
finish -> GET /claim HTTP 410 {"status":"ended","package_count":5,
                              "acked_count":4,"superseded_count":1}
```

**单条超长（指定自测主线 B）** 真实交互：

```
POST /rounds/split-toolong-.../packages/1/split {"short_pack_len":8}
-> HTTP 422
{"error":{"code":"split_sample_too_long",
 "details":{"sample_id":"too-long","sample_length":12,"short_pack_len":8,
           "offending_samples":[{"sample_id":"too-long","seq":1,"sample_length":12}]}}}
✅ 失败拆包零状态变更（split_group_count=0, package_count=1, outstanding=1）
GET /claim -> p1 replayed=True，token_ids 与拆包前完全一致
改请求 short_pack_len=12 -> HTTP 200，分组 [["too-long"],["ok-one"]]，
   超长样本独占短包且 padding_count=0
```

**原包已确认拒绝首次拆包**：

```
ack p1 -> advanced=true
POST .../packages/1/split {"short_pack_len":2}
-> HTTP 409 {"error":{"code":"split_rejected",
   "details":{"package_acked":true,"outstanding_package_no":null,"code_hint":"package_already_acked"}}}
```

### 4.2 curl 脚本（与 /docs 点击等价的请求序列）

- `BASE=http://127.0.0.1:8010 bash examples/curl_split_walkthrough.sh` → **exit 0**
  （日志 `/tmp/curl-split-8010.log`）。关键实测：
  - 拆包 `HTTP/time_total: 200 0.002384`，服务端 `split_ms=0.065`；
  - 重试 `replayed=True replay_count=1 short_nos=[2,3,4]`；
  - 迟到 ack p1 完整返回 `result=superseded` 与 `replaced_by_package_nos=[2,3,4]`；
  - 三轮 `claim/replay/ack`：`wait_ms=0.063/0.057/0.054`、
    `prepare_ms=0.043/0.038/0.037`，`released=1/1/2`，`inflight=4/3/1`；
  - 组后 `next -> p5 kind=normal samples=['sp-live'] pack_len=24`；
  - 超长 → `HTTP 422 split_sample_too_long`；原包重领 `p1 replayed=True`；
  - 已确认原包拆包 → `HTTP 409 split_rejected`。
- `bash examples/curl_walkthrough.sh http://127.0.0.1:8010`（基线主流程回归）
  → **exit 0**（日志 `/tmp/curl-main-8010.log`）：
  到时限封包 `wait_ms=3000.448 padding=18`；ack 新响应同时保留
  `duplicate/advanced` 旧字段并新增 `result="advanced"/"duplicate"`；
  重复 ack `reason="already_acked"`；空领/410 结束正常。
- 主样例 `examples/demo_client.py http://127.0.0.1:8010` → **exit 0，63 个 ✅**
  （日志 `/tmp/demo-main-8010.log`），晚到包实测 `wait_ms=800.78`、`padding_count=0`。

### 4.3 /docs 与 OpenAPI（真实服务 :8000/:8010）

```
GET /docs          -> HTTP 200，<title>Token Packing API（微调短样本打包 + 显存不足短包拆包） - Swagger UI</title>
GET /openapi.json -> HTTP 200，26776 bytes，info.version=1.1.0
  路径 11 个（新增）：
    POST /rounds/{round_id}/packages/{package_no}/split   （tag: split）
    POST /rounds/{round_id}/split                         （tag: split，别名路由）
  tags: meta / rounds / samples / packages / split
  schemas: 14（含 SplitRequest、SplitByPackageIn、SplitReceiptOut、SplitPackageItemOut）
```

在 `/docs` 的 **split** 分组可直接 Try it out 完成第 4.1 节全流程；
`examples/curl_split_walkthrough.sh` 就是同一组请求的可复制脚本。

---

## 5. Docker Compose 核对（如实记录边界）

- `docker-compose.yml` / `Dockerfile` 内容未改动：compose 定义 `packing-api`
  服务，`build: .`、镜像 `token-packing-api:1.0.0`、端口 `8000:8000`、
  `/healthz` healthcheck；Dockerfile 基于 `python:3.11-slim`，安装
  `requirements.txt`（fastapi/uvicorn/pydantic 锁定版本），非 root 运行，
  `CMD ["uvicorn","app.main:app","--host","0.0.0.0","--port","8000"]`。
- 本沙箱**没有 Docker daemon/socket 且无 root**，`docker compose up --build`
  无法执行（`up --dry-run` 实测报
  `unable to get image ... Cannot connect to the Docker daemon at
  unix:///var/run/docker.sock`）。
- 已用下载的 Docker Compose v2.32.4 独立二进制做配置校验：

```bash
/tmp/tools/docker-compose -f /workspace/docker-compose.yml config
# exit=0，正确渲染：name=workspace；build.context=/workspace；
# ports published "8000" target 8000；healthcheck test CMD python -c urllib ...；
# restart=unless-stopped
```

- 容器内启动命令已在本机用同一 Python 小版本（3.11.2）+ 同一锁定依赖实测：
  在 `0.0.0.0:8000` 起服务后 `/healthz=200`、`/docs=200`，并跑完
  `split_demo.py`（92 项 ✅，日志 `/tmp/split-demo-8000-compose-port.log`）。
  因此在有 Docker 的环境执行 `docker compose up --build -d` 预期可直接可用；
  首次构建需访问 PyPI 与 Docker Hub。

---

## 6. 交付前改动核对（diff 基线快照）

交付前将开工前的基线源码快照到 `/tmp/baseline-src/`，逐一比对：

| 文件 | 状态 | 说明 |
| --- | --- | --- |
| `app/packing.py` | 修改（+约 52 行差异） | 新增 `SampleExceedsShortLen` 与 `partition_ordered_groups` 纯函数；既有选样/张量构造未改 |
| `app/models.py` | 修改（约 115 行差异） | 新增 `SplitRequest/SplitByPackageIn/SplitPackageItemOut/SplitReceiptOut`；`PackageOut/AckOut/RoundInfoOut` 增量可选字段（均有默认值，向后兼容） |
| `app/store.py` | 修改（约 577 行差异） | 新增拆包异常族、`SplitPlan`、`Round.splits` 与配额/游标逻辑；重构 claim 为“outstanding 交付 / 下一个短包 / 普通凑包”三段；扩展 ack（superseded/顺序保护/富响应）；新增 `split_package` 与回执构造；短包张量惰性到首次领取并计时 |
| `app/main.py` | 修改（约 115 行差异） | 新增两个 split 路由与 `resolve_short_pack_len` 宽容字段解析；更新 OpenAPI 标题/描述/标签/版本 1.1.0；410 响应带 `superseded_count` |
| `scripts/run_selftest.sh` | 修改（13 行差异） | 自测从 3 步扩为 4 步，追加 `examples/split_demo.py` |
| `tests/test_split.py` | **新增**（13 用例） | 拆包纯逻辑 + HTTP 全链路/错误/并发 |
| `examples/split_demo.py` | **新增**（92 项检查，仅标准库） | 真实 HTTP 拆包续领演示，含两条指定自测主线 |
| `examples/curl_split_walkthrough.sh` | **新增**（可执行） | curl 全流程脚本 |
| `tests/test_api.py`、`tests/test_packing.py`、`examples/demo_client.py`、`examples/curl_walkthrough.sh`、`docker-compose.yml`、`Dockerfile`、`requirements*.txt`、`pytest.ini` | **未改动** | 既有 21 测试与 63 项样例检查全部原样通过 |
| `README.md`、`TEST_REPORT.md` | 更新 | 功能对照、API 参考、/docs 演示步骤、实测结果与待补事项 |

自检命令均已实际执行：`compileall` OK；`pytest tests/ -q` → **34 passed**；
`scripts/run_selftest.sh` → exit 0；两个 demo 与两个 curl 脚本真实 HTTP 均 exit 0。

---

## 7. 待补事项 / 未覆盖项（如实说明）

1. **未在本沙箱真正 `docker compose up --build`**：无 Docker daemon/root；
   仅完成 compose `config` 校验与“同 CMD + 同依赖版本”的本机实测。
   容器镜像内构建（拉 `python:3.11-slim`、pip 安装）未执行，留待有 Docker 的环境复验。
2. **纯内存、单进程**：拆包计划与短包游标不持久化，重启/多副本/多 worker 不共享；
   生产化需迁 Redis/Postgres + 分布式锁。
3. **拆包分组策略固定为保序连续贪心**（最少分组数）；未做跨样本重排的更优装箱，
   也未提供“尽量少短包之外再优化各包填充”的可选策略；如需要可加 DP 分区/配置项。
4. **性能规模**：短包数理论上最多等于原包样本数（每样本独占一包，
   `short_pack_len=1` 且样本均长 1 时，原包 ≤256 token ⇒ ≤256 个短包）；
   本次未做超大轮次/高并发压测；拆包本身 O(样本数)，张量构造总量与原包同量级。
5. **安全/运维**：仍无鉴权、限流、指标、结构化日志、轮次 TTL；
   拆包端点与既有端点一样面向可信单训练端。
6. **宽容字段别名**：为兼容潜在调用方接受了多个包长字段名/别名路由；
   契约稳定后建议收敛为 `short_pack_len` + 单一主路由。
7. **未提交 git commit**：按约定仅在用户明确要求时提交；当前所有交付物在工作区
   （归档解压导致 git 索引为空，`git status` 显示的删除/未跟踪是该状态的表现，
   工作区文件完整且与 HEAD 基线内容一致后再叠加本次修改）。
8. 计时字段在亚毫秒级受时钟与调度影响，`wait_ms/prepare_ms/split_ms` 主要用于
   观测与回归对比；客户端 wall-time（日志中 ~1–2ms）包含 HTTP/JSON 开销，
   比服务端字段略大，属正常。
