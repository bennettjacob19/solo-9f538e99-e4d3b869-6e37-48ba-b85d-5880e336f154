# 交付自测报告（TEST_REPORT）

- 日期：2026-12-03（环境时间）
- 工作区：`/workspace`（git 仓库，分支 `main`，交付时工作区为新增文件，未提交 commit）
- 被测对象：FastAPI 打包 API（`app/`）+ 样例（`examples/`）+ 测试（`tests/`）

## 1. 测试环境

| 项 | 实际情况 |
| --- | --- |
| OS | Linux 7.0.0-31-generic（x86_64），非 root 用户 `node` |
| Python | 系统 `/usr/bin/python3` = 3.11.2（无 pip/ensurepip）；另用 uv 0.13.12 建虚拟环境 `/tmp/packvenv` |
| 关键依赖（实测安装并测试通过） | fastapi 0.115.6、uvicorn 0.34.0（standard extras）、pydantic 2.14.4、starlette 0.41.3、pytest 8.3.4、httpx 0.28.1 |
| Docker | 本沙箱**无 docker/podman 二进制、无 daemon、无 sudo**，因此未实际 `docker compose build/up`；`docker-compose.yml` 已用 PyYAML 做结构校验，启动命令与 Dockerfile CMD 一致并已用 uvicorn 实测 |
| 网络 | 可访问 PyPI（curl HEAD https://pypi.org/simple/ → HTTP/2 200） |

依赖版本已对齐写入 `requirements.txt`（fastapi==0.115.6 / uvicorn[standard]==0.34.0 / pydantic==2.14.4）。

## 2. 自动化测试

命令：

```bash
/tmp/packvenv/bin/python -m pytest tests/ -v
```

结果：**21 passed, 1 warning in ~2.5s**（warning 仅为 Starlette TestClient 内部
anyio 别名的 DeprecationWarning，与本项目代码无关）。

用例清单（全部 PASSED）：

```
tests/test_api.py::test_create_round_validation                                    PASSED
tests/test_api.py::test_round_not_found                                             PASSED
tests/test_api.py::test_happy_path_reclaim_ack_idempotent_empty_ended              PASSED
tests/test_api.py::test_ack_unknown_package_404                                     PASSED
tests/test_api.py::test_historical_duplicate_ack_must_not_clear_new_outstanding     PASSED
tests/test_api.py::test_duplicate_sample_id_rejected                                PASSED
tests/test_api.py::test_sample_longer_than_pack_rejected_but_boundary_accepted      PASSED
tests/test_api.py::test_unconfirmed_quota_rejects_and_ack_releases                  PASSED
tests/test_api.py::test_submit_after_finish_rejected                               PASSED
tests/test_api.py::test_finish_flushes_partial_package_below_min                    PASSED
tests/test_api.py::test_get_package_by_number                                      PASSED
tests/test_api.py::test_concurrent_claims_return_same_package                      PASSED
tests/test_api.py::test_late_arrival_sample_included_in_waiting_package            PASSED   ← 晚到
tests/test_api.py::test_late_sample_that_improves_fill_is_chosen_over_earlier_alternatives PASSED
tests/test_packing.py::test_select_forces_head_and_minimizes_padding               PASSED
tests/test_packing.py::test_select_beats_greedy_first_fit                          PASSED
tests/test_packing.py::test_select_head_fills_whole_pack                           PASSED
tests/test_packing.py::test_select_preserves_queue_order                           PASSED
tests/test_packing.py::test_build_single_sample_mask_positions_labels              PASSED
tests/test_packing.py::test_build_two_samples_are_block_causal_and_independent      PASSED
tests/test_packing.py::test_mask_is_symmetric_invariant_for_demo_check              PASSED
======================== 21 passed, 1 warning in 2.54s =========================
```

自测过程中发现并修复的真实缺陷：

1. 初版在 `asyncio.Condition.wait(timeout=...)` 上传了 `timeout` 关键字——
   asyncio 版 `Condition.wait()` 不支持超时参数（与 threading 版不同），
   导致所有需要等待的 claim 抛 `TypeError`（首轮 5 failed / 16 passed）。
   修复为 `await asyncio.wait_for(cond.wait(), timeout=remaining)` 并捕获
   `asyncio.TimeoutError` 回到主循环重选/判定 deadline；修复后 21/21 通过。
2. 重构 `Package` 响应字段时曾引用不存在的 `self._pack_len`（且
   `dict.get` 默认值会提前求值），改为显式 `pack_len/pad_token_id` 字段。

静态检查：`python -m compileall app examples tests scripts` 退出码 0。

## 3. 真实 HTTP 端到端实测

### 3.1 一键自测脚本

`PYTHON=/tmp/packvenv/bin/python PORT=8011 bash scripts/run_selftest.sh`
（脚本依次执行 pytest → 后台启动 uvicorn → 运行 `examples/demo_client.py`，
结束自动关停服务）。整脚本退出码 0，样例输出末尾：

```
============================================================================
样例运行结果
============================================================================
✅ 全部检查通过：晚到并入包、重领原包、幂等确认、配额拒收、
   最小填充组合、finish 即发、暂空/结束区分均符合预期。
==> 自测全部完成
```

### 3.2 晚到 + 重领关键实测输出（真实服务，端口 8011/8013 各跑过）

主轮次配置 `pack_len=24, min_tokens=18, claim_wait_seconds=3`：
先提交长度 6 的 `demo-001`、长度 8 的 `demo-002`（当前最优合计 14 < 18，
claim 进入等待）；客户端线程在 **0.8s** 后提交长度 10 的晚到样本
`demo-late`。服务端实际返回：

```
包号=1 package_id=demo-main-1796287878-p0001
入选样本顺序=['demo-001', 'demo-002', 'demo-late']
token_ids=[101..106, 201..208, 301..310]            # 24 个，无补齐
position_ids=[0..5, 0..7, 0..9]                      # 每样本内从 0 编号
labels=[102,103,104,105,106,-100, 202..208,-100, 302..310,-100]
loss_mask=[1,1,1,1,1,0, 1,1,1,1,1,1,1,0, 1,1,...,1,0]
填充位数 padding_count=0，等包耗时 wait_ms=801.0
```

打印的 24×24 掩码为三个对角块（`#` 可见、`.` 屏蔽），与块内因果约定一致。

随后实测：

```
✅ 未确认期间再次 claim -> replayed=True
✅ 重领返回同一包号 / 重领内容与原包完全一致
✅ 凭包号 1 首次确认推进，释放 3 个样本名额；确认后 inflight=0
✅ 重复确认返回 duplicate=True 且不推进、不重复释放
```

### 3.3 最小填充组合实测

队列含长度 5/9/7/4 四个样本，`pack_len=24`，队首 5 强制：

```
包 2 入选=['demo-010'(5), 'demo-011'(9), 'demo-012'(7)]，padding_count=3
（DP 在剩余容量 19 内选 9+7=16，合计 21；长度 4 的 demo-013 落选留队，
  GET /rounds 确认 queued_samples=1, queued_token_count=4）
```

### 3.4 送完即发 + 结束信号

finish 后队列剩 `demo-013(4)+demo-020(3)`，claim 立即返回包 3
（`padding_count=17`），ack 后：

```
GET /claim -> HTTP 410
{"status":"ended","code":"ROUND_ENDED","package_count":3,"acked_count":3}
```

独立空轮次（`claim_wait_seconds=0.6`）无样本领取：

```
GET /claim -> HTTP 200 {"status":"empty","code":"ROUND_TEMPORARILY_EMPTY",
                        "waited_ms":600.0,...}   # 实测 elapsed>=0.5s
POST /finish 后 GET /claim -> HTTP 410 status=ended
```

配额轮次（`max_unconfirmed_samples=1`）：第 2 条提交实测
`HTTP 409 error.code=unconfirmed_quota_exceeded`，ack 释放后第 2 条可提交。

### 3.5 curl 走查脚本

`BASE=http://127.0.0.1:8012 PY=/tmp/packvenv/bin/python bash examples/curl_walkthrough.sh`
→ `exit=0`（完整日志 `/tmp/curl-walk.log`）。关键行：

```
==> 3 领包（两条样本 6+8=14 < min_tokens=20，无晚到）
  -> 封包 wait_ms=3000.0 padding=18（到时限封包）
==> 4 重领：package_no= 1 replayed= True padding= 18 wait_ms= 3000.0
==> 5 ack：{"duplicate":false,"advanced":true,"released_sample_count":2,"inflight_sample_count":0}
==> 6 重复 ack：{"duplicate":true,"advanced":false,"released_sample_count":0,...}
==> 7 空领：HTTP 200 {"status":"empty",...,"waited_ms":3000.0,...}
==> 8 finish 后领：HTTP 410 {"status":"ended",...,"package_count":1,"acked_count":1}
```

### 3.6 /docs 与 OpenAPI

后台 uvicorn（与 Dockerfile CMD 相同的 `uvicorn app.main:app --host ... --port ...`）：

```
GET /healthz        -> 200 {"status":"ok"}
GET /docs            -> 200, <title>Token Packing API（微调短样本打包） - Swagger UI</title>
GET /openapi.json    -> 200, 16243 bytes；9 个路径、10 个 schema：
  GET  /healthz
  GET,POST /rounds
  GET  /rounds/{round_id}
  POST /rounds/{round_id}/finish
  POST /rounds/{round_id}/samples
  GET  /rounds/{round_id}/claim
  POST /rounds/{round_id}/packages/{package_no}/ack
  POST /rounds/{round_id}/ack
  GET  /rounds/{round_id}/packages/{package_no}
```

### 3.7 零依赖样例兼容性

用**系统 `/usr/bin/python3`（3.11.2，未安装任何第三方包）**运行
`examples/demo_client.py` 打 venv 中启动的服务：退出码 0，
日志中 63 个 `✅` 检查标记全部通过（样例仅用 urllib/json/threading 标准库）。

### 3.8 Compose 配置校验

```bash
python -c "import yaml; yaml.safe_load(open('docker-compose.yml'))"
# docker-compose.yml OK -> services: ['packing-api']
# 断言 ports == ['8000:8000'] 且含 healthcheck —— 通过
```

## 4. 未覆盖 / 未执行项（如实记录）

- 未在本沙箱执行 `docker compose up --build`：环境无 Docker daemon 且无 root
  安装能力；Dockerfile 与 compose 仅做了静态/结构校验，容器内构建与健康检查
  留待有 Docker 的环境执行（命令见 README 第 3 节）。
- 未做压测/大规模队列性能测试；DP 复杂度与优化方向见 README 第 9 节。
- 未提交 git commit（用户未要求）；所有交付物在工作区未跟踪/未提交状态。
