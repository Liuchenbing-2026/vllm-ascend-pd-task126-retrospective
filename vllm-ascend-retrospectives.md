# vLLM-Ascend 问题复盘合集

> **包含专题**：PD 分离 P 节点 KV 滞留 480s / MC2 与 ALLTOALL 通信冲突 / PR #11641 GDN 宽窗口修复 / DSv4 PD 频繁重启定位 / Mooncake KV 失败吞错致乱码与 NaN  
> **在线合集**：https://liuchenbing-2026.github.io/vllm-ascend-pd-task126-retrospective/  
> **整理日期**：2026-12-10（已完成脱敏核查）

---

## 总览

| 专题 | 涉及版本 / 分支 | 直接原因 | 当前结论与状态 |
| --- | --- | --- | --- |
| **1. PD 分离架构 P 节点 KV 滞留 480s** | `v0.30.0` / `v0.32.0rc1` / `main` | Proxy 发 P 改写 `max_tokens=1` 而发 D 透传原参数；`v0.30.0` 缺 `vllm#57035` 与 `vllm-ascend#20605`，D 报 400 拒收后吞掉释放回调，P 端等待 480s 超时强释放 | `v0.32.0rc1` 已解决（A2 实测 `Force freed expired = 0`）；Proxy 前置拦截分支 `fix/proxy-validate-max-tokens-before-prefill`（`35e422f13`）已通过 101 项 0-NPU 单测 |
| **2. MC2 / ALLTOALL 通信冲突与步点错位** | 跳过 DP allreduce 场景 | 健康探针绕过 P 直打 D 发送 `> 512 tokens` 请求，触发 15 卡进融合 MC2、1 卡进两段 ALLTOALL（共用同一 `self.ep_group` 相互等待导致永久阻塞） | 已验证 `allreduce + pad` 可从机理对齐（社区评估规范部署不触发，未合入主干）；已修改健康探针统一走 `/health`，当前运行正常 |
| **3. PR #11641：DSpark 宽投机窗口（>8 槽）下 GDN 乱码** | `releases/v0.32.0rc`（HEAD `34daea6001`） | `fla_npu` AscendC 核存在 8 槽上限，Dspark `K=7/8` 产生宽度 `> 8` 的 2-D `ssm_state_indices` 后核函数不报错早退，输出缓冲区保留未初始化内容 | PR #11641 已合入 `releases/v0.32.0rc`（`3 files +136/-19`），`> 8` 槽分流至 FLA Triton，Atlas A3 实测准确输出 `391` 且重编译为 `0` |
| **4. DSv4 PD 频繁重启定位（P 节点部分 DP 活锁被杀 + D 节点 30s 超时 / line 819 段错误）** | `v0.32.0rc2.dev0`（`g24407f4f4`）+ `mooncake-transfer-engine-npu 0.3.14.post1` | 晚间发现 `P3/P1/P0` 先被探活杀，其中 `P0` 被杀仅 `49s` 后触发 `D0 DP5` 段错误退出、其余 7 DP 僵死 5m44s；P 节点部分 DP 卡死（`Running: 0, Waiting: 93, Deferred: 5, 22.8% KV` 且无 UCM 报错）根因已定音为 `vllm#66724` / `vllm-ascend#22499`：`SingleTypeKVCacheManager` 误将滑窗外 `null_block`（0B 显存空占位）与共享块 `ref_cnt > 1` 当作真显存扣减导致准入算成 `0` 块而活锁 | **P 活锁根因已定（`#22499` / `#21107` 已合，与 `vllm-0.32.0-22499-kv-admission.patch` 等价）**：`ucm 0.10.0` 已排除 UCM 熔断（`UCM#1746`）；`0.32` 实证 `DSv4.1 + swa_bounded_replay` 仍需打 `#22499`（且 `不会引入` DSv4 精度问题）；D 侧待核对 `D0` 对端 IP、`ASCEND_THREAD_POOL_SIZE=1` 与 `line 819` coredump |
| **5. Mooncake KV 失败吞错致乱码、NaN 与 Grammar 中止** | `v0.32.0rc1+` / `main`（截至 `2026-12-10`） | PD `MooncakeHybridConnector`（`main` `mooncake_hybrid_connector.py:737-750`）在 `except` 捕获传输异常后 `finally` 仍调用 `update_done_task_count` 且未上报 `failed_recving`；KV Pool `AscendStoreConnector`（`#22790`）在混合回退 GET `-704` 后打 `Skip invalid-block fallback` 且未调用 `_record_failed_request()`，导致 Decode 拿着脏/残缺 KV 继续算乱码与 `NaN` | **截至 `2026-12-10` 仍未在 `main` 解决**：`#20488`（PD Hybrid）、`#22790/#22791`（KV Pool）、`#25498`（同步 `recompute`）均处于 `OPEN` 未合入；仅普通 PD `MooncakeConnectorV2` 已于 `10-15` 经 `#18823` 修复 |

---

## 一、PD 分离架构 P 节点 KV Cache 滞留 480s 问题复盘

> **排查版本**：`v0.30.0` / `v0.32.0rc1` / `main` ｜ **默认连接器**：`MooncakeConnectorV2`  
> **实机验证平台**：Atlas 800I A2（1P1D、`Qwen3-1.7B`、`v0.32.0rc1`、`abort_timeout=15s`）  
> **核心结论**：`v0.30.0` 同时缺少 `vllm#57035` 与 `vllm-ascend#20605`，导致**普通超长**与**单参数超长**两类高频请求在 D 节点拒收 400 后未回传释放回调、锁死 P 节点 KV **480s**；`v0.32.0rc1` 已消除该滞留问题，A2 实机实测 **`Force freed expired = 0`**。

### 1.1 问题现象与影响范围

- **P 节点算力空闲（`Running: 0`）**：Prefill 节点无活跃计算任务，但 NPU KV Cache 占用持续上涨且不释放。
- **业务请求大面积排队（`WAITING` 积压）**：可用 KV 块耗尽后，正常请求被阻塞在等待队列。
- **D 节点未拉取 KV**：对应请求的 KV 块滞留在 P 侧约 **480 秒（8 分钟）** 后才触发超时强制释放（`Force freed expired`）。

| 评估维度 | 具体影响与实测指标 |
| --- | --- |
| **波及版本与节点角色** | 仅影响 `v0.30.0`（及更早缺补丁版本）PD 分离架构的 Prefill（P）节点；Decode 节点、非 PD 混部及 `v0.32.0rc1+` 高频场景零滞留。 |
| **KV 容量叠加速率** | Atlas 800I A2 实测：单条约 `1.8k tokens` 请求锁住 **15 blocks**（`1.7%` KV）；**14 秒内 3 条**即将 P 侧 KV 占用从 **`1.7%` 升至 `5.2%`**（45 blocks）。 |
| **业务性能影响** | KV 池假满载导致正常请求排队，造成 TTFT 上升与有效吞吐下降。 |
| **单次恢复周期** | `v0.30.0` 需等待 **480s** 超时强释放；`v0.32.0rc1` 实现毫秒级释放、零叠加。 |

### 1.2 问题根因（两跳不对称 + `delayed_free_requests` + 双补丁缺失）

在 PD 分离链路中，Proxy 将一次请求拆成两跳执行：

1. **发 P（改写参数）**：Proxy 的 `build_prefill_request()` 在发往 Prefill 节点前，将请求参数改写为 `max_tokens=1`。只要 P 生成的第 1 个 token 不是 EOS（常规请求绝大多数如此），P 就会以 `FINISHED_LENGTH_CAPPED`（`finish_reason="length"`）结束，而不会走 `stop` 路径自动释放 KV。
2. **锁 KV（`delayed_free_requests`）**：为防止 P 在 D 完成 RDMA 拉取前覆盖 KV 块，`pull_scheduler.py` 将该请求挂入 `delayed_free_requests` 队列，等待 D 回发 ZMQ `DONE_RECVING_MSG`。
3. **发 D（透传完整原参数）**：P 返回 `200 OK` 并锁住 KV 后，Proxy 将携带**原始完整参数**的请求发给 Decode（D）节点；一旦 D 校验不通过直接拒收 400 且未向 P 回发 `DONE_RECVING_MSG`，P 侧 KV 块只能等待 `VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT`（默认 **480 秒**）到期强释放。

| # | 高频触发场景 | 场景含义与典型示例 | 在 `v0.30.0` 锁死 P 480s 的原因 |
| :---: | --- | --- | --- |
| **1** | **普通超长**（`max_tokens <= max_model_len` 且 `input + max_tokens > max_model_len`） | 单参数和输入各自未超限，但之和超限（例：`max_model_len=2048`，`input=1800` + `max_tokens=1000`）。 | `v0.30.0` 缺少 `vllm#57035`：旧版 `vllm/renderers/params.py:222` 在 Tokenizer 阶段将 `max_tokens` 从输入上限扣除（`2048-1000=1048 < 1800`），导致 D 报 400 拒收；同时缺少 `vllm-ascend#20605`，D 未通知 P 释放，P 锁死 480s。 |
| **2** | **单参数超长**（`max_tokens > max_model_len`） | 单个输出上限参数即大于模型上下文上限（例：`max_model_len=2048`，`input=10`，SDK 默认传 `max_tokens=3000`）。 | Proxy 发 P 强改 `max_tokens=1`，P 先返回 200 锁块并执行一次无效 Prefill；发 D 带原值 `3000`，D 在 `vllm/renderers/params.py:259` 入口校验直接返回 **400（不进 Scheduler）**。`v0.30.0` 因缺 `#20605` 未通知释放，P 锁死 480s。 |

### 1.3 定位过程（五步排查与实机纠偏）

| 步骤 | 定位动作 | 关键发现 |
| :---: | --- | --- |
| **Step 1 · 现象定界** | 核实 P 节点 `Running: 0` 却 `WAITING` 积压 | 确认问题不在计算引擎阻塞，而在 `pull_scheduler.py` 的 `delayed_free_requests` 480s 超时机制。 |
| **Step 2 · 源码链路审计** | 追踪 `Proxy -> P -> D` 两跳调用 | 发现 Proxy `build_prefill_request()` 强改发 P `max_tokens=1`，对 D 透传原始超长参数，造成两跳校验不对称。 |
| **Step 3 · 跨版本源码对齐** | 对比 `v0.30.0` / `v0.32.0rc1` / `main` | 查明 `v0.30.0` 同时缺少 `vllm#57035` 与 `vllm-ascend#20605`，解释了现网普通超长场景高发卡死的原因。 |
| **Step 4 · A2 实机纠偏** | 在 Atlas 800I A2 上设 `abort_timeout=15s` 实测 `v0.32.0rc1` | 静态读码最初怀疑 `v0.32` 在 `max_tokens=3000 > 2048` 报 400 时也会锁 P；实机中原生 `v0.32` 未触发 `Force freed`，且捕捉到 P 侧 `with no pending delayed free` 告警，据此回溯源码确认 `vllm/entrypoints/generate/base/serving.py:271-297` 的 `_with_kv_transfer_rejection_cleanup()` 清理钩子已在入口负责释放。 |
| **Step 5 · 闭环验证** | 核验两类核心场景在 `v0.32.0rc1` 的表现 | 确认 `v0.32.0rc1`（默认 `MooncakeConnectorV2`）对普通超长与单参数超长均无滞留（`Force freed expired = 0`）。 |

### 1.4 三版本状态对照、验证边界与落地建议

| # | 高频触发场景 | `v0.30.0` | `v0.32.0rc1` | `main` | 解决机理与关联 PR |
| :---: | --- | --- | --- | --- | --- |
| **1** | **普通超长**（`max_tokens <= max_model_len` 且 `input + max_tokens > max_model_len`） | 锁 P 480s | 已规避 | 已规避 | `vllm#57035`（路径 A）：不再从输入上限扣除 `max_tokens`，在 `get_max_tokens()` 自动 clamp 至 `max_model_len - input_len`（例：缩为 `248`），D 返回 200 正常完成且不浪费 P 算力。 |
| **2** | **单参数超长**（`max_tokens > max_model_len`） | 锁 P 480s | 不锁 KV（P 仍算一次 Prefill） | 已提交 Proxy 前置拦截分支 | **引擎保底**：`OpenAIServing` 钩子 + `vllm-ascend#20605` 在 D 报 400 时发 ZMQ DONE 释放 P；<br>**Proxy 前置拦截（方案 B）**：分支 `fix/proxy-validate-max-tokens-before-prefill`（Commit `35e422f13`）发 P 前校验返回 400，**0 P/D 命中、0 Prefill 算力浪费**。 |

**实机与单测验证边界**：
- **A2 实机已测项**（Atlas 800I A2 1P1D · `Qwen3-1.7B` · `v0.32.0rc1` · `abort_timeout=15s`）：
  - **D 无 DONE 叠锁机理**：14 秒内 3 条约 `1.8k tokens` 请求在 P `Running: 0` 下将 KV 从 `1.7%` 叠到 `5.2%`（45 blocks），15s 后报错 `Force freed expired Mooncake request ... after 15 seconds`。
  - **场景 2 修复态（`v0.32.0rc1`）**：实发 `max_tokens=3000 > 2048` 确认 D 报 400 后由 `OpenAIServing` 钩子 + `#20605` 即时释放 P，`Force freed expired = 0`。
- **镜像源码核实项（未单起 `v0.30.0` 容器跑请求）**：`v0.30.0` 镜像缺少 `vllm#57035` + `#20605`，`v0.32.0rc1` 场景 1 `vllm#57035` clamp 已逐行核实源码。
- **方案 B 0-NPU 单测验证（Commit `35e422f13`）**：修改 `examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py`（`+91/-1` 行）；未打补丁时新增用例 `test_max_tokens_exceeds_max_model_len_rejected_before_prefill` 失败（`2 failed, 99 deselected`），打补丁后 `pytest tests/ut/proxy/ -v` **`101 passed in 20.42s`**，超限请求 P/D 命中计数均为 `0`，`ruff` / `mypy` / `check_vllm_ascend_pins.sh` 全绿（待 1P1D 实机补充端到端验证）。

**落地措施汇总**：
1. **方案 A（引擎升级 / 最小回合）**：首选升级至 `v0.32.0rc1+`；若现网 `v0.30.0` 暂不便整版升级，回合 `vllm-ascend#20605`（`pull_scheduler.py` 补齐 `do_remote_prefill=True` 发送 ZMQ `DONE_RECVING_MSG`）可立即停止 480s 锁死，可选同步回合 `vllm#57035`。
2. **方案 B（Proxy 前置拦截）**：通过懒加载缓存 `/models` 的 `max_model_len`（实例池变更时失效，异常时 Fail-Open），在 `assign_instances()` 前校验整数 `max_tokens` / `max_completion_tokens` 是否大于 `max_model_len`，超限直接返回 HTTP 400；`input + max_tokens > max_model_len` 仍交给下游 `vllm#57035` clamp 处理，形成“能算准的网关早拦截，依赖 Tokenizer 的引擎兜底”双层分工。
3. **方案 C（运维超时兜底）**：在 P 节点显式将 `VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT` 从默认 `480s` 调紧至 `30~60s`（`main` 对应配置 `kv_lease_duration`），同时对齐客户端默认 `max_tokens`。

---

## 二、MC2 / ALLTOALL 通信冲突与步点错位机制复盘

> **核心结论**：探索并验证了 `allreduce + pad` 可从机理上解决步点错位与跨 512 算子分叉，但社区评审认为规范部署下探针不会绕过 P 直接向 D 发推理请求，未合入主干；**现网已修改健康探针逻辑（统一走 `/health`），当前运行正常，暂无问题**。

### 2.1 冲突机理：健康探针越界触发 MC2 与 ALLTOALL 死锁

#### 1. 负载分叉（跳过 DP allreduce 前提下）
- **15 张正常 Decode 卡**：`rank 0–4, 6–15` 单步仅处理正常解码请求（`<= 512 tokens`，例如 `384 tokens`），本地判定进入融合 **MC2**。
- **1 张命中健康探针的 D 卡（`r5`）**：健康探针绕过 Prefill 直接向 Decode 发来大于 `512 tokens` 的推理请求（例如 `600 tokens`），本地判定进入两段式 **ALLTOALL**。（此外若误打 `_dummy_run(1)` 让 `0-token` rank 单独多跑一圈，同样会引发步点圈号错位。）

#### 2. 底层各自在等什么，为什么等不回来（`vllm_ascend/ops/fused_moe/token_dispatcher.py`）

| 参与方 | 实际发起的集合通信调用 | 各自在等什么与为何等不回来 |
| --- | --- | --- |
| **15 张走 MC2 的卡**（`TokenDispatcherWithMC2`） | `torch_npu.npu_moe_distribute_dispatch_v2(group_ep=moe_all_to_all_group_name)` | 直接进入 MC2 融合通信窗口，在 HCCL 域屏障等待第 16 张卡（`r5`）也调用 `npu_moe_distribute_dispatch_v2` 完成握手并交换 token。这 15 张卡已停在融合算子内，不会发出其他集合通信。 |
| **1 张走 ALLTOALL 的卡 (`r5`)**（`TokenDispatcherWithAll2AllV`） | `_dispatch_preprocess()` 内先调用 `gather_from_sequence_parallel_region(num_local_tokens_per_expert, group=self.ep_group)`（后续再调 `async_all_to_all` + `.wait()`） | 尚未走到发送 token 数据，就先在同一 `self.ep_group` 上发起 `AllGather`，等待其余 15 张卡上报各自的 `num_local_tokens_per_expert` 来计算 `output_splits`。算不出 `output_splits` 就无法继续执行 `all_to_all`，也不会进入 `dispatch_v2`。 |

**死锁原因**：双方复用同一 `self.ep_group`（同一条 HCCL 通信环），但 15 张卡在等 `npu_moe_distribute_dispatch_v2`，第 16 张卡在等 `AllGather(num_local_tokens_per_expert)`，彼此都不会发出对方等待的集合通信调用；NPU 流阻塞等待且无自动超时退出，导致 `num_requests_running=0`、`shm_broadcast` 每 60s 超时打印，只能重启恢复。

### 2.2 对齐方案说明：`allreduce + pad` 与社区评审结论

- **什么是 `allreduce`（开算前先对齐全局上限）**：16 张卡把“本步各自有多少 token”写入一张 **384 字节（`6x16 int32`）** 元数据表，通过 `dist.all_reduce(MAX)` 汇总出全组唯一的 `max_num_tokens`（例 `max(384, 0, 600) = 600`），据此决定全组统一走 `ALLTOALL`（`>512`）或统一走 `MC2`（`<=512`）。
- **什么是 `pad`（补齐等高并附带 mask）**：16 张卡本地张量行数不等（`[384, H]`、`[0, H]`、`[600, H]`）。`pad` 在行数不足的卡末尾补占位零行，使全组张量形状一致均为 `[600, H]`；同时用 `x_active_mask` 将真实行标 `True`、补齐行标 `False`，MoE 计算阶段跳过 `False` 行，保证计算结果不受补齐行影响。

| 步骤 | 核心机制 | 解决的问题 |
| :---: | --- | --- |
| **Step 1 · 同步报 0 不抢跑** | 有负载 rank 报真实 token 数（如 `384` / `600`）；`0-token` rank 在同一次 allreduce 里同步报 `0` | 既不缺席同步，也不单独多跑 `_dummy_run(1)`，16 卡步点序号保持一致 |
| **Step 2 · 384B 元数据对齐** | `dp_utils._run_ar()` 执行 `dist.all_reduce`（`6x16 int32 = 384B` 轻量元数据），全组 16 rank 拿到同一个 `max_num_tokens`（例 `600`） | 消除各 rank 视角差异，提供唯一算子选择依据与 padding 目标上限 |
| **Step 3 · 统一算子与形状** | 全组依据同一 `max_num_tokens` 同走 MC2 或同走 ALLTOALL；统一按 `max_num_tokens` padding（例 `[384/0/600, H] -> [600, H]`），补齐行置 `x_active_mask=False` | 通信次数、算子原语与张量形状完全一致，补齐行不参与 MoE 计算 |

**社区评审结论**：`allreduce + pad` 已完成技术验证，但社区评审认为在规范 PD 部署下（健康探针不绕过 P 直接向 D 发推理请求）不会触发该问题，不建议在主干引入全步同步与 padding 开销，最终未予合入。

### 2.3 当前处置与状态

- **已修改健康探针逻辑**：探活请求统一收敛到 `/health`，停止健康探针绕过 Prefill 直接向 Decode 节点发推理请求。
- **当前状态**：保持上游主干代码精简，修改探针后现网运行平稳，当前暂无问题。

---

## 三、PR #11641：DSpark 宽投机窗口（>8 槽）下 GDN 静默乱码修复

> **PR 链接**：https://github.com/vllm-project/vllm-ascend/pull/11641 ｜ **状态**：`MERGED`（2026-11-27 16:52 CST，由 `@wxsIcey` 合入）  
> **目标分支**：`releases/v0.32.0rc`（HEAD `34daea6001`，锁定 `vLLM v0.32.0`） ｜ **改动体量**：`3 files +136/-19`（生产 `+50/-19`）  
> **涉及特性**：`Qwen3.6-35B-A3B` + DSpark 投机解码（`K=7/8`，窗口宽 `8–9` 槽）

### 3.1 根因分析与 8 槽分流机制

在线性注意力（Gated Delta Net，GDN）的投机解码验证步中，每条序列携带 `1 + K` 个验证 token。常用草稿步数 `K=3/4`（窗口宽 `4/5`）未超过 `fla_npu` AscendC 核函数 `recurrent_gated_delta_rule` 硬编码的 **8 槽上限**（`_MAX_RECURRENT_GDN_TOKENS = 8`），可正常计算；当 DSpark 开启 `K=7/8` 使二维 `ssm_state_indices` 宽度 `> 8` 时，AscendC 核函数检测到超限后**不抛异常直接早退返回**，导致输出缓冲区保留未初始化数据，下游生成 `256` 个 `U+FFFD` 乱码，接收率降至 `0%`（`0/2040`）。

**修复策略（`vllm_ascend/ops/gdn.py`，`+50/-19`）**：
1. 在 `AscendGatedDeltaNetAttention._forward_core()` 进入分流判断前，外层先统一执行一次 `l2norm_fwd(query_spec)` 与 `l2norm_fwd(key_spec)`。
2. 通过 `use_upstream_recurrent = getattr(attn_metadata.spec_decode_metadata, "use_upstream_recurrent", False) or (spec_state_indices_tensor.ndim == 2 and spec_state_indices_tensor.shape[1] > _MAX_RECURRENT_GDN_TOKENS)` 判定路径：
   - **窄窗口 / 1-D（`<= 8` 槽）**：保留原有 `_flatten_recurrent_state_indices()` 与 `fla_npu` AscendC 路径，常规并发路径完全不变。
   - **宽窗口（`> 8` 槽，2-D）或显式指定**：直接透传 2-D `ssm_state_indices`、`cu_seqlens` 与 `num_accepted_tokens`，分流至 FLA Triton `fused_recurrent_gated_delta_rule`。

**切换至 FLA Triton 路径的三项关键约束**：
1. **单次 L2 归一化与显式缩放**：外层已执行 `l2norm_fwd`，调用 FLA Triton 必须保持默认 `use_qk_l2norm_in_kernel=False` 避免核内二次归一化造成数值偏移，同时显式传入 `scale=key_spec.shape[-1] ** -0.5`。
2. **二维索引透传与 `-1` 槽跳过**：宽窗口跳过一维展平，保留混合批中各请求的真实二维页步长；FLA Triton 原生识别 `PAD_SLOT_ID = -1` 空槽位并跳过状态读写，避免污染状态池。
3. **ACLGraph 静态形态兼容**：分流依据图捕获期即可确定的 `ssm_state_indices` 第二维宽度，参数 dtype/shape 与 `inplace_final_state=True` 保持静态一致，重放不触发动态重编译。

### 3.2 Atlas A3 实测数据与改动文件清单

**实测环境**：Atlas A3 · `Qwen3.6-35B-A3B` + DSpark · TP2+EP · `FULL_DECODE_ONLY` · `v0.32.0`（16 请求 / 并发 8）

| 实验组 | 窗口宽度 | 确定性输出（`17*23`） | 吞吐（`c=8`） | 接收率 / 平均接收长度 | ACLGraph 重编译次数 |
| --- | --- | --- | --- | --- | --- |
| **修复前 · `K=8`** | 9 slots（`> 8`） | `256 x U+FFFD` · `0%`（`0/2040`） | `118.56 tok/s` | `0.01%` / `1.00` | — |
| **修复后 · `K=7`** | 8 slots | `391`（0 `U+FFFD` · `28.57%`） | `192.61 tok/s` | `25.87%` / `2.81` | `0` |
| **修复后 · `K=8`** | 9 slots（`> 8`） | `391`（0 `U+FFFD` · `25.00%`） | `126.65 tok/s` | `25.33%` / `3.03` | `0` |

**修改文件清单（`3 files +136/-19`）与 CI 结果**：

| 文件路径 | 改动量 | 职责定位 | 关键细节 |
| --- | --- | --- | --- |
| `vllm_ascend/ops/gdn.py` | `+50 / -19` | 生产代码（唯一） | 定义 `_MAX_RECURRENT_GDN_TOKENS = 8`；外层单次 `l2norm_fwd`；宽窗口透传 2-D `ssm_state_indices` 分流至 FLA Triton。 |
| `tests/ut/ops/test_gdn_spec_recurrent_dispatch.py` | `+82 / -0` | 单元测试 | 新增参数化单测 `test_spec_recurrent_dispatches_by_window_width`（覆盖窗口 `8` 走 AscendC 与 `9`/`16` 走 FLA Triton）；修复前后 `3 failed -> 3 passed`（`test_gdn*.py` 全量 `169 passed`）。 |
| `release_notes/fragments/11641.yaml` | `+4 / -0` | 发布说明 | 补充 `releases/v0.32.0rc` 用户可见 BugFix 条目。 |

- **合并前门禁 CI**：`28 pass`（覆盖 `pre-commit`、双基线 `cpu-ut` 与 `ci-gate`）。

### 3.3 关键技术问答摘要

1. **为什么 `K=3/4` 正常而 `K=7/8` 静默乱码不报错**：`K=3/4` 验证宽度为 `4/5 <= 8` 在 `fla_npu` AscendC 支持范围内；`K=7/8` 宽度达 `9 > 8` 时核内直接早退未写输出缓冲且不抛异常，导致读到未初始化数据。
2. **如何防止切换到 FLA Triton 后发生重复 L2 归一化**：在进入分流判断前外层统一做一次 `l2norm_fwd`，FLA Triton 保持 `use_qk_l2norm_in_kernel=False` 并显式传入 `scale=head_dim ** -0.5`。
3. **为什么宽窗口直接传 2-D `ssm_state_indices` 而不展平**：一维展平仅适配 `fla_npu` 签名；直接传 2-D 可在混合批中保留行步长并由 FLA Triton 原生跳过 `PAD_SLOT_ID = -1`。
4. **为什么使用 `getattr(..., "use_upstream_recurrent", False)`**：`releases/v0.32.0rc` 锁定 `vLLM v0.32.0`，元数据对象可能尚未暴露该属性，使用 `getattr` 可避免 `AttributeError`。
5. **开启 `FULL_DECODE_ONLY` 后是否引入 ACLGraph 重编译**：不会；Atlas A3 实测 `K=7` 与 `K=8` 重编译次数均为 `0`。

---

## 四、DeepSeek-V4-Flash PD 分离频繁重启定位记录

> **涉及组件版本**：`vllm 0.32.0` ｜ `vllm-ascend 0.32.0rc2.dev0+g24407f4f4` ｜ `mooncake-transfer-engine-npu 0.3.14.post1` ｜ `memfabric_hybrid 1.3.0` ｜ **硬件形态**：Atlas A3（同超节点内走 HCCS/UB，无 NPU 侧 RoCE）  
> **核心结论**：目前已观测到 3 轮同特征 D 节点崩溃（`10:35`、`15:28 DP7`、`20:09 DP5`），同时已对 **`P3/P1/P0` 多台 P 节点“某 3 个 DP 卡住无输出 → 健康探针杀容器”完成根因定音（`vllm#66724` / `vllm-ascend#22499` & `#21107`）**：在混合滑窗模型（DSv4.1）+ 外部异步加载场景下，调度器 `SingleTypeKVCacheManager.get_num_blocks_to_allocate(apply_admission_cap=True)` 误把滑窗外不占真显存的 **`null_block`（空占位符）**与共享不可回收块（`ref_cnt > 1`）当成真显存从准入上限中扣除，导致滑窗组预留算成 `0` 块、物理块被后续请求抢空、队头加载完后实际分配失败并在 FCFS 队头反复 `break`，造成 `Running: 0, Waiting: 93, Deferred: 5`、NPU KV 仅 `22.8%` 且死前无任何报错日志的永久活锁（`ucm 0.10.0` 已排除 UCM 熔断卡死）。`vllm-0.32.0-22499-kv-admission.patch` 与 `vllm-ascend#22499` 等价，且 **`0.32` 实证 `DSv4.1 + swa_bounded_replay` 仍需打 `#22499`**，**`不会引入` DSv4 精度问题**；修掉 P 活锁即可大幅切断“P 被探活杀 → 49s 后触发 D `line 819` 段错误 → D 假活反杀更多 P”的互拖循环。

### 当前定位进展

- **3 轮 D 节点崩溃完全同构（跨多卡、仅死单 DP、假活至 K8s 强杀）**：上午 `10:35:55`、下午 `15:28:24`（`DP7_TP0`）与晚间 `20:09:32–33`（`DP5`）均表现为崩溃前 1 秒其余引擎吞吐/DSpark 仍正常（晚间 `56–208 tok/s`，接收率 `37%–56%`），随后单 DP 进 C++ 段错误退出（`DP5` `pid=3193` 对残留子进程发送 `SIGKILL count=1`），其余 7 个 DP 保持 `/v1/models`、`/metrics` 返 200 且吞吐跌为 `0.0 tok/s`，直到约 204s 后存活卡 HCCL 超时（晚间 `20:13:50` `0_TP1_EP1 pid=3843`）并在 `5m44s–10m` 后由 K8s 杀 Pod 重建（晚间 `20:15:16`）。
- **新增晚间双向连环线索（`P0` 被杀后 `49s` 即拖崩 `D0 DP5`）**：K8s 记录显示 `D0` 在 `19:44–20:09` 尚未重启前，`P3 (19:44:47)`、`P1 (19:50:45)`、`P0 (20:08:43)` 连续因 `failed liveness probe` 被杀；`P0` 被杀仅仅 `49 秒`后 `D0` 即报段错误（期间 `20:09:27` 起又同步出现 `router:7100 Connection refused`）。说明 30s 超时不一定来自网络硬件，**对端 P 节点被 K8s 提前杀掉同样会把正在拉 KV 的 D 打进 `deferred cleanup` 段错误**（也呼应了上午 plog 见到的 `errno=32 Broken pipe`）。
- **已排除的干扰项**：(1) P 侧 `_bincount_kernel` 只是 `480s` 强释 KV 恢复采样时的无害提示；(2) P 静音时总 KV 仅 `22.8%`；(3) 全天多数 `Drafted: 5` 是常态噪声（仅 `15:28:03` `0/120` 属 `ret=-1` 吞错）；(4) **晚间 `20:13:58–20:14:02` 出现的 `isSmmuFault=1` / `MTE accesses an invalid GM address` 发生在 `DP5` 崩溃 4.5 分钟后、存活卡 `context is abort (20:13:50)` 退出清理 IPC/HCCL 阶段**，属已死进程释放显存引起的次生清理报错，不是根因。
- **已定音 P 节点“部分 DP 卡住无输出”根因（`vllm#66724` / `vllm-ascend#22499`，已核对上传补丁与 `ucm 0.10.0`）**：现网使用 `ucm 0.10.0` 且死前无 UCM 报错已基本排除 UCM 熔断卡死（`UCM#1746` / `PR#1726`）；P 侧 **`Running: 0, Waiting: 93, Deferred: 5, NPU KV 22.8%, External prefix cache 71.0%, UCMConnector=()`** 且无报错日志，与 `vllm#66724`（`vllm-ascend#22499` / `#21107`）1:1 吻合——上传的 `vllm-0.32.0-22499-kv-admission.patch` 与 `releases/v0.32.0rc` 已合入的 `patch_kv_cache_admission.py` 逻辑逐行等价（逆序扫 `req_blocks` 遇 `block.is_null` 停、只计 `block.ref_cnt == 1` 的独占可回收块、首次准入按 `num_skipped_blocks + admission_cap` 预留）。
- **已核实 `v0.32` `DSv4.1 + swa_bounded_replay` 与 DSv4 精度边界**：(1) 上游 `vllm@v0.32.0`（`deepseek_v41/attention.py:537-547`）会在 `PCP > 1` 禁用 `swa_bounded_replay`，但 **`vllm-ascend@releases/v0.32.0rc` 替换了该层**（`kv_cache_interface.py`：`PCP > 1` **不禁用** `swa_bounded_replay`，仅 `platform.py` 中 4 个自定义调度器 `recompute_scheduler_enable` / `dyntra_lb_config` / `profiling_chunk_config` / `enable_balance_scheduling` 会将其关闭）；(2) **即使开启 `swa_bounded_replay`，仍必须打 `#22499`**——因为 `swa_bounded_replay` 仅取消滑窗前缀缓存（消掉 `ref_cnt > 1` 共享），`SlidingWindowManager` 在 `replay_start` 之前仍使用 `null_block` 占位，仍会触发 `len(req_to_blocks)` 扣除过头活锁；(3) `#22499` **不会引入 DSv4 精度问题**（仅修改准入块账本计算，不改计算/KV/采样；官方 A5 PD 实测 GPQA 基线与补丁初始均 `177/198`，McNemar `p=0.8238`，DSpark 128k 接收率稳定且 0 请求失败）。
- **已修正 A3 排查方向（排除 A2 NPU RoCE PFC 误判）**：A3 超节点内走 HCCS/UB、无 NPU 侧 RoCE，`#21821` 的网卡 PFC 冲突不适用纯 A3 超节点内场景（只有 P-D 跨超节点走 `roce:host` 时才看 Host 网卡 `rdma link` / `ethtool -S`）。

### 4.0 下一步排查思路与现场动作

1. **P0 · 1 分钟检查 P 节点补丁、`use_layerwise` 与抓取卡住 DP 调用栈（确认命中 `vllm#66724` 还是 `UCM#1792/#1746`）**：
   - 在 P 容器确认是否已包含 `#22499` 补丁文件：`ls -l /vllm-workspace/vllm-ascend/vllm_ascend/patch/platform/patch_kv_cache_admission.py`，并核对 UCM 配置是否使用 **`use_layerwise: false` / `use_request_async_load: true`**。
   - 下次 P 节点某 3 个 DP 卡住、探针还没杀容器前，对卡住的 DP 执行 `py-spy dump --pid <EngineCore_pid>`：
     - 若栈停在 `schedule()` / `allocate_slots()` 且 `Running: 0, Waiting: N, Deferred: >0` → **命中 `vllm#66724` 家族**（缺 `#22499` 则合入；若已含 `#22499` 则重点核对上游 `vllm#66379` parked load 预留 / `#69841` 共享前缀预留，并可灰度切 `use_layerwise: true` 或关 async load 避开 `Deferred` 路径）；
     - 若工作线程卡在 UCM `Buffer::Get()` / `LoadQueue` → **命中 `UCM#1746` / `UCM#1792`**，升级含 `UCM PR#1726` 的版本。
2. **P0 · 1 分钟核实 `D0` 上文对端 IP 与 `P0/P1/P3` 探活 + `router-0`**：
   - **翻看 `D0` 在 `20:08:40–20:09:32.482` 的上文日志**：确认 `Segmentation fault` 顶部帧是否仍为 `mooncake_hybrid_connector.py:819`、是否有 30s 超时且指向的对端 `remote_session_id` IP 正是 `20:08:43` 被杀的 `P0`。
   - **核查 `P0/P1/P3` 被杀前日志与 `router-0`**：确认是否确为部分 DP 静默卡死后被健康探针杀死，并查 `19:40–20:15` `router-0` 解释 `router:7100 Connection refused`（`20:09:36` 已到 `Attempt 4/60`）。
3. **治本 P1 · 灰度测 `ASCEND_THREAD_POOL_SIZE=1` + 补捞故障窗 plog 与 `line 819` coredump**：
   - 10 秒确认 2P1D 是否同超节点（走 HCCS/UB 排除 RoCE）；在 A3 测试实例测 `ASCEND_THREAD_POOL_SIZE=1`（对应 `#21821` 复现 1 / `cann/hixl#1027`），按需用 `vllm-ascend#22334` 去掉隐式 `qos=1`。
   - 捞 **`15:26:30–15:28:30`（`DP2/3/7_TP0`）与 `20:08:40–20:09:35`（`DP5`）故障窗 HIXL plog**，并开 `ulimit -c unlimited` 抓 `line 819` 的 `gdb bt` 评估升级 Mooncake（引入 `#5881`）。
4. **止血必做 · 立刻可上线（先切断 P/D 双向互杀）**：
   - **D 节点**：改成任意单 DP 退出即整 Pod 重启（消灭 5–10 分钟假活黑洞）；修复 `mooncake_hybrid_connector.py:691-698` 在 `ret=-1` 时不调用 `update_done_task_count`。
   - **P 节点**：把 `VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT` 从 `480s` 降到 **`30–60s`**；同时临时评估关闭/旁路异步加载（`use_request_async_load` / `use_layerwise: true`）验证是否消除部分 DP 卡死。

### 4.1 故障传导过程（双向连环与单轮四阶段）

1. **上游触发（晚间新发现）**：`P3/P1/P0` 先因 `failed liveness probe` 被 K8s 杀掉；正在向刚被杀的 `P0` 拉 KV 的 D Worker（`20:08:43 -> 20:09:32`，间隔 `49s`）或自身撞上 HIXL 并发卡死的 `TP0` 在 30s 超时后触发 `multi_transport.cpp:198` `cleanup has been deferred`（`ret=-1`）。
2. **D 单 DP 段错误退出**：下午 `15:28:24 Worker_DP7_TP0_EP14` 在 `mooncake_hybrid_connector.py:819` 崩溃（同上午 `10:35:55`）；晚间 `20:09:32–33 D0`（`DP5` `pid=3193`）同样触发 `Segmentation fault` 退出（`20:10:09` 向同组残留 Worker 发 `SIGKILL count=1` 并报 `EngineDeadError`）。
3. **其余 7 个 DP 假活僵死 5–10 分钟**：`DP0~DP4, DP6, DP7`（或下午 `DP0~DP6`）未退出且 `/v1/models`、`/metrics` 仍返 `200 OK`，引擎全部卡在 `0.0 tokens/s`，+60s 报 `shm_broadcast`，约 +204s 存活卡触发 `HCCL_EXEC_TIMEOUT=204s` 报错（`507011` / `107020`）并在 IPC 退出清理时伴生次生 `isSmmuFault=1` / MTE 访问超限，最终由 K8s liveness 杀死重建（`15:38:39` / `20:15:16`）。
4. **反向拖死其他 P 节点**：D 假活 5–10 分钟期间，其他 P 节点叠加 `480s` 延迟释放锁 KV 与 `router:7100` 失联，积压请求并在 +480s 强释前后因探活失败被杀重启，再次触发新一轮 P→D 连环故障。

### 4.2 双周期日志时间线与干扰项说明

**第一轮：白天复现（`10:35` & `15:27–15:38` · D 节点 `DP7_TP0` → 拖重启 P 节点）**

| 时间 | 节点 / 进程 | 日志内容 | 对应说明 |
| --- | --- | --- | --- |
| `10:35:55` | D 节点 Worker | `Fatal Python error: Segmentation fault` at `mooncake_hybrid_connector.py:819`；随后 8 引擎 `0.0 tok/s` 但 `/health 200 OK` | 上午出现过一次完全同栈的崩溃，与下午 `15:28:24` 相同。 |
| `11:10–11:51` | D `0_TP0_EP0 (pid=3568)` plog | `hixl_client.cc:409 CheckAlive send heartbeat failed, errno=32 Broken pipe`；`11:51:47` `notify wait timeout=204s` -> `event wait timeout=234s` -> `ErrCode=107020` | 确认底层走 HIXL；对端 P 重启后旧连接报 `Broken pipe`，`11:51` 是上午存活卡等兄弟卡满 `204s` 后的退出日志。 |
| `15:27:06` | D 节点 Worker | `Mooncake transfer failed ... ret=-1` | 下午最早见到的报错；按 30s 超时倒推，传输约从 `15:26:36` 开始阻塞。 |
| `15:27:23` & `15:28:03` | D `APIServer(99)` | `15:27:23` `Accepted: 0 / Drafted: 9`；**`15:28:03.811` `Accepted: 0 / Drafted: 120 tokens (12.00 tok/s)`, `Per-position: 0.000 x 5`, `0.0%`**（全天 24h 另有 `1,638` 条单步 `Drafted: 5`） | 全天多数 `Drafted: 5` 是单步短请求常规统计；**`15:28:03` 连续 24 步 `0/120` 是 `ret=-1` 吞错放行脏 KV 推理导致**。 |
| `15:27:36–37` | D `DP2_TP0` / `DP3_TP0` | `transfer_engine_py.cpp:1200] Sync batch data transfer timeout after 30029ms` + `multi_transport.cpp:198] still busy; cleanup has been deferred` + `ret=-1` | `ret=-1` 就是 30 秒硬超时触发了 `deferred cleanup`，多集中在 `TP0`。 |
| `15:28:24` | D `Worker_DP7_TP0` | `Segmentation fault` at `mooncake_hybrid_connector.py:633 -> 689 -> 819` (`batch_transfer_sync_read`) | 单卡进 C++ 段错误崩溃，同组 `DP7_TP1` 同一秒仍正常拉完 KV（`126ms`）。 |
| `15:28:26–44` | D `DP4/2_TP0` 与存活 Engine | 再次连续 30s 超时 + `deferred cleanup`；全部 8 引擎停在 `0.0 tok/s`，`15:28:45` `router:7100` `Connection refused` | D 节点全部引擎进入等待状态。 |
| `15:29:13–19` | D `DP7` / P `Engine 000` | D 仅 `EngineCore_DP7` + `APIServer(110)` 退出（`DP0~DP6` 未退出）；P 侧 `15:29:19` 仍正常（`1306.3 tok/s`，KV `11.1%`） | 其余 7 个 DP 没跟着退出、继续对 `/health` 返 200；此时 P 节点还未卡住。 |
| `15:29:26` | D `DP0/1/3/4/5/6` | `shm_broadcast.py:871 No available shared memory broadcast block found in 60 seconds` | 距崩溃恰好过去 60 秒。 |
| `15:30:19–15:37:42` | P 节点 + `router:7100` | P 近 7 分钟无 `INFO` 吞吐日志；`15:32:10–15:37:42` `utils.py:131` 报 `router:7100 Connection refused`（`Attempt 15/60 -> 50/60`）；`15:32:12` DP 探活 `"hi"` 超时 | 吞吐归 0 后 `vllm/v1/metrics/loggers.py:261-280` 自动隐藏 INFO；同期 `router:7100` 也出现连接拒绝，需排查。 |
| `15:32:29` | D `Worker_DP0_TP1` | `aclrtSynchronizeEvent error 507011` / `EE9999` / `notify wait timeout=204s` | 存活 NPU 卡在设备流上等已崩死卡满 204s。 |
| `15:36:24` / `15:37:02` / `15:37:39` | P 节点 | 批量 `Force freed expired request ... (480 seconds)` + `_bincount_kernel` 告警；`15:37:39` `Waiting: 93 reqs, Deferred: 5 reqs, NPU KV cache usage: 22.8%` | `+480s` 到期强释后恢复调度打出的无害编译提示；总 KV 仅 `22.8%`，说明不是 100% 写满，之后因探活失败重启。 |
| `15:38:39` | D 节点 | 重建拉起并打印 `Injected comm_resource_config.qos=1` | 若要排除 HIXL 解析 `qos=1` 副作用，可按 `#22334` 改为显式 opt-in。 |

**第二轮：晚间崩溃周期（`19:44–20:15` · P3/P1/P0 先被杀 → 49s 后 D0 `DP5` 段错误 → 20:15:16 被杀）**

| 时间 | 节点 / 进程 | 日志 / K8s 事件内容 | 对应说明 |
| --- | --- | --- | --- |
| `19:44:47` / `19:50:45` | `P3` → `P1`（K8s 事件） | `Killing Container vllm-prefill failed liveness probe, will be restarted` | 在 `D0` 仍正常服务期间，连续两个 P 节点先因探活失败被杀重启。 |
| **`20:08:43`** | **`P0`（K8s 事件）** | `Killing Container vllm-prefill failed liveness probe, will be restarted` | **`P0` 被杀重启**；需核对是否由重型 `/v1/chat/completions` 探活误杀。 |
| `~20:09:27` | `D0` (`utils.py:131`) | `router:7100 Connection refused`（`20:09:36` 已打印 `Attempt 4/60`，每次重试间隔 3s） | 崩溃前数秒 `router:7100` 已不可达，需查 `router-0` 同期状态。 |
| **`20:09:32.483` – `33.869`** | **`D0`（`DP5`）** | `faulthandler` 打印线程栈 + `!!!!!! Segfault encountered !!!!!!!`；前 1 秒 `TP0/TP1` 正常传输（`3.8ms`）、Engine 003/004/006 吞吐 `56–208 tok/s` | **距 `P0` 被杀恰好 `49 秒`**；高度吻合“D 正在向 `P0` 拉 KV → 撞上 30s 超时进 `deferred cleanup` → C++ 段错误”。 |
| `20:09:53` | `D0` 其余 7 引擎 | `Engine 000/001/002/004/005/006/007` 全跌到 `0.0 tok/s`；`/v1/models`、`/metrics` 仍返 `200 OK` | 与白天完全一致的单 DP 崩溃后其余 DP 假活状态。 |
| `20:10:09–10` | `D0` `EngineCore_DP5 (3193)` | `workers still running after SIGTERM; sending SIGKILL count=1`；仅 `DP5` + `APIServer(101)` 报 `EngineDeadError` 退出 | 确认崩溃的正是 `DP5` 内 1 个 Worker；`SIGKILL count=1` 说明同组另一半卡已被动退出或被强杀。 |
| `20:13:50` | `D0` `0_TP1_EP1 (pid=3843)` plog | `notify wait timeout=204s` → `event wait timeout=234s` → `ErrCode=107020` (`context is abort`) | 存活卡在设备流上等已死 `DP5` 卡满 HCCL `204s` 超时退出。 |
| `20:13:58` – `20:14:02` | `D0` `0_TP1_EP1` plog | `isSmmuFault=1` / `aivector error` / `MTE accesses an invalid GM address` → `IpcCloseMemoryByName` / `CloseHccpProcess` | 发生在 `context is abort` 后 8 秒、崩溃后 4.5 分钟的 IPC/HCCL 退出清理阶段，属已死进程释放显存带来的次生报错。 |
| **`20:15:16`** | **`D0`（K8s 事件）** | `Killing Container vllm-decode failed liveness probe, will be restarted` | 距段错误僵死 **5 分 44 秒**才被 K8s 杀掉重建。 |

**四项说明**：
1. **`_bincount_kernel` 告警无害**：Triton-Ascend 对采样惩罚核（`penalties.py` 内含原子加）关闭不安全 `AutoBlockify` 的常规提示；它与 `Force freed` 同毫秒打印，说明 P 刚抢回 KV 恢复调度，不是崩溃起因。
2. **P 节点静音时 KV 占比仅 `22.8%`**：`vllm/v1/metrics/loggers.py:261-280` 只看吞吐是否归 0（不看 `Waiting > 0`）就降级 `DEBUG` 隐藏日志；`15:37:39` 实际总 KV 只有 `22.8%`（带 `Deferred: 5`），且同期 `router:7100` 拒绝连接，并非显存 100% 满。
3. **DSpark `0%` 区分常态噪声与 `15:28:03`**：24h 共 `1,638` 条 `acceptance length: 1.00` 里绝大部分是单步 `Drafted: 5`，属短请求/探活常态；真正异常的是 **`15:28:03` 连续 24 步 `0/120`**，因 `mooncake_hybrid_connector.py:691-698` 吞掉 `ret=-1` 放行脏 KV 推理引起。
4. **晚间 `20:13:58` MTE / `isSmmuFault=1` 属退出次生报错**：该报错出现在 `DP5` 段错误 4 分半之后、`20:13:50` 存活卡触发 `context is abort` 退出清理之后（紧接 `IpcCloseMemoryByName` 与 `CloseHccpProcess` 失败），系已死亡端显存被回收导致的跨卡清理访问异常，不能倒推为首故障。

### 4.3 P 节点活锁根因全流程（`null_block` / `v0.32 swa_bounded_replay` / 精度）与社区单对照

#### 什么是空占位符（`null_block`），触发 → 活锁 → 修复全流程

- **什么是空占位符（`null_block`）**：滑窗层（`SlidingWindowManager`）的 `req_to_blocks` 是一个按 token 逻辑块位置对齐的数组（第 `i` 个元素对应第 `i` 个逻辑块）。当长前缀从外部加载或前缀逐步滑出窗口时，落在当前滑窗之前、不再需要参与注意力计算的位置不需要占用真物理显存，vLLM 就用一个全局唯一的哨兵对象 `null_block`（`block.is_null == True`，**占 `0` 字节 HBM**，释放时也不会归还物理块）把前面位置填齐，使数组形态变成 `[null, null, ..., null, 独占真块(ref_cnt == 1), 共享真块(ref_cnt > 1)]`。
- **为什么会活锁（Bug 流程）**：
  1. 请求携带长外部前缀（如 `118k` tokens 中 `74k` 由外部加载），`req_to_blocks` 被填入大量 `null_block` 哨兵（例：`len(req_to_blocks) = 585`，远超滑窗准入上限 `admission_cap`）。
  2. 旧代码 `get_num_blocks_to_allocate(apply_admission_cap=True)` 直接拿 `admission_cap - len(req_to_blocks)` 算剩余块需求，把几百个 **0 字节 `null_block` 和不可回收共享块（`ref_cnt > 1`）** 错当成已持有真显存全部扣掉，算得该滑窗组还需要 **`0` 块**。
  3. 调度器误以为该请求已预留够显存，放心把池中真实空闲物理块全部分配给后续进来的请求（甚至在较低整体 KV 占比如 `22.8%` 时耗尽滑窗可用块/触发准入错配）。
  4. 排在队列第 1 位的请求外部加载完准备真正计算下一个 chunk 时，调用真实分配 `allocate_slots`（不截断上限）发现需要上千块、池里拿不到真物理块而分配失败，按 FCFS 队头原则直接 `break` 停止本轮调度。
  5. 后面所有请求既跨不过队头，也没人能跑起来释放显存，整个 DP 域进入 **`Running: 0, Waiting: N, Deferred: >0`、无任何报错日志** 的永久活锁，直到 K8s 健康探针超时把整个 P Pod 杀掉（进而 49s 后拖崩正在向它拉 KV 的 D 节点）。
- **修复流程（`vllm-ascend#21107` / `#22499` / `vllm-0.32.0-22499-kv-admission.patch`）**：
  1. 对已有 `req_to_blocks` 的请求：**从尾到头逆序扫描 `req_to_blocks`，只要遇到 `block.is_null` 立即 `break` 停下**（跳过前面所有空占位），并且只统计独占可回收块（`block.ref_cnt == 1`，因为共享块释放只是引用减一，不立刻返还池子），精确计算 `remaining_admission_blocks = max(0, admission_cap - num_recyclable_blocks)`。
  2. 对首次准入且有外部跳过的请求（`req_to_blocks` 为空）：先算出跳过的前缀块数 `num_skipped_blocks`，按 `min(num_required_blocks, num_skipped_blocks + admission_cap)` 计算需要真实预留的物理块数，不再让后续请求抢光队头后续要用的块。
- **`v0.32` 实证 `DSv4.1 + swa_bounded_replay` 仍需打 `#22499`**：
  - 上游 `vllm@v0.32.0`（`vllm/models/deepseek_v41/attention.py:537-547`）会在 `PCP > 1` 时关闭 `swa_bounded_replay`；但 **`vllm-ascend@releases/v0.32.0rc` 替换了注意力层与 KV 接口**（`vllm_ascend/core/kv_cache_interface.py`：`PCP > 1` **不禁用** `swa_bounded_replay`，仅 `vllm_ascend/platform.py:1584-1609` 中的 4 个自定义调度器 `recompute_scheduler_enable`、`dyntra_lb_config`、`profiling_chunk_config`、`enable_balance_scheduling` 会自动将其降级关闭）。
  - **关键点在于**：即便在 `v0.32` 上 `DSv4.1 + swa_bounded_replay=True` 真实开启，`swa_bounded_replay` 也只是把滑窗层移出前缀缓存（`prefix_cacheable=False`，消除了 `ref_cnt > 1` 共享块），底层仍然走 `SlidingWindowManager`、受 `max_admission_blocks_per_request` 管控，并在 `replay_start` 之前全部填充 **`null_block`**。不打 `#22499` 仍然会撞中上面的 `null_block` 扣减过头活锁。
- **不会引入 DSv4 精度问题（机理 + A5 PD 实测）**：
  - `#22499` 仅改动调度器准入阶段预留物理块数量的计算公式，完全不触碰任何前向计算、Attention 核、KV 内容读写或采样逻辑。
  - 官方 PR `#22499` 在 A5 PD 环境 joint 实测中：GPQA 初始命中率基线与补丁均为 **`177/198`**（补测流错误后 `180/198` vs `178/198`，配对 McNemar `p=0.8238` 无统计学差异），128k/1k 负载下 DSpark 接收率与平均接收长度稳定（`87.02% -> 85.97%`，`5.35 -> 5.30`），全部 `700/700` 与 `640/640` 请求 0 失败。

| 层级 | 匹配度 / 双仓状态 | 对应社区 PR / Issue | 与本次 P/D 问题的对应关系 |
| --- | --- | --- | --- |
| **P 部分 DP 静默卡死（滑窗 + 异步加载活锁）** | **1:1 定音（`#21107` / `#22499` 已合）** | `vllm#66724`（`OPEN`）<br>`vllm-ascend#21107`（`main` MERGED `11-16`）<br>`vllm-ascend#22499`（`0.32rc` MERGED `11-20`）<br>`vllm#66725` / `#70256` / `#66379` / `#69841`（`OPEN`） | 与上传 `vllm-0.32.0-22499-kv-admission.patch` 逻辑逐行等价；修复把 `null_block` 和 `ref_cnt > 1` 块当真显存扣减引起的 `Running: 0` 永久活锁；高并发共享前缀场景另可关注上游 `vllm#66379`（parked load 预留）与 `#69841`（共享前缀滑窗预留）。 |
| **UCM 异步加载部分 DP 域无输出卡死** | **`ucm 0.10.0` 已基本排除** | `UCM#1792`（同款 `DSV4.1+PD+UCM`）、`UCM#1746`、`PR#1726` | 同样表现为部分 DP 无报错堆在 `waiting`；`ucm 0.10.0` 已合 `PR#1726` 修复且现网死前无 UCM 报错，可排除 UCM 熔断死等（`UCM#1792` 评论区亦指出 `load async` 实际撞的是 `vllm#66724` / `#22499`）。 |
| **P 侧 KV Pool `batch_put` 阻塞 30 分钟** | **次级参考（A3 场景）** | `vllm-ascend#24616` | Atlas A3 + PD + `MultiConnector` + `use_layerwise: false` 下，首次池化写入可能在 `KVCacheSendingThread` 阻塞 ~30 分钟拖死 P 调度器。 |
| **`HixlBatchGet` `NOTIFY_WAIT` 卡死（复现 1）** | **高相关性（待 A3 实测）** | `vllm-ascend#21821` 复现 1 / `cann/hixl#1027` | 与 RoCE 无关：单进程累计跨卡传输约 13 万次后在任务号近 `2048` 整数倍处触发 `NOTIFY_WAIT` 超时卡死；设置 **`ASCEND_THREAD_POOL_SIZE=1`** 后实测 180 万次跨卡传输 0 超时、0 重试。 |
| **A2 NPU RoCE PFC 错配（复现 2 结案）** | **不适用 A3 同超节点** | `vllm-ascend#21821`（`12-09` 评论） | 该评论针对 **A2 走 NPU 板载 RoCE 网卡**的 SL 4 vs PFC 5 冲突；**A3 同超节点内走 HCCS/UB、无 NPU RoCE**，仅在 P-D 跨超节点走 Host 网卡 `roce:host` 时才需查 Host 网卡。 |
| **默认注入 `qos=1` 清理** | **按需排查（可灰度去掉）** | `vllm-ascend#22229`、`#22334`（`11-30` 已合入 `main`） | 当前镜像仍触发 `Injected comm_resource_config.qos=1`；A3 无 NPU RoCE PFC，但按 `#22334` 改为显式 opt-in 可排除 HIXL 解析 `qos=1` 对 UB/HCCS 的意外干扰。 |
| **`deferred cleanup` + `line 819` 段错误** | **已定位点位，待 C++ 栈** | `kvcache-ai/Mooncake#5881`（`12-02` 已合入 `deferredCleanupLoop` UAF 修复）；`Mooncake#6110`（open） | 当前 `0.3.14.post1`（`11-23` 发布）缺 12 月修复；晚间现象显示对端 `P0` 被杀同样会令 D 在 `49s` 后进该段错误，需核对 `20:08:40–20:09:32` 上文。 |
| **P 活锁被杀 + D 单 DP 退出假活** | **因果闭环成立** | `#22499` 治本 P 侧 + D 侧生命周期止血 | P 部分 DP 踩 `#22499` 活锁被探针杀掉 → 49s 后 D 拉 KV 超时进 `deferred cleanup` 段错误 → D 假活 5–10 分钟再拖更多 P。 |

### 4.4 止血措施与根因排查（先查 P 活锁与止血，再清 A3 30s 超时）

- **治本（1 分钟先用 `py-spy` 和补丁核查定界 P 卡死，再定界 D 侧 30s 超时）**：
  1. 查 P 容器是否已含 `/vllm-workspace/vllm-ascend/vllm_ascend/patch/platform/patch_kv_cache_admission.py`（`#22499`）并核对 UCM `use_layerwise` / `use_request_async_load`；下次 P 某 3 个 DP 卡住时跑 `py-spy dump --pid <EngineCore_pid>`，直接区分 `vllm#66724`（`schedule`/`allocate_slots`）与 `UCM#1746/#1792`（`Buffer::Get`）。
  2. 看 **`D0` `20:08:40–20:09:32.482`** 段错误前对端 IP 是否为 `20:08:43` 被杀的 `P0`；10 秒确认同超节点走 HCCS/UB 后测 **`ASCEND_THREAD_POOL_SIZE=1`**（`cann/hixl#1027`），捞故障窗 plog 与 `line 819` coredump 评估升级 Mooncake（`#5881`）。
- **止血（立刻可上线，切断 P/D 双向互杀）**：
  1. **P 侧规避与探活调整**：确认 `#22499` / `vllm#66379` / `UCM PR#1726` 状态，测试切换 `use_layerwise: true` 或关 async load 避开 `Deferred` 活锁；把 `VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT` 从 `480s` 降到 **`30–60s`** + 查 `router:7100`。
  2. **D 侧单 DP 退出即重启整 Pod**：消灭“死 1 个 DP 后其余 7 个 DP 假活 `/health 200`”的 5–10 分钟黑洞。
  3. **修复 `mooncake_hybrid_connector.py:691-698` 吞错放行**：`ret=-1` 时不调用 `update_done_task_count`，避免拿着脏 KV 进 Decode 产生乱码、NaN 和 DSpark `0%` 接收率（对应社区未合入 PR **`vllm-ascend#20488`**，详见下文 [第五节](#五mooncake-kv-传输加载失败吞错致乱码nan-与-grammar-中止定位)）。

---

## 五、Mooncake KV 传输/加载失败吞错致乱码、NaN 与 Grammar 中止定位

> **涉及范围**：`v0.32.0rc1+` / `main`（截至 `2026-12-10` 最新提交 `b874e4cc` / `60995dfd`） ｜ **关联社区单**：`vllm-ascend#20488` · `#18823` · `#22790` · `#22791` · `#25498`  
> **一句话影响**：Mooncake KV 传输或加载失败被 Connector 吞错放行后，Decode 会拿着脏/未初始化或残缺的 KV 继续推理，导致普通请求**静默返回 HTTP 200 乱码**、开启结构化输出时因算出 **`NaN` 触发 grammar 校验报错中止**（且不会按调度策略正常失败或重算恢复）。  
> **当前是否解决**：**尚未在 `main` 解决（截至 `2026-12-10`）**。目前仅普通 PD `MooncakeConnectorV2` 已合入修复（`#18823`）；PD 分离 `MooncakeHybridConnector`（`#20488`）、KV Pool `AscendStoreConnector` 混合回退（`#22790/#22791`）及同步 `recompute` 失效（`#25498`）均仍为 `OPEN` 未合入状态。

### 5.1 双路径传导链与源码定位

现网报告“Mooncake 报错传输失败后 Decode 未停止、继续吐乱码直至产生 `NaN` 触发 grammar 检查中止”与 `#22790` 属于同一类 **“传输/加载失败未上报 Scheduler，继续消费未就绪 KV 块”** 缺陷，但按 Connector 架构分为两条具体路径：

1. **路径 A（最贴合 PD 传输失败吐乱码/NaN）：`MooncakeHybridConnector`（`main` `vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_hybrid_connector.py:737-750`）**
   - `_handle_request()` 在 `try:` 内调用 `_transfer_kv_cache()` / `_transfer_kv_cache_all_groups()`；当底层 Mooncake 传输返回 `ret=-1` 并抛出 `RuntimeError` 时，`except Exception:` 仅执行 `logger.exception(...)` 打印日志并吞掉异常。
   - 随后 `finally:` 块无条件调用 `self.task_tracker.update_done_task_count(request_id)`，且整个 Hybrid Connector 未通过 `get_transfer_results()` / `failed_recving` 向调度器上报失败。
   - Scheduler 误以为 KV 接收成功并将请求推进 Decode；Decode 读取未写满/已覆盖的脏 HBM 块进行 Attention 计算，输出乱码并逐步放大数值溢出成 `NaN`，最终在结构化输出场景触发 grammar 校验报错中止（与第四节 `15:28:03` 连续 24 步 DSpark `0/120` 完全同源）。
2. **路径 B（直接引用的 KV Pool 问题）：`AscendStoreConnector`（`vllm-ascend#22790`）**
   - 在混合架构（如 KDA/Mamba + Attention）+ DSpark 投机回退场景中，Prefix Cache 命中后被回退 1 个 block 时，新边界可能仅有 Attention KV 而缺少对应的 recurrent/KDA checkpoint，导致 Mooncake GET 返回 `error_codes=[-704]`。
   - `AscendStoreConnector` 失败分支仅打印 `Skip invalid-block fallback to avoid scheduler crash`，未调用 `_record_failed_request()`，Scheduler 仍按正常命中继续推理并向客户端返回 HTTP 200 乱码。

### 5.2 四类 Connector 修复状态对照（截至 `2026-12-10`）

| 路径 / Connector | 社区 Issue / PR | `main` 最新状态 | 现状核实细节 |
| --- | --- | --- | --- |
| **1. 普通 PD：`MooncakeConnectorV2`** | **`#18823`** | **已解决（`MERGED`）** | `2026-10-15` 已合入，HMA/多组场景通过 `KVConnectorTransferResults.failed_recving` 按请求上报失败，普通单组保留无效块回收。 |
| **2. PD 混合架构：`MooncakeHybridConnector`** | **`#20488`** | **未解决（`OPEN` · 有冲突）** | `main` 最新修改 `mooncake_hybrid_connector.py` 的提交 `b874e4cc`（`2026-12-09`）仍保留 `finally` 吞错放行；`#20488` 目前存在代码冲突且待合入。`2026-12-08` `@ttw0` 在 910B3 1P1D 上已补充对比实测：**修前故障请求 `4/4` 返回 HTTP 200 并输出 `512` 乱码 token，补丁后 `4/4` 返回 `HTTP 500` 且 `0` token**（健康对照请求均正常）。 |
| **3. KV Pool：`AscendStoreConnector` 混合边界** | **`#22790`** / **`#22791`** | **未解决（`OPEN`）** | `#22790` 仍 `OPEN`；修复 PR `#22791` 在 `2026-12-09` 收到维护者 `CHANGES_REQUESTED` 并存在合并冲突，尚未合入 `main`。 |
| **4. KV Pool：`AscendStoreConnector` 同步 `recompute`** | **`#25498`** | **未解决（`OPEN` · 暂无修复 PR）** | 默认 `"load_async": false` + `kv_load_failure_policy="recompute"` + MRV2 下，即使日志已打印 `Recovered from KV load failure`，遇到 `-800`/`-600` 报错后仍向客户端返回 HTTP 200 乱码。 |

### 5.3 止血与治本建议（区分“止住乱码/NaN”和“消除传输失败”）

1. **止血（切断脏 KV 放行，消除静默 HTTP 200 乱码与 `NaN`）**：
   - 若使用 PD 分离 **`MooncakeHybridConnector`**：向运行版本回合/合入 **`#20488`**（或先最小改掉 `mooncake_hybrid_connector.py` 在异常时继续调 `update_done_task_count` 并通过 `failed_recving` 上报），使失败请求按 `kv_load_failure_policy` 干净中止或重算，不再放行脏 KV 算出 `NaN`。
   - 若使用 KV Pool **`AscendStoreConnector`**：关注 **`#22791`** 合入进展；若遇到 `#25498` 同款同步加载 + `recompute` 吐乱码，评估临时改用 `kv_load_failure_policy=fail` 避免返回错误内容。
2. **治本（同步排查为什么先触发 Mooncake 传输失败）**：
   - 修完吞错只是将“输出乱码/`NaN`”转换为“请求返回 `500` 报错或触发重算”；必须同时捞一条首次报错日志分清前置触发源：若为 `ret=-1` / `timeout after 30000ms`，按 [第四节](#四deepseek-v4-flash-pd-分离频繁重启定位记录) 排查 HIXL 超时、P 端 `480s` 提前释放或对端被杀；若为 `error_codes=[-704]` / `-800` / `-600`，按 `#22790` / `#25498` 检查前缀边界检查点、存储客户端存活与 TP 键格式一致。


---

## 六、任务157 · DeepSeek-V4.1-Flash 输出中途中断且 `finish_reason="stop"` 排查与 A3 真机闭环

- **定性**：**是真问题**（已在 Atlas A3 真机实锤两类独立框架缺陷，非误报/非问题）；但当前尚未拿到现网原始坏例样本（现网样本回放待补），拿到 1 条样本查 `stop_reason` 即可一秒定责、按需单打。
- **一句话总结进展**：通过在 `vllm` 与 `vllm-ascend` 落盘免 C++ 重编的纯 Python 热补丁方案（核心「思考段停止词护栏 + PD 分离预填与传输修复」4 枚补丁仅 `5 文件 +167/-14`，叠加「孤立 DSML 闭合标签预防护栏与上游连接器停止词放行」全套共 `6 枚补丁 13 文件 +377/-29`——在 `<think>` 思考段内屏蔽客户端 `stop` 停止词匹配，并修复 `1P1D MooncakeHybrid` 压缩比误触发截断预填、截断期误采 EOS 跳过发 KV 及拉 KV 异常吞错），解决了 `DeepSeek-V4.1-Flash` 生成中途截断或空答却仍返回正常 `finish_reason="stop"` 的两类独立框架缺陷，在 Atlas A3 真机上达成思考段停止词误截断 `15/20 → 0/20`、16-die `1P1D` 空答早停 `40/100 → 0/100`、`1k/1k` 吞吐零劣化（`|Δ| ≤ 0.21%`）及 C-Eval 208 精度无损（`89.9% → 91.3%`），待现网补齐原始坏例样本回放即可闭环核销。
- **报障日期**：`2026-12-12 11:15 CST`（多名用户反馈输出到一半直接中断，返回正常 `finish_reason="stop"` 而非 `length`）
- **闭环状态（`2026-12-13`）**：已由总监管正式立项为 `Model_test` **`任务157`**（远端 `main @ be40dda4`），并在 **Atlas A3 真机（8-die 单机 + 16-die 1P1D）** 完成 Arm A（Stock） vs Arm B（6 枚纯 Python 热补丁全叠，0 C++ 重编）A/B 闭环验收 **`CLOSED / PASS`**；仅 `AC-05` 现网真实 Bad Case 回放因暂无样本如实保留 `PENDING_SAMPLE`。

### 6.1 双真根因定责与 5 分支排查树（`H1–H5`）

同一 `finish_reason="stop"` 表象下，A3 真机实锤复现并归零两类独立真 Bug（互不替代，分别归属 `vllm` 与 `vllm-ascend`）：

1. **`H1`（归属 `vllm` 上游，A3 8-die 实锤 `15/20 → 0/20`）**：`vllm/v1/engine/detokenizer.py:180-201` `check_stop_strings()` 不感知 `<think>...</think>` 思考段边界，调用方传入的 `stop` 串（如 `"\n\n"`）在思考段内被误命中并直接正常结束（`content` 为空或截半）。
   - 修复：`H1_vllm_52486_reasoning_stop_guard_all_versions_prod.patch`（源自 OPEN PR `vllm#52486`，本侧重写跨版本适配，支持 `VLLM_SUPPRESS_STOPS_IN_REASONING=0` 逃生开关，`v0.32.0 / v0.34.0 / main` 全兼容）。
2. **`H2`（归属 `vllm` 解析器护栏，A3 8-die 200 条 Agent + 20 条合法 Tool-Call `0` 泄露、`20/20` 无回归）**：覆盖社区 `12-11/12-12` 新报 `vllm-ascend#25597`（`~0.5%` 孤立 `</｜DSML｜...>` 闭合标签泄露并中止）与 `vllm#73872`。
   - 修复：`H2_vllm_73873_dsml_orphan_guard_v0.34_main_prod.patch`（源自 OPEN PR `vllm#73873`，检测到孤立 DSML 闭合标签转抛 `503 RetryableRequestError`，适用 `v0.34.0 / main`；`vllm#50753` 仅在 `upstream/` 留 `REF_ONLY`）。
3. **`H3`（归属 `vllm-ascend` PD 分离，A3 16-die 1P1D 实锤 `40/100 → 0/100`）**：DS-V4.1 PD 分离开启 Prefix Cache（`#22944`）、`compress_ratios` 误触发 P 侧 `N-1` 截断（`#20788`）、截断预填采中 EOS/stop 跳过发 KV（`#22680` / `vllm#63998`）及 D 侧 `MooncakeHybridConnector` 拉取失败吞异常放行脏 KV（`#20488`）。
   - 修复：强制 `--no-enable-prefix-caching` + 叠加 4 枚补丁（`vllm#63998` + `vllm-ascend#20488` + `#20788` + `#22680`，`v0.32.0rc1 / v0.34.0rc1 / main` 全套适配并通过堆叠与逆序回滚验证）。
4. **`H4 / H5`（对照排查分支）**：`H4` 为 W4A8/投机解码精度差异（`vllm-ascend#23548`）；`H5` 为 `/v1/responses`、`/v1/messages` 接口首 token 早吐 EOS 或缺 `min_tokens`（`vllm-ascend#20999`，上游 `#65459` / `#71191` 已补）。

### 6.2 Atlas A3 真机 A/B 验收实测数据（2026-12-13）

- **环境**：Atlas A3（8-die 单机 `TP8/EP8` + 16-die `1P1D` `MooncakeHybrid`），镜像 `quay.io/ascend/vllm-ascend:nightly-main-a3`（`vllm 0.34.0` / `vllm-ascend c063fa938`），权重 `<WEIGHTS_DIR>/DeepSeek-V4.1-Flash`（W4A8）。
- **`AC-157-A3-01`（`H1` 20 条长思考 `stop`）**：Stock 误截断 `15/20` → 6 补丁 **`0/20`**（`PASS`）。
- **`AC-157-A3-02`（`H2` 200 条长 Agent + 20 条合法 Tool-Call）**：两臂 DSML 泄露 `0`、合法 Tool `20/20`（`PASS`）。
- **`AC-157-A3-03`（`H3` 16-die 1P1D）**：Stock 空答早停 `40/100`、长度不符 `40` → 补丁臂空答 **`0/100`**、乱码 `0`、截断预填 `10/10`（`PASS`；注：`think_only=27` 系 `message.reasoning` 字段映射非截断；RDMA 未经 TCP `iptables DROP`，拉取失败显式上报按 `pull_worker.py:148` 源码登记，未做端到端注入）。
- **`AC-157-A3-04a`（规范 #14 `1k/1k × c=1/2/4/8` 3 seed 中位）**：
  - 吞吐（tok/s）：Stock `39.33 / 74.17 / 141.36 / 267.34` vs 6 补丁 `39.26 / 74.19 / 141.07 / 267.65`（**`|Δ| ≤ 0.21%`**）
  - TTFT（ms）：Stock `229.1 / 332.9 / 486.1 / 556.9` vs 6 补丁 `230.1 / 334.6 / 479.5 / 536.0`（`−3.75% ~ +0.50%`）
  - TPOT（ms）：Stock `25.23 / 26.64 / 27.83 / 29.38` vs 6 补丁 `25.26 / 26.65 / 27.90 / 29.34`（`≤ 0.26%`）
- **`AC-157-A3-04b`（自然停机 C-Eval）**：100 条抽样两轮分别为 `87/88` vs `85/86`（`−2.0 pp` 抽样翻转噪声，同臂复跑翻转 6–10 题）；扩至 **208 全量**为 Stock `187/208 (89.9%)` vs 6 补丁 **`190/208 (91.3%，+1.4 pp)`**、`0` 乱码（`PASS`）。
- **`AC-157-A3-05`（现网真实 Bad Case 回放）**：`PENDING_SAMPLE`（暂无样本，到样即插）。

### 6.3 剩余边界与排坑备忘

1. **字段名差异**：该树 parser 将思考文本写入 `message.reasoning` 而非 `message.reasoning_content`，探针勿误判为“空答”。
2. **乱码检测口径**：勿用 `0xE000–0xF8FF` 区间粗扫（易误报常用汉字），应采用 `unicodedata.category` 白名单。
3. **`MooncakeConnectorV2` (`pull_worker.py:150`) 多组 KV 盲区**：`can_report_invalid_block_ids = len(kv_cache_groups) == 1` 在异构多组 KV 下为 `False`；若现网走 `MooncakeConnectorV2` 仍需结合实日志再做专项处理。
