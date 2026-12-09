# vLLM-Ascend 问题复盘合集

> **包含专题**：PD 分离 P 节点 KV 滞留 480s / MC2 与 ALLTOALL 通信冲突 / PR #11641 GDN 宽窗口修复 / DSv4 PD 频繁重启定位  
> **在线合集**：https://liuchenbing-2026.github.io/vllm-ascend-pd-task126-retrospective/  
> **整理日期**：2026-12-09（已完成脱敏核查）

---

## 总览

| 专题 | 涉及版本 / 分支 | 直接原因 | 当前结论与状态 |
| --- | --- | --- | --- |
| **1. PD 分离架构 P 节点 KV 滞留 480s** | `v0.30.0` / `v0.32.0rc1` / `main` | Proxy 发 P 改写 `max_tokens=1` 而发 D 透传原参数；`v0.30.0` 缺 `vllm#57035` 与 `vllm-ascend#20605`，D 报 400 拒收后吞掉释放回调，P 端等待 480s 超时强释放 | `v0.32.0rc1` 已解决（A2 实测 `Force freed expired = 0`）；Proxy 前置拦截分支 `fix/proxy-validate-max-tokens-before-prefill`（`35e422f13`）已通过 101 项 0-NPU 单测 |
| **2. MC2 / ALLTOALL 通信冲突与步点错位** | 跳过 DP allreduce 场景 | 健康探针绕过 P 直打 D 发送 `> 512 tokens` 请求，触发 15 卡进融合 MC2、1 卡进两段 ALLTOALL（共用同一 `self.ep_group` 相互等待导致永久阻塞） | 已验证 `allreduce + pad` 可从机理对齐（社区评估规范部署不触发，未合入主干）；已修改健康探针统一走 `/health`，当前运行正常 |
| **3. PR #11641：DSpark 宽投机窗口（>8 槽）下 GDN 乱码** | `releases/v0.32.0rc`（HEAD `34daea6001`） | `fla_npu` AscendC 核存在 8 槽上限，Dspark `K=7/8` 产生宽度 `> 8` 的 2-D `ssm_state_indices` 后核函数不报错早退，输出缓冲区保留未初始化内容 | PR #11641 已合入 `releases/v0.32.0rc`（`3 files +136/-19`），`> 8` 槽分流至 FLA Triton，Atlas A3 实测准确输出 `391` 且重编译为 `0` |
| **4. DSv4 PD 频繁重启定位：Mooncake 30s 超时 -> line 819 Segfault -> P 480s 雪崩** | `v0.32.0rc2.dev0`（`g24407f4f4`）+ `mooncake-transfer-engine-npu 0.3.14.post1` | 默认注入 `comm_resource_config.qos=1` 与交换机 RoCE/PFC 队列冲突致 D 节点 `TP0` 频发 30s 超时与 `deferred cleanup`，随后在 `mooncake_hybrid_connector.py:819` 触发 C++ Segfault 崩死单 DP；其余 7 DP 僵尸 10 分钟反向把 P 锁满 480s 重启 | 命中已知问题 `vllm-ascend#22229`/`#22334`（去默认 `qos=1`）与 `#21821`（PFC/SL 一致性）；建议合入 `#22334` + 调小 P 侧 `480s` 超时 + D 侧单 DP 退出联动重启 + 抓取 coredump |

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

## 四、DeepSeek-V4-Flash PD 分离频繁重启定位复盘

> **涉及组件版本**：`vllm 0.32.0` ｜ `vllm-ascend 0.32.0rc2.dev0+g24407f4f4` ｜ `mooncake-transfer-engine-npu 0.3.14.post1` ｜ `memfabric_hybrid 1.3.0`  
> **核心结论**：并非 P 节点算子阻塞，而是 **D 节点率先触发 30s KV 拉取超时与 `mooncake_hybrid_connector.py:819` 段错误崩死单 DP**；在其余 7 个 DP 未联动退出、`/health` 仍返 `200 OK` 的 10 分钟僵尸期内，**P 节点经 `VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT = 480s` 延迟释放与同期 `router:7100` 失联影响积压 93 条请求并探活重启**。目前头号强嫌疑为隐式注入 `qos=1` 与交换机 RoCE/PFC 队列冲突（`vllm-ascend#22229`/`#22334` 与 `#21821`），尚待现场核验。

### 一句话进展（分条速览）

- **第一现场在 D 节点**：HIXL 底层在 `TP0` 频发 **30s KV 拉取超时（`deferred cleanup`）**，随后于 `mooncake_hybrid_connector.py:819` 触发 **C++ 段错误崩死单 DP**；
- **伴生与放大链**：`15:28:03` 伴生连续 24 步 `0/120` DSpark 零接收脏 KV 实锤（全天 `Drafted: 5` 的 0% 接收率已排除为常态噪声）；其余 7 个 DP 僵尸 ~10 分钟至 HCCL `204s` 超时退出，反向经 `480s` 延迟释放与同期 `router:7100` 失联拖死 P 节点，并触发无害 `_bincount_kernel` 告警与探活重启；
- **当前头号强嫌疑**：镜像默认注入 `comm_resource_config.qos=1` 与交换机 RoCE/PFC 队列冲突（命中社区 `vllm-ascend#22229` / `#22334` 与 `#21821`，尚待现场核验）；
- **下一步动作**：立即核查 `TP0`/`TP1` 网卡 PFC 丢包并灰度去默认 `qos=1`、补捞 `15:26:30–15:28:30` 故障卡（`DP2/3/7_TP0`）plog 与 coredump、核查 `router:7100` 失联原因，并先调小 P 侧 `480s` 超时与补齐 D 侧单 DP 退出联动重启止血。

### 4.0 下一步排查思路与现场指导

1. **5 分钟定音 `qos=1` / RoCE PFC 强嫌疑（实锤或排除二选一）**：
   - 现场执行 `hccn_tool -i <id> -pfc -g` / `-dscp_to_tc -g` / `-stat -g`，对比 **`TP0` 与 `TP1` 对应网卡** PFC 队列映射、错包/丢包与 pause 计数，并核对交换机侧 RoCE PFC 队列号；同时合入 `vllm-ascend#22334` 灰度去掉默认 `comm_resource_config.qos=1` 注入验证一轮。
   - **判断标准**：若查出 PFC 错配丢包或关闭 `qos=1` 后 30s 超时归零，即**实锤**（按 `#21821` 对齐队列 + `#22334` 闭环）；若网卡 `0` 丢包且关闭 `qos=1` 后 `TP0` 照样 30s 超时，即**排除 QoS**，立刻转第 2 步深挖 `TP0` 对应 P 端或 Mooncake/HIXL 自身逻辑。
2. **捞对时间窗与进程号的底层证据（plog + coredump）**：
   - 补捞 **`15:26:30–15:28:30` 故障卡（`DP2_TP0 pid=3552`、`DP3_TP0 pid=3554`、`DP7_TP0`）的 HIXL plog**（已阅 plog 为上午 `11:10–11:51` 存活卡 `EP0`，不是这批卡），确认 `15:27:06` 之前的卡死起点与对端 P session 是否发生过断链/重启。
   - 在 D 节点开启 `ulimit -c unlimited`，抓取 `mooncake_hybrid_connector.py:819` 触发时的 **C++ coredump（`gdb bt`）**，核实是否落在 `deferredCleanupLoop` 或对端失效内存读取，并评估升级 `mooncake-transfer-engine-npu` 带入 12 月修复（如 `#5881`）。
3. **补查 `router:7100` 失联与 P 节点 `22.8%` 积压**：
   - 拉取 `15:28:45–15:37:42` `router` Pod（`7100` 端口）日志，确认为何 P/D 两侧同期持续报 `Connection refused`（`Attempt 15/60 -> 50/60`）；核查 P 节点 `Waiting: 93 / Deferred: 5`（总 KV 仅 `22.8%`）是 Hybrid 某个子池被 `480s` 滞留写满还是 UCM 加载阻塞。
4. **并行立刻止血（先防再次雪崩重启）**：
   - **P 节点**：将 `VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT` 从默认 `480s` 下调至 **`30–60s`**；
   - **D 节点**：改用引擎级探活，任意单 DP `EngineCore`/`APIServer` 退出立即摘流重启整 Pod；排查 `mooncake_hybrid_connector.py:691-698` 捕获 `ret=-1` 后不再调用 `update_done_task_count` 放行脏 KV 推理。

### 4.1 四级多米诺雪崩链路（P/D 双侧全咬合）

1. **第一扳机（头号强嫌疑 · 待现场核验：`qos=1` / RoCE PFC 冲突或 `TP0` 链路异常 -> 30s 超时）**：启动日志确认生效了 `Injected comm_resource_config.qos=1`；D 节点 `TP0`（`DP2/3/4_TP0`）高频出现 `Sync batch data transfer timeout after ~30s`，触发 `multi_transport.cpp:198` 的 `Batch ... is still busy; cleanup has been deferred` 并返回 `ret=-1`。（为何高度集中在 `TP0`，待核查网卡 `hccn_tool` PFC/丢包与去默认 `qos=1` 灰度后拍板。）
2. **第二级崩溃（D 节点单 DP 段错误崩死）**：`15:27:36` 超时波发生 47 秒后，`15:28:24` `Worker_DP7_TP0_EP14` 在 `mooncake_hybrid_connector.py:819`（`batch_transfer_sync_read`）进入底层 C++ 触发 `Fatal Python error: Segmentation fault`（与同日上午 `10:35:55` 崩溃命中完全同一行）。
3. **第三级放大（单 DP 退出，7 DP 僵尸 ~10 分钟）**：`15:29:13` 仅 `EngineCore_DP7` 与 `APIServer(pid=110)` 退出；`DP0~DP6` 全部存活未退出，APIServer 继续对 `/health` 和 `/metrics` 返回 `200 OK`，8 个引擎全部锁死在 `0.0 tokens/s`，`15:29:26`（崩后 +60s）刷屏 `shm_broadcast.py:871`，`15:32:29` 触发 NPU HCCL 超时 `507011`（`timeout=204s`），直到 `15:38:39` 才重建拉起。
4. **第四级雪崩（P 节点积压与主动重启）**：P 节点于 `15:29:19` 吞吐仍正常（`1306.3 tok/s`，总 KV 占用 `11.1%`）；D 僵尸期间 P 节点将未拉走的 KV 块挂入 `delayed_free_requests` 硬锁 `480s`，叠加同期 `15:32:10–15:37:42` `router:7100` 持续报 `Connection refused`（`Attempt 15/60 -> 50/60`），到 `15:37:39` 聚合 KV 占用虽为 `22.8%`（仍存在 Hybrid 子池锁定或 `Deferred: 5 reqs` 阻塞可能），却已有 `Running: 0, Waiting: 93 reqs` 长期吞吐归 `0` 被 `loggers.py` 静音；期间 `15:32:12` DP 探活 `"hi"` 请求超时，在精确满 **`480s`（`15:28:24 -> 15:36:24`、`15:29:02 -> 15:37:02`）** 首批强制释放恢复调度并触发重启。

### 4.2 双侧时间线精确对齐与干扰项澄清

| 时间 | 节点 / 进程 | 实测日志现象 | 源码机理对应与定性 |
| --- | --- | --- | --- |
| `10:35:55` | D 节点 Worker | `Fatal Python error: Segmentation fault` at `mooncake_hybrid_connector.py:819`；随后 8 引擎 `0.0 tok/s` 但 `/health` `200 OK` | 上午首发同类崩溃，与下午 `15:28:24` 命中完全同一调用栈。 |
| `11:10–11:51` | D `0_TP0_EP0 (pid=3568)` plog | `hixl_client.cc:409 HixlClient CheckAlive send heartbeat failed, errno=32 Broken pipe`；`11:51:47` `notify wait timeout=204s`（`stream_id:50/90`）-> `event wait timeout=234s` -> `ErrCode=107020` | 实锤底层走 HIXL；对端 P 重启后旧连接报 `Broken pipe`，`11:51` 为上午存活卡在 HCCL 死等兄弟卡满 `204s` 的退出栈（与下午 `15:32:29` 同源）。 |
| `15:27:06` | D 节点 Worker | `Mooncake transfer failed ... ret=-1` | 下午新一轮可见首报（按 30s 超时倒推，约 `15:26:36` 底层即开始阻塞）。 |
| `15:27:23` & `15:28:03` | D `APIServer(99)` | `15:27:23` `Accepted: 0 / Drafted: 9`；**`15:28:03.811` `Accepted: 0 / Drafted: 120 tokens (12.00 tok/s)`, `Per-position: 0.000 x 5`, `Avg Draft acceptance rate: 0.0%`**（全天 24h 另见 `1,638` 条单步 `Drafted: 5`） | 全天多数 `Drafted: 5, Accepted: 0` 属单步短请求/探活常态噪声；**`15:28:03` 连续 24 步（120 token）零接收则是 `ret=-1` 吞错（`mooncake_hybrid_connector.py:691-698`）放行脏 KV 推理的真实实锤**。 |
| `15:27:36–37` | D `DP2_TP0` / `DP3_TP0` | `transfer_engine_py.cpp:1200] Sync batch data transfer timeout after 30029ms` + `multi_transport.cpp:198] still busy; cleanup has been deferred` + `ret=-1` | `ret=-1` 实为 30 秒硬超时触发 `deferred cleanup`；异常清一色集中在 `TP0`。 |
| `15:28:24` | D `Worker_DP7_TP0` | `Segmentation fault` at `mooncake_hybrid_connector.py:633 -> 689 -> 819` (`batch_transfer_sync_read`) | **第一张骨牌**：单 Worker 崩死，同组 `DP7_TP1` 当秒仍正常完成 KV 拉取（`126ms`）。 |
| `15:28:26–44` | D `DP4/2_TP0` 与存活 Engine | 再次爆发 30s 超时 + `deferred cleanup`；全部 8 引擎锁死 `0.0 tok/s`，`15:28:45` `router:7100` `Connection refused` | D 节点进入通信阻塞锁死态。 |
| `15:29:13–19` | D `DP7` / P `Engine 000` | D 侧仅 `EngineCore_DP7` + `APIServer(110)` 退出（`DP0~DP6` 未退出）；P 侧 `15:29:19` 仍正常（`1306.3 tok/s`，KV `11.1%`） | 多 DP 进程故障孤岛形成；此时 P 节点尚未阻塞。 |
| `15:29:26` | D `DP0/1/3/4/5/6` | `shm_broadcast.py:871 No available shared memory broadcast block found in 60 seconds` | 距崩死正好 +60 秒。 |
| `15:30:19–15:37:42` | P 节点 + `router:7100` | P 近 7 分钟无 `INFO` 吞吐日志；`15:32:10–15:37:42` `utils.py:131` 报 `router:7100 Connection refused`（`Attempt 15/60 -> 50/60`）；`15:32:12` DP 探活 `"hi"` 超时 | 吞吐归 0 后 `vllm/v1/metrics/loggers.py:261-280` 降级 `DEBUG` 造成假静音；同时需核查同期 `router:7100` 失联状态。 |
| `15:32:29` | D `Worker_DP0_TP1` | `aclrtSynchronizeEvent error 507011` / `EE9999` / `notify wait timeout=204s` | 存活卡在 NPU 上死等已崩卡满 204s。 |
| `15:36:24` / `15:37:02` / `15:37:39` | P 节点 | 批量 `Force freed expired request ... (480 seconds)` + `_bincount_kernel` 告警；`15:37:39` `Waiting: 93 reqs, Deferred: 5 reqs, NPU KV cache usage: 22.8%` | **`15:28:24 + 480s = 15:36:24` 精确咬合**；总 KV 占比仅 `22.8%` 说明并非整池 100% 写满，而指向 Hybrid 子池滞留、`Deferred: 5` 阻塞或 `router:7100` 异常，于 `15:37` 探活重启。 |
| `15:38:39` | D 节点 | 重建拉起并打印 `Injected comm_resource_config.qos=1` | 若不关闭默认 `qos=1` 与修复 PFC/链路，重启后仍有复发风险。 |

**三项已排除/修正的干扰与伴生现象**：
1. **`_bincount_kernel` 告警完全无害**：Triton-Ascend 对采样惩罚核（`penalties.py` 使用原子加法）自动禁用不安全 `AutoBlockify` 的编译器正常提示；与 `Force freed` 同毫秒刷出，恰恰说明 P 刚抢回 KV 恢复调度。
2. **P 节点 7 分钟无吞吐日志不是 100% KV 满载或自身算子死锁**：`vllm/v1/metrics/loggers.py` 在 `Waiting > 0` 且吞吐归 0 时会降级 `DEBUG` 隐藏日志；且 `15:37:39` 实测总 KV 占比仅 `22.8%`（伴有 `Deferred: 5 reqs` 与 `router:7100` `Connection refused`），并非全卡显存写满 100%。
3. **D 节点 DSpark 0% 接收率区分（24h 噪声 vs `15:28:03` 真实异常）**：24 小时共 `1,638` 条 `acceptance length: 1.00` 中绝大多数是单步 `Drafted: 5, Accepted: 0`（短请求/探活在空闲 DP 的常态）；真正受 Mooncake `ret=-1` 吞错（`mooncake_hybrid_connector.py:691-698` 未置失败态、照常 `update_done_task_count` 放行脏 KV 推理）波及的实锤是 **`15:28:03` 连续 24 步 `Accepted: 0 / Drafted: 120 tokens`**。

### 4.3 社区已知问题映射与定位状态矩阵

| 层级 | 状态 | 对应社区 PR / Issue | 核心证据与结论 |
| --- | --- | --- | --- |
| **30s KV 超时（`qos=1` / PFC 冲突）** | **已知问题命中** | `vllm-ascend#22229`、`#22334`（已于 `11-30` 合入 `main`）；`vllm-ascend#21821`（`12-09` 结案） | 当前镜像触发了 `Injected comm_resource_config.qos=1`；社区 PR `#22334` 明确指出隐式注入 `qos=1` 会与交换机配置冲突造成传输 hang/超时并改为 opt-in。`#21821` 同为 DSv4.1-Flash PD 分离因网卡/交换机 RoCE PFC/SL 不一致引发 30s+ 超时与 `Force freed`，对齐后恢复。 |
| **`deferred cleanup` + `line 819` Segfault** | **待 coredump 实锤底层位置** | `kvcache-ai/Mooncake#5881`（`12-02` 合入 `deferredCleanupLoop` UAF 修复）；`Mooncake#6110`（open） | 当前 `0.3.14.post1`（`11-23` 发布）缺 12 月修复；且 `mooncake_hybrid_connector.py:691-705` 在 30s 超时返回 `-1`、底层 `still busy` 仍在飞时，`finally` 仍立即通知 P 释放远端 KV，存在并发踩内存窗口。 |
| **单 DP 退出与 P 480s 雪崩** | **已 100% 闭环** | 运维/配置层面闭环 | 单 DP 退出未联动整 Pod 重启 + P 默认 `480s` 锁定放大为级联重启。 |

### 4.4 止血与根治动作（按优先级排序）

1. **优先核验并解除第一扳机（最高优）**：用 `hccn_tool` 核对 `TP0`/`TP1` 网卡 PFC/SL 配置及丢包计数（对照 `#21821`），同时合入 `vllm-ascend#22334` 灰度取消默认 `comm_resource_config.qos=1` 注入，验证 `TP0` 30s 超时是否直接归零。
2. **立即切断雪崩链（必做止血）**：
   - **P 节点**：将 `VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT` 从默认 `480` 下调至 **`30~60` 秒**，并同步核查 `15:32–15:37` `router:7100` `Connection refused` 的原因。
   - **D 节点**：改用引擎级探活/进程组联动退出，任意单 DP `EngineCore`/`APIServer` 退出即摘流重启整 Pod；修复 `ret=-1` 吞错放行脏 KV 逻辑。
3. **补齐最后 5% 底层定责**：补捞 **`15:26:30–15:28:30` 故障卡（`DP2/3/7_TP0`）的 HIXL plog** 与 `line 819` 的 **C++ coredump（`gdb bt`）**（此前所看 plog 为上午 `11:10–11:51` 存活卡 `EP0` 日志），并评估升级 `mooncake-transfer-engine-npu` 引入 12 月 `deferred cleanup` 内存安全修复。
