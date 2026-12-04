# vLLM-Ascend 问题复盘合集

> **包含专题**：PD 分离 P 节点 KV 滞留 480s / MC2 与 ALLTOALL 通信冲突 / PR #11641 GDN 宽窗口修复  
> **在线合集**：https://liuchenbing-2026.github.io/vllm-ascend-pd-task126-retrospective/  
> **整理日期**：2026-12-04（已完成脱敏核查）

---

## 总览

| 专题 | 涉及版本 / 分支 | 直接原因 | 当前结论与状态 |
| --- | --- | --- | --- |
| **1. PD 分离架构 P 节点 KV 滞留 480s** | `v0.30.0` / `v0.32.0rc1` / `main` | Proxy 发 P 改写 `max_tokens=1` 而发 D 透传原参数；`v0.30.0` 缺 `vllm#57035` 与 `vllm-ascend#20605`，D 报 400 拒收后吞掉释放回调，P 端等待 480s 超时强释放 | `v0.32.0rc1` 已解决（A2 实测 `Force freed expired = 0`）；Proxy 前置拦截分支 `fix/proxy-validate-max-tokens-before-prefill`（`35e422f13`）已通过 101 项 0-NPU 单测 |
| **2. MC2 / ALLTOALL 通信冲突与步点错位** | 跳过 DP allreduce 场景 | 健康探针绕过 P 直打 D 发送 `> 512 tokens` 请求，触发 15 卡进融合 MC2、1 卡进两段 ALLTOALL（共用同一 `self.ep_group` 相互等待导致永久阻塞） | 已验证 `allreduce + pad` 可从机理对齐（社区评估规范部署不触发，未合入主干）；已修改健康探针统一走 `/health`，当前运行正常 |
| **3. PR #11641：DSpark 宽投机窗口（>8 槽）下 GDN 乱码** | `releases/v0.32.0rc`（HEAD `34daea6001`） | `fla_npu` AscendC 核存在 8 槽上限，Dspark `K=7/8` 产生宽度 `> 8` 的 2-D `ssm_state_indices` 后核函数不报错早退，输出缓冲区保留未初始化内容 | PR #11641 已合入 `releases/v0.32.0rc`（`3 files +136/-19`），`> 8` 槽分流至 FLA Triton，Atlas A3 实测准确输出 `391` 且重编译为 `0` |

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
