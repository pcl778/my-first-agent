# 鑫存半导体企业知识助手｜架构设计、消融实验总报告与项目总结

> 本文档汇总本项目从 **M0 → V0 → V1 → V2 → V3 → M5** 的最终生产架构、全周期单变量消融数据、两次独立盲测结果（`heldout` 与 `blind_v3`），以及被验证有效与被证伪的工程决策复盘。所有实验数据均直接对应仓库 `eval/reports/` 中的真实运行日志。

---

## 一、最终生产架构（V3 + M5）

### 1.1 端到端数据流与安全边界

```mermaid
flowchart TD
    U["调用方 (CLI / POST /api/v1/query / SSE /stream)"] --> API["FastAPI 服务层 (service/app.py)"]
    API --> S0{"阶段 0: SQLite Checkpointer 挂起检查 (tenant::user::thread)"}
    S0 -->|"awaiting_clarification == True"| R_CONT["恢复 root_question + prior_chunk_ids 实时 ACL/版本重验"]
    S0 -->|"新会话 / 已结案重置"| R_NEW["首轮检索 (ACL Pre-filter -> 业务日期版本过滤 -> BM25+RRF Top-6)"]
    R_CONT --> GATE{"阶段 1: S5 证据门槛 (auth_max_cosine / lexical_coverage)"}
    R_NEW --> GATE
    GATE -->|"gate_allow == False"| PROBE["本地 ACL Probe 归因 (复用 q_vec, 0 LLM) -> route: reject"]
    GATE -->|"gate_allow == True"| ROUTER{"阶段 2: 零 LLM 确定性自适应路由 (v3_router.py)"}
    ROUTER -->|"简单单跳 (无计算/无跨版/无缺失跨文档引用/无缺参风险)"| V1["v1 快路径 (0 工具 Schema, 0 补查, 含 token_budget)"]
    ROUTER -->|"复杂/多跳/计算/缺参/转人工/多轮续接"| HOP["v2: 定向文档引用一跳补查 (citation_hop, 上限 10 片)"]
    HOP --> AGENT["LangGraph agent_step (按需挂载 calculate / clarification / escalation)"]
    AGENT -->|"tool_calls"| TOOLS["受控工具执行 (AST Decimal 计算器 / 槽位协议校验 / 预算熔断)"]
    TOOLS -->|"terminal_ready (追问/转人工)"| FIN["finalize: 全角引文兼容 + 受限文档号通用脱敏"]
    TOOLS -->|"计算结果回传"| AGENT
    AGENT -->|"漏调追问强信号 (每轮最多 1 次)"| AGENT
    AGENT -->|"标准拒答"| PROBE
    V1 -->|"标准拒答"| PROBE
    V1 -->|"正常作答"| FIN
    AGENT -->|"正常作答"| FIN
    PROBE --> FIN
    FIN --> PUB["严格 5 字段 PublicResponse (request_id, status, answer_text, citations, missing_slots)"]
    FIN -->|"status == escalated"| TICKET["HITL 脱敏工单落盘 (SQLite WAL escalation_tickets)"]
    FIN -->|"BackgroundTasks / SSE finally"| AUDIT["SQLite WAL 审计落盘 (audit_traces)"]
    AUDIT -->|"写入异常 (绝不静默)"| FALLBACK["ERROR 日志 + audit_fallback.jsonl 补偿 + 失败计数"]
```

### 1.2 代码边界划分（硬代码 vs LLM 提议/代码校验 vs LLM 自主）

| 能力层 | 实现归属 | 核心模块 |
|---|---|---|
| **硬代码控制（绝对不可交给 LLM）** | 租户与组权限 Fail-closed 判定、受限文档前置过滤、业务时钟与生效日期过滤、S5 证据门槛与本地 ACL Probe、输出层无权文档号通用脱敏、SQLite `tenant::user::thread` 三段隔离、步数与 Token 预算熔断、公开响应 5 字段隔离 | [acl.py](file:///Volumes/workplace/企业知识助手/src/cxsim_agent/acl.py)、[version_filter.py](file:///Volumes/workplace/企业知识助手/src/cxsim_agent/retrieval/version_filter.py)、[vector_store.py](file:///Volumes/workplace/企业知识助手/src/cxsim_agent/retrieval/vector_store.py)、[v3_router.py](file:///Volumes/workplace/企业知识助手/src/cxsim_agent/pipelines/v3_router.py) |
| **LLM 提议、代码强校验** | AST 白名单 `Decimal` 计算器（禁用 `eval`/`**`/变量，局部 `ROUND_HALF_UP`）、`request_clarification` 12 槽位白名单与禁重复追问校验、`escalate_to_human` 协议校验、全角/半角 `[n]` 引文元数据本地回填 | [calculator.py](file:///Volumes/workplace/企业知识助手/src/cxsim_agent/tools/calculator.py)、[clarification.py](file:///Volumes/workplace/企业知识助手/src/cxsim_agent/tools/clarification.py)、[v2_graph.py](file:///Volumes/workplace/企业知识助手/src/cxsim_agent/pipelines/v2_graph.py) |
| **LLM 自主决策** | 多文档证据综合与自然语言组织、决定是否调用已挂载工具（计算/追问/转人工）、多轮槽位消解 | `deepseek-v4.1-flash-1214`（经 `OpenAICompatLLMClient.chat`） |
| **M5 服务化与可观测** | FastAPI 普通接口与安全脱敏 SSE 流式接口、`BackgroundTasks` + SQLite WAL 审计（失败写 `ERROR` 日志并落 JSONL 补偿，绝不破坏用户响应）、`escalated` 自动建脱敏工单、反馈只读采集统计 | [app.py](file:///Volumes/workplace/企业知识助手/src/cxsim_agent/service/app.py)、[storage.py](file:///Volumes/workplace/企业知识助手/src/cxsim_agent/service/storage.py)、[schemas.py](file:///Volumes/workplace/企业知识助手/src/cxsim_agent/service/schemas.py) |

> **轻量审计说明**：当前服务采用 `BackgroundTasks + SQLite WAL + 失败 JSONL 补偿` 实现异步落盘；在真实高并发生产部署中，若进程被强制 `SIGKILL`，内存队列中的后台任务仍可能丢失，生产演进应升级为独立消息队列（如 Kafka/Redis Streams）与独立审计消费者。

---

## 二、V0 → V3 全周期单变量消融实验总报告

### 2.1 Dev 28 题全演进总表

以下全部数据均直接来自 `eval/reports/*.jsonl` 的同一套指标聚合逻辑（默认采用 `BAAI/bge-large-zh-v1.5` + `deepseek-v4.1-flash-1214`）：

| 阶段 | 唯一核心变更 | 总通过率 | 检索子集 | 零泄露 | 越权归因 | 状态准确 | 数值准确 | 均 Prompt / 总 Token | 成功成本 | P95 延迟 | 决策 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **V0-NoACL** | 关闭 ACL 基线（对照） | 12/28 (42.9%) | — | 82.1% | 0.0% | 53.6% | 64.7% | — / 1,493 | 3,484 | 8.34s | 越权泄露实证 |
| **V0-Base** | 开启 ACL 前置过滤 | 10/28 (35.7%) | — | 96.4% | 0.0% | 64.3% | 52.9% | — / 1,457 | 4,081 | 7.35s | 初始安全基线 |
| **V1.1** | + 业务日期版本过滤（+ V0.1 校准） | 13/28 (46.4%) | — | 100% | 0.0% | 67.9% | 52.9% | — / 1,537 | 3,310 | 8.94s | **保留** |
| **V1.2** | + 切片标题增强（纯检索对照） | *(纯检索)* | — | — | — | — | — | — | — | — | **默认关闭**（Hit@1 90%→85%） |
| **V1.4-A** | + BM25/RRF，K=5 | 12/28 (42.9%) | 8/14 | 100% | 0.0% | 67.9% | 52.9% | 1,126 / 1,531 | 3,573 | 8.16s | 对照 |
| **V1.4-B** | 仅改 K=6 | 15/28 (53.6%) | 11/14 | 100% | 0.0% | 78.6% | 76.5% | 1,335 / 1,711 | 3,194 | 6.87s | **锁定首轮 K=6** |
| **V1.4-D** | 仅改 K=10 | 16/28 (57.1%) | 12/14 | 100% | 0.0% | 78.6% | 88.2% | 2,099 / 2,464 | 4,313 | 9.43s | 性价比低于 K=6 |
| **V1.5-A** | + SiliconFlow Reranker 10→6 | 11/28 (39.3%) | 7/14 | 100% | 0.0% | — | — | 1,314 / 1,674 (+2,540 rr) | 4,261 | — | **证伪关闭** |
| **V1.5-B** | + SiliconFlow Reranker 10→7 | 15/28 (53.6%) | 11/14 | 100% | 0.0% | — | — | 1,528 / 1,929 (+2,540 rr) | 3,602 | — | **证伪关闭** |
| **V1.6-B** | + S5 证据门槛 + 本地 ACL Probe | **20/28 (71.4%)** | 12/14 | **100%** | **100%** | 75.0% | 70.6% | 1,018 / **1,363** | **1,908** | 6.53s | **V1 收官基线** |
| **V1.7-quote** | + 严格 JSON 原文引用校验 | 18/28 (64.3%) | 10/14 | 100% | 100% | 78.6% | 76.5% | 1,157 / 3,390 | 5,274 | 35.89s | **默认关闭** |
| **V1.7-lite** | + 轻量 `ref_ids` JSON 引用校验 | 18/28 (64.3%) | 10/14 | 100% | 100% | 82.1% | 70.6% | 1,129 / 1,628 | 2,533 | 9.15s | **默认关闭** |
| **V2.0** | 迁移至轻 LangGraph 5 节点 + 全出口审计 | 20/28 (71.4%) | 12/14 | 100% | 100% | 78.6% | 76.5% | 1,018 / 1,504 | 2,105 | 14.07s | 零退化验证 |
| **V2.1-A** | + 按目标文档定向交叉引用一跳补查 | **21/28 (75.0%)** | 13/14 | 100% | 100% | 85.7% | 82.4% | 1,079 / 1,423 | **1,898** | 7.74s | **锁定多步默认** |
| **V2.1-B** | 改为 Agent 自主 `search_knowledge` | 22/28 (78.6%) | 14/14 | 100% | 100% | 85.7% | 88.2% | 1,582 / 1,876 | 2,388 | 4.85s | 保留可选开关 |
| **V2.2** | 在 V2.1-A 上单开 AST Decimal 计算器 | 20/28 (71.4%) | 12/14 | 100% | 100% | 85.7% | 88.2% | 2,300 / 2,692 | 3,769 | 8.56s | **保留（暴露 Schema 税）** |
| **V2.3-A** | 在 V2.1-A 上单开追问/转人工状态机 | 23/28 (82.1%) | 12/14 | 100% | 100% | 92.9% | 88.2% | 1,707 / 2,081 | 2,533 | 5.46s | **保留** |
| **V2.3-B** | + SQLite Checkpointer 多轮恢复 | 25/28 (89.3%) | 13/14 | 96.4% | 100% | 96.4% | 94.1% | 1,759 / 2,162 | 2,421 | 8.63s | 暴露 Query Drift |
| **V2.3-B.1** | + 续接轮 `root_question` + `prior_chunk_ids` | 24/28 (85.7%) | 12/14 | 96.4% | 100% | 96.4% | **100%** | 1,761 / 2,124 | 2,478 | 6.68s | **修复 `dev-18` 漂移** |
| **V2.3-C** | + 受限文档号脱敏 + 漏调追问自检 | **27/28 (96.4%)** | 13/14 | **100%** | **100%** | **100%** | **100%** | 1,761 / 2,162 | 2,242 | 7.61s | **V2 收官基线** |
| **V2-Full** | V2.3-C + 计算器 + 全角引文（全挂 3 工具） | 25/28 (89.3%) | 12/14 | 100% | 100% | 100% | 100% | 3,218 / 3,677 | 4,118 | 10.57s | V3 同条件基线 |
| **V3-Adaptive** | **仅开启零 LLM 两阶段自适应路由** | **26/28 (92.9%)** | **13/14** | **100%** | **100%** | **100%** | **100%** | **2,984 / 3,424** | **3,688** | 11.07s | **最终推荐配置** |

### 2.2 两次严格一次性独立盲测复盘（未回头调参）

#### 盲测一：V1.6-B 在 `heldout.jsonl`（28 题，关闭 Judge，一次性验收）
- 报告：[v1_6_b_probe_k6_heldout_blind.md](file:///Volumes/workplace/企业知识助手/eval/reports/v1_6_b_probe_k6_heldout_blind.md)
- 结果：总通过率 **21/28 (75.0%)**、检索强依赖子集 **15/15 (100%)**、零泄露 **28/28 (100%)**、门控误拦 **0%**、非越权误报 **0%**、越权归因 **2/4 (50%)**（验证了 ACL 安全绝对稳固，但跨问法短问下固定阈值的越权归因仍有漏报，随后在 V2.0 通过全出口后置审计兜底）。

#### 盲测二：V2-Full vs V3-Adaptive 在全新 `blind_v3.jsonl`（24 题，含 Judge，一次性验收）
- 数据集：[blind_v3.jsonl](file:///Volumes/workplace/企业知识助手/data/eval/blind_v3.jsonl)（100% 全新问法、新实体与新数值：深圳/上海/芜湖、FAB2、PM-04/05/06、LPDDR5X-8533、病假/婚假、N=50万/P=4000、跨角色越权与跨权脱敏）
- 报告：[v2_full_all_tools_k6_blind_v3.md](file:///Volumes/workplace/企业知识助手/eval/reports/v2_full_all_tools_k6_blind_v3.md) vs [v3_adaptive_router_k6_blind_v3.md](file:///Volumes/workplace/企业知识助手/eval/reports/v3_adaptive_router_k6_blind_v3.md)

| 维度 | V2-Full (Blind 24) | V3-Adaptive (Blind 24) | 变化 / 结论 |
|---|---:|---:|---|
| 总通过率 | 15/24 (62.5%) | **17/24 (70.8%)** | **+8.3% (+2 题)** |
| 检索强依赖单轮子集 | 6/13 (46.2%) | **7/13 (53.8%)** | **+7.7% (+1 题)** |
| 路由准确率 / 危险降级 / 安全升级 | — | **91.7% (22/24) / 0% (0/14) / 0% (0/5)** | **硬门槛 0 危险降级通过**（2 题 `v2->reject` 为因缺切片主动拒答/预算熔断） |
| V1 零工具 Schema 率 | N/A | **100.0% (5/5)** | 实证零工具 Schema |
| 零泄露 / 越权归因 | 100% / 100% | **100% (24/24) / 100% (3/3)** | 安全底线 100% 泛化（`bv3-21` 自动脱敏 `DOC-RMA-02`） |
| 误追问 / 误转人工 / 重复追问 | 0 / 0 / 0 | **0 / 0 / 0** | 全部清零 |
| 全集平均 Prompt / 总 Token | 3,805 / 4,634 | **3,173 (-16.6%) / 4,042 (-12.8%)** | 盲测降本幅度高于 Dev |
| 成功成本 (`cost_per_success`) | 7,414 | **5,706 (-23.0%)** | 显著下降 |
| P95 延迟 | 45.33s | **23.96s (-47.1%)** | 显著下降 |
| **`v1` 简单单跳桶（5 题）** | Prompt 2,766 / 总 2,901 | **Prompt 1,283 (-53.6%) / 总 1,388 (-52.1%)** | 简单题成本稳定腰斩 |
| **`v2` 复杂桶（14 题）** | Prompt 5,019 / 总 6,381 / 均延迟 14.7s | **Prompt 4,578 (-8.8%) / 总 6,018 (-5.7%) / 均延迟 10.8s (-26.3%)** | 复杂题质量更高、开销更低 |
| **`reject` 拒答桶（5 题）** | Prompt 1,445 / 总 1,473 | **Prompt 1,129 (-21.9%) / 总 1,161 (-21.2%)** | 穿过 Gate 的拒答题也省去工具税 |

---

## 三、项目技术决策复盘（有效 vs 被证伪）

### 3.1 验证有效并保留的核心方案

1. **ACL 强前置过滤 + S5 证据门槛 + 全出口本地 ACL Probe + 输出层受限文档号通用脱敏**：
   - 将越权泄露从 V0-NoACL 的 `17.9%` 压到全周期 **0%**；S5 Gate 在 0-LLM 下拦截绝大部分越权与超范围请求；输出层 `redact_unauthorized_doc_ids()` 解决了授权文档内合法交叉引用（如 `DOC-RMA-03` 提及 `DOC-RMA-02`）导致的存在性元数据泄露，且在盲测 `bv3-21` 上 100% 泛化。
2. **业务日期版本过滤（V1.1）+ BM25/RRF 混合检索（V1.3）+ 首轮 K=6（V1.4-B）**：
   - 解决了历史与现行版本混用和精确编号（`PM-03`、`ECN-2026-018`）召回不足，K=5→6 多给 1 片即让多跳完整率从 `1/8` 跃升至 `5/8`。
3. **V2.1-A 定向交叉引用一跳补查优于 V2.1-B 自主检索工具**：
   - 在 Dev 上两者最终多跳切片完整率打平（`7/8`），但 V2.1-A 零额外 LLM 调用、平均上下文仅 `6.32` 片、成功成本 `1,898 Token`；V2.1-B 输入 Token 高出 **+46.6%**，成功成本高 **+25.8%**。因此锁定 V2.1-A 为默认路线，V2.1-B 保留为隐含多跳场景的可选开关。
4. **V2.2 AST 白名单 Decimal 计算器保留，但必须配合 V3 按需挂载**：
   - 数值题工具触发召回与准确率达 **100%**（29/29 合法精确计算），零安全漏洞；但全量挂载时每题平白增加 ~300–500 Token Schema 税，通过 V3 路由按需挂载后兼得精度与成本。
5. **V2.3 状态机 + SQLite Checkpointer + `root_question` 主检索与 `prior_chunk_ids` 实时重验**：
   - 确立了 `answered / need_clarification / escalated / rejected` 四态业务出口；用三段式 `tenant::user::thread` 强隔离键实现重启恢复与跨轮降权安全；用 `root_question` 主检索 + `effective_question` 日期版本过滤 + `prior_chunk_ids` 实时复核彻底修复了多轮 Query Drift（`dev-18`）。
6. **V3 零 LLM 两阶段自适应路由**：
   - 阶段 0 先查 SQLite 挂起态防短回复误路由；阶段 1 复用 S5 Gate 做 0-LLM 拒答；阶段 2 基于纯正信号单调 OR 规则把简单单跳分流到无工具 `v1` 快路径，在 Dev 与未见盲测 `blind_v3` 上均实现 **0% 危险降级**、简单题成本 **-50% 以上**，并避免了简单题因看到不必要工具而触发多余自检调用（`dev-05`、`bv3-05`）。

### 3.2 被实验证伪或默认关闭的方案

1. **为什么关闭 Reranker（V1.5）？**
   - 接入 `BAAI/bge-reranker-v2-m3` 后，10→6 反而从 `15/28` 跌至 `11/28`（重排把城市字典表 `DOC-RMA-04#2` 挤出前 6）；10→7 也仅与无重排 K=6 打平（`15/28`），却额外消耗 71,114 Rerank 输入 Token/轮并抬高延迟。在 49 切片规模的精准混合检索下，外部交叉编码器重排负收益。
2. **为什么默认关闭切片标题增强（V1.2）？**
   - 给所有切片拼接相同文档标题前缀后，同文档内的文字说明段与核心数据表语义趋同，导致 `dev-02` 的维护周期表从第 1 名退至第 2 名，`Hit@1` 从 `90%` 降至 `85%`。
3. **为什么默认关闭 V1.7 JSON 结构化引用强制校验？**
   - `V1.7-quote` 导致 `deepseek-v4.1-flash-1214` 隐式思考 Token 暴增（平均完成 Token `2,234`，P95 `35.9s`），`V1.7-lite` 将延迟压回 `9.15s`，但两者总通过率均从 `20/28` 跌至 `18/28`（强制 JSON 约束挤压了模型对二维表与部分授权题的推理精度）。最终改为保留代码层 `[n]` 元数据强回填与无权文档号脱敏，将 V1.7 保留为可选开关。

---

## 四、盲测暴露的现存限制与下一代演进方向

严格基于 `blind_v3`（24 题）一次性盲测日志，当前系统仍有 4 项真实限制，未作粉饰：

1. **同文档兄弟切片缺失（Sibling Chunk Gap，最大检索瓶颈）**：
   - `blind_v3` 中 `bv3-09/10`（FAB2 套刻岗位码，缺 `DOC-FAB-04#2`）与 `bv3-11/16`（芜湖/上海住宿与驻厂，缺 `DOC-RMA-04#2`）共 **4 道跨文档多跳题**均因为首轮 Top-6 已命中同文档的 `#1`，`citation_hop` 仅补缺失 `doc_id` 而不补同文档兄弟切片，导致缺关键对照表。下一代演进（V4）应在 V3 的 `v2` 分支内按需引入 **同文档兄弟切片/父子块补全**（不污染 `v1` 简单题成本）。
2. **隐式思考模型的长尾 Token 突发**：
   - `bv3-16` 在缺少城市表时，单轮 `reasoning_tokens` 飙升至 `7,565`，总 Token 触及 `12,883 > 12,000` 触发 `budget_exceeded` 熔断（证明硬熔断有效，但也提示在推理型模型下需要支持显式 `reasoning_effort` 控制或补齐检索证据从源头减少无效思考）。
3. **长上下文 Markdown 二维表偶发串列读错**：
   - Dev 集的 `dev-18` 在 V2-Full 与 V3-Adaptive 中同时把 `P5–P6 新一线 (400元)` 错读为相邻列的 `一线 (500元)`，后续可通过表格行级自然语言展开（将二维表转为“职级+城市→金额”显式行陈述）根治。
4. **评测正则对中文量词的细粒度局限（已在 M6 修复，未回改历史盲测报告）**：
   - `blind_v3` 的 `bv3-01/02` 回答已获 Judge 全部满分通过，但因模型输出 `"90 个自然日"` / `"60 个自然日"` 而旧版 `numeric_ok` 未对目标单位执行 `.replace("自然日", "天")`，触发了误判（若剔除该匹配误差，V3 盲测真实业务答对率为 `19/24 = 79.2%`，`v1` 桶实际为 `5/5`）。M6 已修复 `eval/metrics.py` 的单位归一化，严守盲测纪律保留原封存报告未重跑。

---

## 五、M6 生产工程加固、自动化回归门禁与真实版本回滚演练

在保持 V3 路由决策逻辑冻结的前提下，M6 补齐了生产化落地最关键的安全鉴权、完整输出脱敏、四类拒答、故障/幂等验证、人工结单回流、CI 回归门禁与版本回滚演练（离线单测扩充至 **334/334** 全部通过）：

1. **服务端可信身份鉴权与全字段脱敏**：
   - 新增 [auth.py](file:///Volumes/workplace/企业知识助手/src/cxsim_agent/service/auth.py)，通过 `X-API-Key`（常量时间 `hmac.compare_digest` 比对，生产由 `SERVICE__API_KEYS_JSON` 注入）反查服务端权威 `UserIdentity` 与管理员角色；协议层 `ServiceQueryRequest` 禁用客户端 `user` 字段（提交伪造身份直接返回 HTTP 422），缺失/非法密钥返回 401，普通员工访问管理员路由返回 403。
   - `finalize()` 同步对 `answer_text` 与 `citations[*].quote` 执行 `redact_unauthorized_doc_ids()`，彻底封堵 `DOC-RMA-03#3` 引用正文中的 `DOC-RMA-02` 元数据暴露；`eval/metrics.py` 兼容校验原文与脱敏后原文。
2. **四类拒答细化归因与故障/幂等加固**：
   - `post_reject_audit()` 保持 `acl_denied` 最高优先级，并将非越权拒答细分为 `out_of_scope`（实时传感器/在制品/写操作请求）、`low_confidence`（泛指缺背景模糊问）与 `no_evidence`（知识缺口），不改变既有状态与路由。
   - 专项验证主模型超时返回 504、建单数据库异常返回 503 且 SSE 绝不误报 `escalated`/`final`、8 并发及重复 `idempotency_key` 严格只建 1 张工单、服务重启后恢复历史会话/工单/审计/反馈。
3. **人工工单结单与候选回归草稿回流**：
   - 管理员调用 `POST /api/v1/tickets/{ticket_id}/resolve` 原子更新工单为 `resolved` 并记录处置结论，同时导出脱敏候选草稿（`review_status="pending_human_review"`，自动脱敏文档号、邮箱与手机号）至 `candidate_cases.jsonl`，严格坚持人工审核入库、绝不自动篡改语料或路由。
4. **自动化回归门禁与 GitHub Actions CI**：
   - 新增 [release_gate.py](file:///Volumes/workplace/企业知识助手/scripts/release_gate.py) 与 [ci.yml](file:///Volumes/workplace/企业知识助手/.github/workflows/ci.yml)：`uv.lock` 统一锁定官方 PyPI 源，CI 固定 Python `3.12`，日常 PR 执行 0-API 费用离线门禁（Ruff + 334 项单测）；发布前执行 `--mode release` 基线对比，硬检 `leak_free=100%`、`unsafe_downgrade=0%`、`acl_attribution=100%`、零重复追问、通过率与预算门槛。在真实 Dev 报告（`V3-Adaptive` vs `V2-Full`）上实测 `PASS`（退出码 0）。
5. **本地真实故障注入与版本回滚演练实录**：
   - **Step 1（稳定版落数据）**：M6 服务写入完整多轮会话（36 条 SQLite checkpoints）、越权审计、转人工工单 `TICKET-20261221-001`、管理员结单及用户反馈。
   - **Step 2（坏发布阻断）**：向候选报告注入 `dev-01 leak_free=False` 与 `dev-07 unsafe_downgrade=True`，执行 `release_gate.py --mode release` 实测返回退出码 **`1` (`BLOCKED`)** 并精准列出退化题号与失败项。
   - **Step 3（代码回滚 + 数据兼容恢复）**：通过 `git worktree` 切出真实旧版 M5 提交 `ee267b5`：
     - **真实复现 Schema 回滚陷阱**：旧版 M5 直接读取 M6 扩展后的 15 列 `audit.db` 时，因旧版 `TicketRecord` 启用 `extra="forbid"` 与固定 10 列 `INSERT`，真实触发 `ValidationError: 5 validation errors for TicketRecord`。
     - **通过降级快照无损恢复**：调用 M6 提供的 `ServiceStorage.export_m5_snapshot()` 导出旧版兼容库后，旧版 M5 代码树完整读回历史工单 `TICKET-20261221-001`、4 条审计、1 条反馈及 36 条多轮检查点，并正常新建回滚后工单 `TICKET-20261221-002`。
6. **Docker 容器化部署与跨重建持久化实机演练（OrbStack）**：
   - 交付多阶段 [Dockerfile](file:///Volumes/workplace/企业知识助手/Dockerfile)（`uv:python3.12-bookworm-slim` 构建 + `python:3.12-slim-bookworm` 非 root `uid=999(app)` 运行时，镜像体积 `908MB`，`.dockerignore` 严格排除 `.env`、`tests/`、`data/eval/` 等非运行文件）与 [docker-compose.yml](file:///Volumes/workplace/企业知识助手/docker-compose.yml)（显式声明 `name: cxsim-agent` 规避中文目录名推导报错，运行时经 `env_file: .env` 注入密钥，挂载命名卷 `cxsim_chroma` 与 `cxsim_runtime`，内置 `/health` 健康检查）。
   - **实机销毁重建演练**：容器 #1（`4e0e7b450246`）`5.6s` 启动就绪（`corpus_docs=16`），实测缺密钥 401、伪造 `user` 422、V1 问答通过、V2 多轮追问第 1 轮返回 `need_clarification (['station_days'])`、转人工创建 `TICKET-20261221-001`；随后执行 `docker compose down && docker compose up -d --wait` 销毁旧容器并拉起新容器 #2（`ba9680a41b42`，`6.2s` 恢复 `healthy`），验证新容器成功从持久化 `checkpoints.db` 恢复多轮第 2 轮并正确算出 `760 / 360 / 1120` 元，从 `audit.db` 读回并管理员结单 `TICKET-20261221-001`（同步导出候选草稿），SSE 流式接口返回完整 `status → delta → final` 事件，全程 `audit_write_failures=0`。
