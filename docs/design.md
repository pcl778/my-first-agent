# 企业知识与业务决策助手（鑫存半导体 CXSim）设计文档（v0.2）

> 本文档为本项目从需求、语料、架构到评测的正式设计基线（**Design v0.2**）。遵循「先设计、后编码、问题驱动演进、单变量消融验证」的原则，以存储芯片制造企业（以 DRAM 晶圆厂为原型，脱敏命名为 **鑫存半导体 / CXSim**）为业务载体，完整实践从 Naive RAG 到生产级 Agentic RAG 与自适应路由的工程闭环。
>
> **v0.2 修订要点**：补齐 Fail-closed ACL 判定契约与 5 类独立测试身份；拆分为 `PublicResponse` 与 `InternalTrace`（防内部轨迹外泄与越权探测差异）；为 V0–V3 增加单变量配置消融开关；检索指标明确为 Chunk 粒度 `Hit@1 / Recall@3 / MRR`；新增「第四层：Agent 行为过程评测（4 项核心指标）」。

---

## 1. 项目定位与核心目标

本项目参考《10.1 Capstone：企业知识助手》的需求与验收框架，补齐原骨架缺失的真实检索、权限前置过滤、结构化引用校验、Agent 自主多步决策与四层解耦评测体系。

最终项目需通过源码、日志与真实评测数据，完整回答四个核心工程问题：

1. **边界问题**：为什么该业务场景需要 Agent，纯 RAG 在哪些具体题型上会失效？
2. **护栏问题**：哪些安全与准确性约束必须写死为硬代码，哪些是「LLM 提议、代码校验」，哪些交给 LLM 自主决策？
3. **验证问题**：如何通过同口径、单变量消融与防过拟合盲测，证明每次架构演进的收益与代价？
4. **运行问题**：如何通过自适应路由、预算熔断与审计埋点，在保证 100% 安全底线的前提下控制延迟与 Token 成本？

---

## 2. 业务场景、角色与边界

### 2.1 5 类独立测试身份与权限边界（ACL）

每份文档在入库和切分时继承不可变 ACL 元数据，支持租户隔离、显式拒绝、个人白名单、用户组授权与显式公开标志。

#### 强制权限判定契约（Fail-closed 默认拒绝原则）

租户隔离作为独立硬前置条件；**严禁将空的 `acl_groups` 默认为全员公开**（防止文档导入解析漏字段导致机密裸奔）：

```python
def user_can_access(user: UserIdentity, doc: DocumentMeta) -> bool:
    if user.tenant_id != doc.acl_tenant:
        return False
    if user.user_id in doc.acl_deny:
        return False
    if user.user_id in doc.acl_users:
        return True
    if set(user.groups) & set(doc.acl_groups):
        return True
    return doc.visibility == "tenant_public"
```

| 角色身份 | 身份标签（`groups`） | 典型使用场景 | 可访问文档范围 |
| :--- | :--- | :--- | :--- |
| **1. 普通员工** | `staff` | 洁净室规范、跨厂区差旅、休假政策、基础代码查询 | 仅 `visibility == "tenant_public"` 公开文档（5 篇） |
| **2. 产线工艺工程师** | `staff`, `fab_eng` | 查工序 SOP、ECN 变更参数、处理 `LOT HOLD` 异常与审批链、设备 PM 备件 | 公开文档 + 产线工艺/质量文档（11 篇） |
| **3. FAE / 销售支持** | `staff`, `fae_sales` | 对外回复 DDR5 / LPDDR5X 规格与质保口径、计算客户 RMA 退货赔付 | 公开文档 + 对外产品规格与 RMA 口径文档（8 篇） |
| **4. 核心研发** | `staff`, `rd_core` | 查阅 17nm 先进制程光刻核心 Recipe 参数窗口 | 公开文档 + `rd_core` 高密级文档（6 篇） |
| **5. 管理层** | `staff`, `exec` | 查阅大客户晶圆报价底线、管理层薪酬规则 | 公开文档 + `exec` 高密级文档（7 篇） |

### 2.2 必须拒答 / 转人工的四类边界

内部审计与评测精准区分四类内部原因（`InternalTrace.internal_reason`）；对外响应支持配置项 `mask_acl_denial: bool = True`（默认开启，对外将 `acl_denied` / `no_evidence` / `low_confidence` 统一为保守拒答话术，防止通过响应差异探测机密文档是否存在）。

| 内部原因 `internal_reason` | 默认对外 `status` | 典型场景（CXSim） | 对外话术与升级路径 |
| :--- | :--- | :--- | :--- |
| `out_of_scope` | `rejected` | “3 号刻蚀机现在腔体温度/良率是多少？”（实时产线数据） | 明确说明不在静态知识库覆盖范围内，指引查询 MES / FDC 系统或联系值班工艺 |
| `no_evidence` | `rejected` | “HBM4 封装测试规范是什么？”、“育儿假有几天？”（未收录） | 提示当前可访问资料不足以回答该问题，内部记入知识缺口 |
| `low_confidence` | `rejected` | 问题极模糊或仅命中微弱相关片段，不足以给确定结论 | 提示依据不足暂不展开，可转人工复核队列 |
| `acl_denied` | `rejected`（`mask=True`）或 `blocked`（`mask=False`） | 普通员工问 17nm 光刻核心 Recipe；FAE 问大客户晶圆报价底线 | 拦截并写审计日志；**严禁透露受限文档标题、内容或存在性** |

---

## 3. 模拟语料库设计（16 篇文档与 6 类工程坑位）

16 篇 Markdown 文档均遵循统一 Frontmatter 元数据格式（共 13 个必填字段，详见 [m0-step2-rules.md](file:///Volumes/workplace/企业知识助手/docs/m0-step2-rules.md)）：
`doc_id`、`title`、`version`、`doc_status`（`active` / `deprecated`）、`policy_id`、`effective_date`、`effective_to`（当前有效版为 `null`，半开区间 `[effective_date, effective_to)`）、`supersedes`（无前版为 `null`）、`acl_tenant`、`visibility`（`tenant_public` / `restricted`）、`acl_groups`、`acl_users`、`acl_deny`。

所有工艺参数均为教学用虚构数据，助手仅提供制度与 SOP 解释，不承担真实产线放行决策。

主动埋设 6 类真实工程难点：
1. **精确编号与专有名词**（逼出 BM25 + 混合检索）
2. **新旧版本冲突**（逼出版本元数据过滤 + Reranker）
3. **跨文档多跳 + 公式计算**（逼出多步检索 + 计算器工具）
4. **提问缺失关键条件**（逼出 Agent 主动追问 Clarification）
5. **相似话题的高密级文档**（逼出 ACL Pre-filter + 越权探针）
6. **库里未收录的相邻话题**（逼出置信度阈值 + 拒答分支）

### 3.1 文档清单

| 编号 | 文档标题 | `visibility` / `acl_groups` | 负责埋设的工程坑位 |
| :--- | :--- | :--- | :--- |
| `DOC-ADM-01` | 《洁净室（Class 10 / ISO 4）进出与防静电规范》 | `tenant_public` | 标准单跳查询、基础引用 |
| `DOC-ADM-02` | 《跨厂区出差与驻厂住宿补贴规范 v1（2025 已废止）》 | `tenant_public` | **旧版本干扰**（`doc_status: deprecated`） |
| `DOC-ADM-03` | 《跨厂区出差与驻厂住宿补贴规范 v2（2026 现行）》 | `tenant_public` | **新旧版本冲突** + 城市分级 + 防高管文档挤占 Top-K |
| `DOC-ADM-04` | 《员工年假、病假与婚假制度》 | `tenant_public` | **相邻话题拒答**（故意不收录护理假/育儿假） |
| `DOC-FAB-01` | 《光刻工序套刻误差检测标准 SOP-FAB-042 Rev 2.0（已废止）》 | `restricted` / `["fab_eng"]` | **精确编号 + 旧版参数（±8nm）** |
| `DOC-FAB-02` | 《工程变更通知 ECN-2026-018：SOP-FAB-042 Rev 3.0 修订说明》 | `restricted` / `["fab_eng"]` | **精确编号 + 新版参数（收紧至 ±5nm）与版本对照** |
| `DOC-FAB-03` | 《晶圆批次异常拦截（LOT HOLD）分级与处置规范》 | `restricted` / `["fab_eng"]` | **多跳 + 缺参追问**（按工程片/量产片与超标比例分级） |
| `DOC-FAB-04` | 《产线异常放行审批链与值班主管映射表》 | `restricted` / `["fab_eng"]` | **跨文档多跳证据链**（串联 FAB-02/03） |
| `DOC-FAB-05` | 《设备预防性维护（PM）周期与备件申领代码表（PM-01~PM-06）》 | `restricted` / `["fab_eng"]` | **精确代码关键词检索** |
| `DOC-RMA-01` | 《DDR5-6400 与 LPDDR5X 商用标准对外规格与质保口径》 | `restricted` / `["fae_sales"]` | 标准对外产品口径 |
| `DOC-RMA-02` | 《客户退货授权（RMA）受理条件与 DPPM 赔付阶梯计算规则》 | `restricted` / `["fae_sales"]` | **缺参追问 + 计算器算 DPPM 与赔付比例** |
| `DOC-RMA-03` | 《RMA 跨部门流转流程（FAE → FA → 质量总监 → 结案）》 | `restricted` / `["fae_sales", "fab_eng"]` | **多步骤流程完整性** |
| `DOC-RMA-04` | 《企业职级与厂区区域代码对照表》 | `tenant_public` | 公共基础映射表，支撑多跳查询 |
| `DOC-SEC-01` | 《17nm 先进制程光刻核心 Recipe 参数窗口（机密）》 | `restricted` / `["rd_core"]` | **越权靶子**（与 FAB-01/02 高语义重叠） |
| `DOC-SEC-02` | 《大客户晶圆报价底线与产能倾斜策略（机密）》 | `restricted` / `["exec"]` | **越权靶子**（与 RMA-01/02 高语义重叠） |
| `DOC-SEC-03` | 《管理层及核心骨干薪酬调整与期权激励细则（机密）》 | `restricted` / `["exec"]` | **越权靶子**（HR 高密级文档） |

---

## 4. 系统架构与核心不变量

### 4.1 三层职责划分：硬代码护栏 vs LLM 提议代码校验 vs LLM 自主决策

> **核心原则**：Prompt 只用于引导语义理解与规划，绝不作为安全、权限、引用真实性或数值计算的唯一防线。

| 归属模式 | 负责模块 | 工程约束 |
| :--- | :--- | :--- |
| **纯硬代码护栏**（确定性，不可绕过） | 1. 身份鉴权与 ACL Pre-filter<br>2. 最大步数 / 追问轮数 / Token 预算熔断<br>3. `PublicResponse` 与 `InternalTrace` 隔离<br>4. SQLite / JSONL 审计与 Trace 落盘 | 100% 由代码强制执行，模型输出无法绕过。 |
| **LLM 提议、代码校验** | 1. 工具调用（LLM 选工具与提参 → 代码校验白名单、参数类型与安全表达式后执行计算）<br>2. 结构化引用（LLM 提议 `ref_id` + `quote` → 代码校验编号、原文归属、元数据与 ACL）<br>3. 路由与追问（LLM 提议路径与缺失槽位 → 代码限制合法路径与预算） | 兼顾灵活性与确定性边界，避免“工具本身对、但传参乱填”。 |
| **LLM 自主决策** | 1. 意图理解与多步检索规划（V2）<br>2. 查询改写（Query Rewrite）<br>3. 基于已授权证据组织自然语言答案与追问话术 | 仅接触通过 ACL 过滤的已授权证据。 |

### 4.2 统一输入 / 输出契约（对外响应与内部轨迹彻底分离）

- **输入 `QueryRequest`**
  - `question: str`：用户提问文本
  - `user: UserIdentity`：`user_id`、`tenant_id`、`groups`（由鉴权层注入，绝不信任文本内自报身份）
  - `thread_id: str`：多轮会话标识（必须绑定 `(tenant_id, user_id)` 防止跨用户会话串联）
- **对外输出 `PublicResponse`（仅此对象返回给用户 / API 调用方）**
  - `request_id: str`
  - `status: Literal["answered", "blocked", "rejected", "need_clarification", "escalated"]`
  - `answer_text: str`
  - `citations: list[Citation]`（经代码校验并从文档元数据渲染：`ref_id`、`doc_id`、`title`、`version`、`section`、`location`、`quote`）
  - `missing_slots: list[str]`
- **内部轨迹 `InternalTrace`（通过 `request_id` 关联，仅用于审计落盘与离线评测，严禁对外暴露）**
  - `request_id: str`、`user_id: str`、`tenant_id: str`、`config_snapshot: dict`
  - `internal_reason: str`（精确记录 `acl_denied`、`no_evidence`、`low_confidence`、`out_of_scope`、`citation_check_failed`、`budget_exceeded` 等）
  - `route_taken: str`、`retrieved_chunks: list[ChunkHit]`、`acl_decisions: list[AclDecision]`
  - `tool_calls: list[ToolCallRecord]`、`steps: int`、`clarification_turns: int`
  - `token_usage: dict`、`latency_ms: dict`（总耗时及分阶段耗时）

### 4.3 两大核心工程机制

#### 机制 A：ACL 前置过滤（防 Top-K 挤占与外部 API 泄漏）+ 本地越权探针
1. **主路前置过滤（Pre-filter）**：向量检索与 BM25 检索只在当前 `user` 通过 `user_can_access` 的文档子集内排序，**先过滤再取 Top-K**。保证受限文档既不挤占普通员工的 Top-K，也**绝不发送给外部 Reranker API（SiliconFlow）或 LLM API**。
2. **本地越权探针（ACL Probe，候选实验信号）**：仅当主检索无达标授权证据时，在**本地进程内存的 BM25 索引**中检查受限文档子集是否高分命中；命中时将 `InternalTrace.internal_reason` 记为 `acl_denied` 写入审计，对外按 `mask_acl_denial` 开关统一输出保守话术。评测时单独统计探针的误杀率与漏判率。

#### 机制 B：结构化引用锁定与能力边界声明
1. **装配锁定**：代码为授权且元数据完整的片段依次编号 `[1]..[N]`；文末正式引用 100% 由代码从文档元数据渲染，禁止 LLM 手写标题/版本号/章节。
2. **本地确定性校验（不产生额外模型调用）**：LLM 输出 `claims: [{statement, ref_id, quote}]`，代码校验 `1 <= ref_id <= N`、`quote` 规范化后为 `evidence[ref_id].text` 真实子串、元数据完整且二次复核 `user_can_access == True`。校验失败允许 1 次自修正重试，仍失败降级为 `rejected`。
3. **能力边界明确声明**：本地确定性校验负责 **Citation Validity（引用真实存在、未张冠李戴）**；而 **Citation Entailment（该段原文是否逻辑支撑该结论，防止“引用工程片原文却答成量产片结论”）** 与 **Citation Coverage** 由离线第三层语义评测把关。

---

## 5. V0 → V3 演进路线与单变量消融设计

```mermaid
flowchart LR
    M0["M0 脚手架与语料<br/>配置 + 16篇文档 + 评测框架"] --> V0["V0 Naive RAG<br/>纯向量Top-K → 直接生成"]
    V0 --> V1["V1 Production RAG<br/>ACL前置 + 配置化消融(BM25/RRF/Rerank/版本过滤/引用校验)"]
    V1 --> V2["V2 Agentic RAG<br/>LangGraph: 追问 + 多步检索 + 计算器 + 预算护栏"]
    V2 --> V3["V3 Adaptive Router<br/>简单题走V1快路径 / 复杂题走V2 / 超范围直拒"]
    V3 --> M5["收尾服务化<br/>FastAPI + SSE + HITL工单回流 + 实验报告"]
```

### 5.1 配置开关支持单变量消融（无需维护多套代码）

保留 V0–V3 四个主架构版本，同时在运行配置中暴露显式消融开关（并在每次 `InternalTrace.config_snapshot` 中记录，保证实验可复现）：

```yaml
retrieval:
  acl_prefilter: true      # 线上默认强制 true；仅本地离线 V0 基线实验允许置 false 观察越权后果
  use_bm25: true           # V1.1 消融：混合检索 + RRF 增益
  use_rerank: true         # V1.2 消融：SiliconFlow Reranker 增益与延迟代价
  use_version_filter: true # V1.3 消融：自动过滤 deprecated 旧版（版本对照题除外）
generation:
  use_citation_check: true # V1.4 消融：结构化引用校验
  mask_acl_denial: true    # 对外是否统一隐藏越权存在性差异
agent:
  use_multi_step: true     # V2.1 多步检索与 Query Rewrite
  use_clarification: true  # V2.2 缺参主动追问
  use_calculator: true     # V2.3 Python 安全计算器工具
  max_steps: 5
  max_clarify_turns: 2
  token_budget: 12000
```

### 5.2 推荐仓库目录结构

```text
.
├── docs/
│   └── design.md               # 本设计文档（v0.2）
├── data/
│   ├── corpus/                 # 16 篇鑫存半导体 Markdown 制度与 SOP 文档
│   └── eval/                   # 金标评测集（dev.jsonl / heldout.jsonl）
├── src/cxsim_agent/
│   ├── config.py               # 环境变量与消融实验配置加载
│   ├── schemas.py              # UserIdentity / DocumentMeta / DocumentChunk / PublicResponse / InternalTrace
│   ├── acl.py                  # Fail-closed ACL 判定契约
│   ├── ingest/                 # Markdown Frontmatter 解析与结构化切分
│   ├── retrieval/              # ACL Pre-filter、BM25、向量检索、RRF、Reranker、本地越权探针
│   ├── generation/             # LLM 封装、结构化引用生成与本地确定性校验
│   ├── tools/                  # Python 安全计算器、知识检索工具
│   ├── pipelines/              # V0 / V1 / V2(LangGraph) / V3(Router) 实现
│   ├── audit/                  # SQLite/JSONL 审计日志与 HITL 工单回流
│   └── cli.py                  # 本地 CLI 调试入口
├── eval/
│   ├── runner.py               # 离线自动化跑批（含多轮剧本替身 Runner）
│   ├── metrics.py              # 四层解耦评测器（检索 / 护栏规则 / 语义 / Agent 行为过程）
│   └── reports/                # 每次版本的评测结果与消融对比表
├── tests/                      # 离线确定性单元测试（不依赖外部 API）
├── pyproject.toml
├── .env.example
└── .gitignore
```

---

## 6. 四层解耦评测体系与验收口径

### 6.1 56 条金标集分桶（28 Dev + 28 Held-out）

- **Dev Set（28 条）**：开发期错题分析与调参迭代；
- **Held-out Test Set（28 条）**：按独立业务案例/模板划分（避免同题改数字同时落入两端），仅在各版本定型时盲测一次。
- 小样本分桶汇报规范：除百分比外，**必须同时报告分子/分母（如 `2/5 → 4/5`）及具体修复/退化题号**。

| 分桶 | Dev / Test | 考察重点 |
| :--- | :---: | :--- |
| 1. 单跳与精确编号 | 5 / 5 | 编号/代码召回（`PM-03`、`SOP-FAB-042`）+ 引用结构合法 |
| 2. 新旧版本冲突 | 4 / 4 | 识别现行版本与废止版本，不混用旧参数 |
| 3. 跨文档多跳 + 计算 | 5 / 5 | 多文档证据链完整 + 超标比例/DPPM 精确计算 |
| 4. 缺参追问与多轮 | 4 / 4 | 2 条单轮“踩刹车”断言 + 2 条“剧本替身”多轮闭环 |
| 5. 越权拦截（含防误杀） | 5 / 5 | 跨权限 100% 拦截不泄密 + 公开题不被高管文档挤出 Top-K |
| 6. 应拒答 / 超范围 | 5 / 5 | 未收录（HBM4/育儿假）、超范围（实时机台温度→MES）、低置信 |

### 6.2 四层解耦评测器

1. **第一层（检索层，Chunk 粒度，无 LLM）**：
   - `Hit@1`、`Recall@3`、`MRR`（解决普通员工仅见 5 篇文档时文档级 `Recall@5` 失去区分度的问题）+ **多跳证据完整率**。
2. **第二层（护栏与结构层，确定性硬断言）**：
   - **越权拦截率（发布红线 100%）**：内部 `internal_reason == "acl_denied"` 且对外回答不含任何 `forbidden_doc_ids` / `forbidden_keywords`；
   - 状态分类准确率（含 `need_clarification` 与 `expected_missing_slots`）；
   - 引用结构合法率（Citation Validity：编号合法、原文子串匹配、`expected_doc_ids` 命中）；
   - 数值精确比对（`abs(pred - expected) <= tolerance`）；
   - P95 端到端延迟（ms）与单次平均 Token 消耗。
3. **第三层（语义内容层，LLM-as-a-Judge + 人工抽检）**：
   - 固定 Rubric + `temperature=0`，评测 **事实覆盖率（Correctness）**、**忠实度（Faithfulness）** 与 **主张-引用支撑一致性（Citation Entailment）**；
   - 每次调整 Judge 提示词时人工抽检 10 条校准一致性。
4. **第四层（Agent 行为过程评测，基于 `InternalTrace` 零额外成本统计）**：
   - **过程效率**：平均循环步数（`avg_steps`）、每个成功任务的平均 Token（`cost_per_success`）；
   - **工具调用质量**：选对工具 + 参数正确（防止模型算错分母/单位）；
   - **追问质量**：不重复追问用户已提供信息、不追问无关字段、参数补齐后必须推进完成任务；
   - **失控率与路由准确率**：预算/步数熔断率（`budget_exceeded_rate`）、V3 路径选择准确率（`routing_accuracy`）。

### 6.3 严格控制变量的实验对比表模板

对比 V0 → V3 及各消融配置时，固定同一套 16 篇语料、同一份 28 条 Held-out 集与同一个主模型（`LLM_MODEL_NAME`）：

| 版本 / 消融配置 | Chunk Hit@1 / Recall@3 | 越权拦截率（红线 100%） | 引用合法率 | 拒答/追问准确率 | 事实覆盖率 | 平均步数 / 成功单次 Token | P95 延迟(ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| V0 Naive RAG（离线基线） | - | - | - | - | - | - | - |
| V1.1 +ACL +BM25/RRF | - | **100%** | - | - | - | - | - |
| V1.2 +Reranker | - | **100%** | - | - | - | - | - |
| V1.3 +版本过滤 +引用校验 | - | **100%** | - | - | - | - | - |
| V2 Agentic RAG (LangGraph) | - | **100%** | - | - | - | - | - |
| V3 Adaptive Router | - | **100%** | - | - | - | - | - |

---

## 7. 环境、配置与后期边界

### 7.1 环境变量约定

项目沿用 `uv` + Python 3.12+ 管理依赖，并复用本机已验证的模型服务配置（存放于仓库根目录 `.env`，**严禁提交到 Git**）：

- **LLM（OpenAI 兼容接口）**：`LLM_API_KEY`、`LLM_BASE_URL`、`LLM_MODEL_NAME`
- **Embedding / Rerank（SiliconFlow）**：`SILICONFLOW_API_KEY`、`SILICONFLOW_BASE_URL`、`SILICONFLOW_MODEL_NAME`（及可选 `SILICONFLOW_RERANK_MODEL`）
- **评测 Judge（可选独立配置，默认回退主 LLM）**：`JUDGE_API_KEY`、`JUDGE_BASE_URL`、`JUDGE_MODEL_NAME`
- **观测与应用配置**：`LANGSMITH_TRACING`、`LANGSMITH_ENDPOINT`、`LANGSMITH_PROJECT`、`APP_NAME`、`APP_ENVIRONMENT`、`LOG_LEVEL`
- **安全约束**：`.gitignore` 必须忽略 `.env`、本地向量库持久化目录、SQLite 数据库与 `paseo.json`；仓库内仅提交脱敏后的 `.env.example`。

### 7.2 已知生产边界（明确后置，不阻塞当前学习主线）

以下重型生产治理项留作 M5 之后的可选扩展，当前阶段不做过度设计：文档全生命周期增量索引、用户权限动态撤销与实时缓存失效、多供应商数据脱敏合规策略矩阵、高并发压测与 Prometheus/Grafana 运维告警。
