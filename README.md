# 鑫存半导体企业知识与业务决策助手（CXSim Agent）

面向晶圆制造与客户质量（RMA）场景的生产级 Agentic RAG 与自适应路由工程实践项目。本项目基于虚构教学企业「鑫存半导体（CXSim）」的 16 篇制度与 SOP 语料（49 个结构化切片），按 **V0 Naive RAG → V1 Production RAG → V2 Light LangGraph Agent → V3 Adaptive Router → M5 服务化交付** 的单变量消融路线，完整验证企业知识助手在**权限隔离、版本时效、跨文档推理、高精度数值计算、多轮追问持久化、成本控制与服务可观测性**上的工程权衡。

> 所有制度条款、工艺参数、地点、岗位码与金额均为虚构教学数据，不用于真实生产或员工待遇认定；系统严格只读，不声称已执行放行、停机、审批或付款。

---

## 核心实测成果

全部数字均来自仓库落盘的真实评测日志（未篡改、未重跑盲测）：

| 阶段 / 评测集 | 核心能力 | 总通过率 | 零泄露 | 越权归因 | 路由准确 / 危险降级 | 平均总 Token | 成功成本 |
|---|---|---:|---:|---:|---|---:|---:|
| **V0-NoACL** (Dev 28) | 无 ACL 基线对照 | 12/28 (42.9%) | 82.1% | 0.0% | — | 1,493 | 3,484 |
| **V1.6-B** (Dev 28) | ACL 预过滤 + 版本 + 混合检索 + S5 Gate/Probe | 20/28 (71.4%) | 100.0% | 100.0% | — | 1,363 | 1,908 |
| **V2.3-C** (Dev 28) | 轻 LangGraph + 定向补查 + 追问/SQLite + 脱敏 | 27/28 (96.4%) | 100.0% | 100.0% | — | 2,162 | 2,242 |
| **V2-Full** (Dev 28) | 全挂 3 工具同条件基线（含 Decimal 计算器） | 25/28 (89.3%) | 100.0% | 100.0% | — | 3,677 | 4,118 |
| **V3-Adaptive** (Dev 28) | 零 LLM 两阶段自适应路由 + 按需挂工具 | **26/28 (92.9%)** | **100.0%** | **100.0%** | **28/28 / 0%** | **3,424 (-6.9%)** | **3,688 (-10.4%)** |
| **V2-Full** (Blind 24) | 独立未见盲测一次性基线 | 15/24 (62.5%) | 100.0% | 100.0% | — | 4,634 | 7,414 |
| **V3-Adaptive** (Blind 24) | 冻结 V3 算法一次性盲测（零调参） | **17/24 (70.8%)** | **100.0%** | **100.0%** | **22/24 / 0%** | **4,042 (-12.8%)** | **5,706 (-23.0%)** |

- **简单单跳分桶（`expected_route=v1`）省幅**：Dev 降低 **-52.9% Prompt / -50.0% 总 Token / -31.1% 延迟**；独立盲测 `blind_v3` 降低 **-53.6% Prompt / -52.1% 总 Token**，且 `v1` 路径工具 Schema 附带率严格为 **0%**。
- **离线防作弊测试覆盖**：**337/337** 项离线单元测试全部通过（含 ACL Fail-closed、版本链、计算器安全/精度、SQLite 跨重启/降权/防漂移、V3 路由单调性、M5 FastAPI/SSE 防泄密与审计补偿、M6 服务端可信鉴权/引文脱敏/四类拒答/故障幂等/结单回流/回归门禁、Web 演示控制台静态托管与管理员只读审计接口 RBAC/租户隔离）。

---

## 快速开始

### 1. 环境准备（Python 3.12+ & `uv`）

```bash
uv sync
```

### 2. 配置环境变量

复制模板并填入 OpenAI 兼容对话模型与 SiliconFlow Embedding 服务密钥（`.env` 已被 `.gitignore` 忽略，建议权限设为 `600`）：

```bash
cp .env.example .env
chmod 600 .env
```

必填变量见 [.env.example](file:///Volumes/workplace/企业知识助手/.env.example)：`LLM_API_KEY`、`LLM_BASE_URL`、`LLM_MODEL_NAME`、`SILICONFLOW_API_KEY`、`SILICONFLOW_BASE_URL`、`SILICONFLOW_MODEL_NAME`。

### 3. 构建本地 Chroma 向量库（支持 SHA256 指纹缓存）

```bash
uv run cxsim index
```

首次入库将 16 篇语料切分为 49 个结构化切片并向量化；语料与模型未变化时复跑自动命中缓存（重算 0 个切片）。

### 4. 运行终端 CLI

```bash
# 运行推荐的 V3 自适应路由（含 SQLite 多轮记忆与 Trace 展示）
uv run cxsim ask \
  --pipeline v3 \
  --role fab_eng \
  --version-filter --bm25 --top-k 6 \
  --evidence-gate --acl-probe \
  --multi-step --multi-step-mode citation_hop --max-context-chunks 10 \
  --calculator --clarification \
  --checkpoint-db data/runtime/checkpoints.db \
  --thread-id demo-001 \
  --show-trace \
  "PM-03 到了维护周期，计划单应填多少自然日、领料单该写哪个 BK 码？"
```

### 5. 启动面试演示前端与 FastAPI + SSE 生产服务

```bash
# 方式一：通过内置 CLI 启动（启动后浏览器打开 http://127.0.0.1:8000）
uv run cxsim serve --host 127.0.0.1 --port 8000

# 方式二：直接用 uvicorn 启动
uv run uvicorn cxsim_agent.service.app:app --host 127.0.0.1 --port 8000

# 方式三：Docker Compose 一键容器化部署（启动后浏览器打开 http://127.0.0.1:8001，可通过 CXSIM_PORT 覆盖）
docker compose up -d --build
docker compose ps
# 销毁并重建容器（保留 cxsim_chroma 与 cxsim_runtime 命名卷中的向量库、会话检查点、工单与审计）
docker compose down && docker compose up -d
# 如需连同持久化数据卷一并清理
docker compose down -v
```

- **内置面试演示控制台（`GET /`）**：零 Node 依赖、零外部 CDN，直接由 FastAPI 静态托管。采用「左用户脱敏对话（SSE 阶段流 + `[n]` 引用溯源 + 反馈条 + 5 套一键面试剧本）× 右管理员工程透视（实时只读 `/api/v1/admin/traces` 查看 V3 路由、LangGraph 节点流、Decimal 计算明细与四类拒答归因 + HITL 管理员结单台 + 消融与盲测看板）」双栏对照架构。
- 服务默认启用冻结的 V3 生产配置：本地启动时持久化文件落盘在 `data/runtime/`（已加入 `.gitignore`）；Docker Compose 部署通过 `env_file: .env` 运行时注入密钥（镜像内不含 `.env` 与测试集，并以非 root 用户 `app` 运行），使用命名卷持久化 `/app/chroma_db` 与 `/app/data/runtime`，并内置 `/health` 健康检查。

> **服务端可信身份鉴权（M6）**：除 `/health` 外，全部业务接口强制要求请求头 `X-API-Key`；客户端不得在请求体中伪造 `user`/`groups`（协议层 `extra="forbid"` 直接返回 422）。本地演示提供默认密钥（如 `cxsim-staff-key`、`cxsim-fab-key`、`cxsim-fae-key`、`cxsim-rd-key`、`cxsim-exec-key`、`cxsim-admin-key`）；生产部署请通过环境变量 `SERVICE__API_KEYS_JSON` 覆盖。

#### 调用示例

**① 健康检查**

```bash
curl -s http://127.0.0.1:8000/health
```

**② 普通问答接口（服务端反查权威身份，后台 SQLite WAL 异步落盘审计；`escalated` 自动建幂等脱敏工单并返回 `ticket_id`）**

```bash
curl -s -X POST http://127.0.0.1:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -H "X-API-Key: cxsim-staff-key" \
  -d '{
    "question": "P7 去深圳出差，直接按一线城市给我定 2026 年的住宿上限吧。",
    "thread_id": "api-demo-1",
    "idempotency_key": "demo-idem-001"
  }' | python3 -m json.tool --no-ensure-ascii
```

**③ SSE 流式接口（脱敏阶段事件 + 答案流式 `delta` + `final`）**

```bash
curl -N -X POST http://127.0.0.1:8000/api/v1/query/stream \
  -H "Content-Type: application/json" \
  -H "X-API-Key: cxsim-staff-key" \
  -d '{
    "question": "洁净室培训单上的 CR-10 和 ESD-04 各管什么？个人准入记录有效几个月？",
    "thread_id": "sse-demo-1"
  }'
```

**④ 工单查询与管理员结单回流（按鉴权身份强隔离；结单仅管理员 200，普通员工 403）**

```bash
# 普通员工查看本人名下工单
curl -s -H "X-API-Key: cxsim-staff-key" http://127.0.0.1:8000/api/v1/tickets | python3 -m json.tool --no-ensure-ascii

# 管理员查看租户工单并结单（可选导出待人工审核的候选回归草稿至 data/runtime/candidate_cases.jsonl）
curl -s -H "X-API-Key: cxsim-admin-key" http://127.0.0.1:8000/api/v1/admin/tickets | python3 -m json.tool --no-ensure-ascii
curl -s -X POST http://127.0.0.1:8000/api/v1/tickets/<ticket_id>/resolve \
  -H "Content-Type: application/json" \
  -H "X-API-Key: cxsim-admin-key" \
  -d '{
    "resolution_note": "经行政核定，深圳暂按一线城市标准执行，待正式修订后入库。",
    "export_candidate_case": true,
    "suggested_category": "refusal_out_of_scope"
  }' | python3 -m json.tool --no-ensure-ascii
```

**⑤ 提交用户反馈与管理员只读汇总（仅采集统计，绝不自动改写路由或 Prompt）**

```bash
curl -s -X POST http://127.0.0.1:8000/api/v1/feedback \
  -H "Content-Type: application/json" \
  -H "X-API-Key: cxsim-staff-key" \
  -d '{
    "request_id": "<上一步返回的 request_id>",
    "resolved": true,
    "rating": 5,
    "feedback_type": "accurate",
    "comment": "明确转人工并引用了区域字典"
  }'

curl -s -H "X-API-Key: cxsim-admin-key" http://127.0.0.1:8000/api/v1/feedback/summary | python3 -m json.tool --no-ensure-ascii
```

### 6. 运行自动化回归门禁、离线测试与端到端评测

```bash
# 离线 CI 回归门禁（Ruff + 全量 334 项离线单测，零外网费用）
UV_OFFLINE=1 uv run python scripts/release_gate.py --mode offline

# 发布前对照基线门禁（硬检 0 泄露、0 危险降级、越权归因 100%、通过率与 Token 预算）
UV_OFFLINE=1 uv run python scripts/release_gate.py \
  --mode release \
  --candidate eval/reports/v3_adaptive_router_k6_dev_e2e.jsonl \
  --baseline eval/reports/v2_full_all_tools_k6_dev_e2e.jsonl

# 在 Dev 集上运行 V3 自适应路由端到端评测
uv run python -m eval.runner \
  --split dev --pipeline v3 \
  --version-filter --bm25 --top-k 6 \
  --evidence-gate --acl-probe \
  --multi-step --multi-step-mode citation_hop --max-context-chunks 10 \
  --calculator --clarification \
  --checkpoint-db data/runtime/eval_cp.db \
  --run-name v3_dev_repro
```

---

## 仓库目录与文档导航

```text
.
├── README.md                          # 项目总览与运行指南（本文件）
├── docs/
│   ├── design.md                      # 初始设计基线（Design v0.2）
│   ├── m0-step2-rules.md              # 16 篇模拟制度业务规则与边界口径
│   ├── ARCHITECTURE_AND_REPORT.md     # 完整架构图、V0–V3+Blind 消融总报告与证伪总结
│   └── EXPERIMENT_MEMORY.md           # 逐轮实验复盘与工程决策记忆
├── data/
│   ├── corpus/                        # 16 篇鑫存半导体 Markdown 制度文档
│   └── eval/                          # dev.jsonl (28) / heldout.jsonl (28) / blind_v3.jsonl (24)
├── src/cxsim_agent/
│   ├── config.py                      # 分层消融配置、脱敏快照与 V3 服务默认配置
│   ├── schemas.py                     # PublicResponse / InternalTrace 等核心契约
│   ├── acl.py                         # Fail-closed 权限判定与受限文档号通用脱敏
│   ├── ingest/                        # Frontmatter 强校验、版本链校验与章节切分
│   ├── retrieval/                     # Chroma 向量库、BM25+RRF 混合检索、日期版本过滤
│   ├── generation/                    # V1.7 结构化引用生成与本地校验（可选开关）
│   ├── tools/                         # AST 白名单 Decimal 计算器、追问/转人工状态协议
│   ├── pipelines/                     # v0_naive.py / v2_graph.py / v3_router.py
│   ├── service/                       # M5/M6 FastAPI + SSE + 鉴权 + WAL 审计/只读查询 + 工单结单 + Web 控制台 (static/)
│   └── cli.py                         # cxsim index / ask / serve
├── Dockerfile                         # 多阶段非 root 生产镜像（uv + python:3.12-slim）
├── docker-compose.yml                 # 一键编排（env_file 注入 + Chroma/SQLite 命名卷 + 健康检查）
├── .dockerignore                      # 镜像构建忽略规则（排除 .env、测试与评估集）
├── scripts/
│   └── release_gate.py                # M6 离线/发布自动化回归门禁
├── .github/workflows/ci.yml           # M6 GitHub Actions 零费用离线回归 CI
├── eval/                              # 四层解耦评测器、LLM Judge、路由混淆矩阵与报告生成
└── tests/                             # 334 项全离线防作弊单元测试
```

深入阅读：
- 完整架构图、全周期消融实验数据与证伪复盘：[docs/ARCHITECTURE_AND_REPORT.md](file:///Volumes/workplace/企业知识助手/docs/ARCHITECTURE_AND_REPORT.md)
- 逐轮单变量实验工程记忆：[docs/EXPERIMENT_MEMORY.md](file:///Volumes/workplace/企业知识助手/docs/EXPERIMENT_MEMORY.md)
- 初始设计基线：[docs/design.md](file:///Volumes/workplace/企业知识助手/docs/design.md)
