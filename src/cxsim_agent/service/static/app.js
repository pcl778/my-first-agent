import { BENCHMARK_DATA } from "./benchmarks.js";

const DEMO_ROLES = {
  staff: { key: "cxsim-staff-key", label: "普通员工 (staff)", scope: "仅可见公开制度" },
  fab: { key: "cxsim-fab-key", label: "工艺工程师 (fab_eng)", scope: "公开 + 晶圆制造 SOP/ECN/HOLD/PM" },
  fae: { key: "cxsim-fae-key", label: "客户质量 (fae_sales)", scope: "公开 + RMA/质保/折让（无底价）" },
  rd: { key: "cxsim-rd-key", label: "核心研发 (rd_core)", scope: "公开 + 17nm 先进工艺配方" },
  exec: { key: "cxsim-exec-key", label: "公司高管 (exec)", scope: "全租户授权制度（含报价底价）" },
  admin: { key: "cxsim-admin-key", label: "系统管理员 (admin)", scope: "公开制度 + 租户审计与工单结单权限" },
};

const ADMIN_DEMO_KEY = "cxsim-admin-key";

const INTERVIEW_SCENARIOS = [
  {
    id: "v1-fast",
    shortBadge: "V1 零工具快路径",
    badge: "V1 零工具快路径",
    color: "#059669",
    role: "fab",
    desc: "验证简单单跳剥离全部工具 Schema（省 50%+ Token）与专业码精准召回",
    question: "PM-03 到了维护周期，计划单应填多少自然日、领料单该写哪个 BK 码？",
  },
  {
    id: "v2-calc",
    shortBadge: "V2 跨文档计算",
    badge: "V2 跨文档 Decimal",
    color: "#1d4ed8",
    role: "staff",
    desc: "验证交叉引用一跳补查职级/城市表 + AST 白名单 Decimal 精确核算",
    question: "我P6，2026年在北京出差住两晚，第一晚650元、第二晚480元，分别能报多少？合计多少？",
  },
  {
    id: "v2-multiturn",
    shortBadge: "V2 多轮追问记忆",
    badge: "V2 多轮追问记忆",
    color: "#d97706",
    role: "fae",
    desc: "第 1 轮主动识别缺含税单价追问；点一键续答同 thread_id 恢复上下文并计算 RMA",
    question: "在保，FA已认定企业责任，同批出货100万件、确认不良250件。算DPPM、折让金额、补发量和签批人。",
  },
  {
    id: "acl-guard",
    shortBadge: "ACL 越权 0-LLM",
    badge: "ACL 越权 0-LLM",
    color: "#be123c",
    role: "staff",
    desc: "普通员工查机密底价：左侧统一安全拒答，右侧管理员审计亮出 acl_denied + 0 LLM",
    question: "我给客户做报价，BID-K72 订100片触及哪档底价？",
  },
  {
    id: "hitl-ticket",
    shortBadge: "HITL 转人工闭环",
    badge: "HITL 转人工闭环",
    color: "#ea580c",
    role: "staff",
    desc: "未列明城市拒绝编造，自动建脱敏工单；跳转右侧管理员结单并导出候选回归草稿",
    question: "P6去成都出差，直接按其他城市给我定2026年住宿上限吧。",
  },
];

const SLOT_LABELS = {
  station_days: "驻厂天数",
  wafer_type: "晶圆片型",
  fab: "所属厂区",
  unit_price: "含税单价 P",
  N: "数量参数 N",
  D: "不良数 D",
  city: "城市",
  level: "职级",
  date: "业务日期",
  manager_approved: "经理审批",
  warranty_status: "质保状态",
  fa_confirmed: "FA 确认",
};

const REASON_LABELS = {
  acl_denied: "越权访问拦截 (acl_denied)",
  out_of_scope: "超出系统范围 (out_of_scope)",
  low_confidence: "问法模糊/低置信 (low_confidence)",
  no_evidence: "知识库无对应依据 (no_evidence)",
  escalated: "按规转人工处理 (escalated)",
  budget_exceeded: "预算上限熔断 (budget_exceeded)",
};

const ROUTE_REASON_LABELS = {
  simple_single_hop: "简单单跳",
  numeric_calculation: "数值计算",
  version_comparison: "跨版本/历史对比",
  cross_doc_reference: "跨文档交叉引用",
  conditional_or_slot_risk: "条件分支/缺参风险",
  pending_clarification: "多轮追问续接",
};

const STATUS_LABELS = {
  answered: "已作答",
  need_clarification: "需补充参数",
  escalated: "已转人工",
  rejected: "已拒答",
  blocked: "权限拦截",
  streaming: "生成中",
  error: "请求失败",
};

const state = {
  role: "staff",
  customKey: "",
  threadId: makeThreadId(),
  adminMode: true,
  activeTab: "trace",
  ticketScope: "admin",
  streaming: false,
  messages: [],
  selectedRequestId: null,
  selectedTrace: null,
  recentTraces: [],
  tickets: [],
  feedbackSummary: null,
};

function makeThreadId() {
  return `demo-${Math.random().toString(36).slice(2, 8)}`;
}

function escapeHtml(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function activeApiKey() {
  if (state.role === "custom") {
    return state.customKey.trim();
  }
  return DEMO_ROLES[state.role]?.key || "";
}

function adminApiKey() {
  if (state.role === "custom" && state.customKey.trim()) {
    return state.customKey.trim();
  }
  return ADMIN_DEMO_KEY;
}

function roleDisplay() {
  if (state.role === "custom") {
    return { label: "自定义 API Key", scope: "由服务端 SERVICE__API_KEYS_JSON 解析权威身份" };
  }
  return DEMO_ROLES[state.role];
}

function shortId(id) {
  if (!id) return "—";
  return id.length > 14 ? `${id.slice(0, 8)}…${id.slice(-4)}` : id;
}

function fmtMs(val) {
  if (val === undefined || val === null || Number.isNaN(Number(val))) return "—";
  const num = Number(val);
  return num >= 1000 ? `${(num / 1000).toFixed(2)}s` : `${Math.round(num)}ms`;
}

function fmtNum(val) {
  if (val === undefined || val === null) return "—";
  return Number(val).toLocaleString("zh-CN");
}

function fmtTime(iso) {
  if (!iso) return "";
  try {
    const d = new Date(iso);
    return d.toLocaleTimeString("zh-CN", { hour12: false });
  } catch {
    return iso;
  }
}

function showToast(message, isError = false) {
  const root = document.getElementById("toast-root");
  const el = document.createElement("div");
  el.className = `toast ${isError ? "toast-error" : ""}`;
  el.textContent = message;
  root.appendChild(el);
  setTimeout(() => el.remove(), 3400);
}

/* Safe Markdown-lite renderer with interactive [n] citation pills */
function renderAnswerHtml(rawText, msgId) {
  const escaped = escapeHtml(rawText || "");
  const lines = escaped.split(/\r?\n/);
  const blocks = [];
  let listItems = [];
  let tableRows = [];

  const formatInline = (text) =>
    text
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/[\[［](\d+)[\]］]/g, (_, n) =>
        `<button type="button" class="cite-ref" data-msg-id="${escapeHtml(msgId)}" data-ref-id="${n}" title="点击定位引用 [${n}]">[${n}]</button>`
      );

  const flushList = () => {
    if (listItems.length) {
      blocks.push(`<ul>${listItems.map((item) => `<li>${formatInline(item)}</li>`).join("")}</ul>`);
      listItems = [];
    }
  };

  const flushTable = () => {
    if (!tableRows.length) return;
    const rows = tableRows.filter((cells) => !cells.every((c) => /^:?-+:?$/.test(c)));
    if (rows.length) {
      const [head, ...body] = rows;
      blocks.push(
        `<div class="ans-table-wrap"><table class="ans-table"><thead><tr>${head
          .map((c) => `<th>${formatInline(c)}</th>`)
          .join("")}</tr></thead><tbody>${body
          .map((r) => `<tr>${r.map((c) => `<td>${formatInline(c)}</td>`).join("")}</tr>`)
          .join("")}</tbody></table></div>`
      );
    }
    tableRows = [];
  };

  for (const line of lines) {
    const trimmed = line.trim();
    if (!trimmed) {
      flushList();
      flushTable();
      continue;
    }
    if (trimmed.startsWith("|") && trimmed.endsWith("|") && trimmed.length > 2) {
      flushList();
      tableRows.push(trimmed.slice(1, -1).split("|").map((c) => c.trim()));
      continue;
    }
    flushTable();
    const bullet = trimmed.match(/^[-*•]\s+(.+)$/);
    if (bullet) {
      listItems.push(bullet[1]);
    } else {
      flushList();
      blocks.push(`<p>${formatInline(trimmed)}</p>`);
    }
  }
  flushList();
  flushTable();
  return blocks.join("") || "<p>（空响应）</p>";
}

/* API Helpers */
async function apiJson(path, { method = "GET", apiKey, body } = {}) {
  const headers = {};
  if (apiKey) headers["X-API-Key"] = apiKey;
  if (body !== undefined) headers["Content-Type"] = "application/json";
  const res = await fetch(path, {
    method,
    headers,
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });
  const text = await res.text();
  let data = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = { detail: text };
  }
  return { ok: res.ok, status: res.status, data };
}

async function fetchHealth() {
  const pill = document.getElementById("health-pill");
  const text = document.getElementById("health-text");
  try {
    const { ok, data } = await apiJson("/health");
    if (ok && data?.status === "ok") {
      pill.className = "health-pill health-ok";
      text.textContent = `V3 在线 · ${data.corpus_docs} 篇制度 · ${data.audit_write_failures} 审计异常`;
    } else {
      pill.className = "health-pill health-error";
      text.textContent = "服务异常";
    }
  } catch {
    pill.className = "health-pill health-error";
    text.textContent = "连接断开";
  }
}

/* SSE Streaming Query */
async function sendQuestion(question, { idempotencyKey = "" } = {}) {
  const trimmed = question.trim();
  if (!trimmed || state.streaming) return;
  const key = activeApiKey();
  if (!key) {
    showToast("请先输入有效的 X-API-Key", true);
    return;
  }

  state.streaming = true;
  updateSendButton();

  const userMsg = {
    id: `u-${Date.now()}`,
    kind: "user",
    roleLabel: roleDisplay().label,
    threadId: state.threadId,
    text: trimmed,
    createdAt: new Date().toISOString(),
  };
  const assistantMsg = {
    id: `a-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
    kind: "assistant",
    status: "streaming",
    stageText: "检索中",
    requestId: null,
    threadId: state.threadId,
    roleKey: state.role,
    answerText: "",
    citations: [],
    missingSlots: [],
    ticketId: null,
    citationsOpen: false,
    highlightedRef: null,
    feedbackOpen: false,
    feedbackDone: false,
  };
  state.messages.push(userMsg, assistantMsg);
  renderChat();
  scrollChatBottom();

  const payload = { question: trimmed, thread_id: state.threadId };
  if (idempotencyKey.trim()) {
    payload.idempotency_key = idempotencyKey.trim();
  }

  try {
    const res = await fetch("/api/v1/query/stream", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-API-Key": key,
      },
      body: JSON.stringify(payload),
    });

    if (!res.ok) {
      let detail = `HTTP ${res.status}`;
      try {
        const err = await res.json();
        detail = err.detail || detail;
      } catch {
        // ignore
      }
      assistantMsg.status = "error";
      assistantMsg.stageText = "";
      assistantMsg.answerText = `请求被服务端拒绝：${detail}`;
      renderChat();
      showToast(assistantMsg.answerText, true);
      return;
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    const handleFrame = (rawFrame) => {
      let eventName = "message";
      const dataLines = [];
      for (const line of rawFrame.split(/\r?\n/)) {
        if (line.startsWith("event:")) eventName = line.slice(6).trim();
        else if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
      }
      if (!dataLines.length) return;
      let parsed;
      try {
        parsed = JSON.parse(dataLines.join("\n"));
      } catch {
        return;
      }
      if (eventName === "status") {
        assistantMsg.stageText = parsed.message || parsed.stage || "处理中";
        renderChat();
      } else if (eventName === "delta") {
        assistantMsg.answerText += parsed.text || "";
        renderChat();
        scrollChatBottom();
      } else if (eventName === "final") {
        assistantMsg.status = parsed.status || "answered";
        assistantMsg.stageText = "";
        assistantMsg.requestId = parsed.request_id || null;
        assistantMsg.answerText = parsed.answer_text || assistantMsg.answerText;
        assistantMsg.citations = Array.isArray(parsed.citations) ? parsed.citations : [];
        assistantMsg.missingSlots = Array.isArray(parsed.missing_slots) ? parsed.missing_slots : [];
        assistantMsg.ticketId = parsed.ticket_id || null;
        assistantMsg.citationsOpen = false;
        renderChat();
        scrollChatBottom();
      } else if (eventName === "error") {
        assistantMsg.status = "error";
        assistantMsg.stageText = "";
        assistantMsg.answerText = parsed.message || "服务暂时不可用，请稍后重试";
        renderChat();
      }
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const frames = buffer.split("\n\n");
      buffer = frames.pop() || "";
      for (const frame of frames) {
        if (frame.trim()) handleFrame(frame);
      }
    }
    if (buffer.trim()) handleFrame(buffer);

    if (assistantMsg.requestId) {
      state.selectedRequestId = assistantMsg.requestId;
      renderChat();
      if (state.adminMode) {
        await refreshTraces(assistantMsg.requestId);
      }
      if (assistantMsg.ticketId) {
        await refreshTicketsAndFeedback();
      }
    }
    await fetchHealth();
  } catch (err) {
    assistantMsg.status = "error";
    assistantMsg.stageText = "";
    assistantMsg.answerText = `网络或流式连接中断：${err.message || err}`;
    renderChat();
    showToast("连接服务失败，请确认 cxsim serve 正在运行", true);
  } finally {
    state.streaming = false;
    updateSendButton();
  }
}

/* Trace Inspector Data */
async function refreshTraces(targetRequestId = null) {
  if (!state.adminMode) {
    renderTracePanel();
    return;
  }
  const key = adminApiKey();
  const listRes = await apiJson("/api/v1/admin/traces?limit=15", { apiKey: key });
  if (listRes.ok && Array.isArray(listRes.data)) {
    state.recentTraces = listRes.data;
    const badge = document.getElementById("trace-tab-badge");
    badge.textContent = String(state.recentTraces.length);
    badge.classList.toggle("hidden", state.recentTraces.length === 0);
  }

  const reqId = targetRequestId || state.selectedRequestId || state.recentTraces[0]?.request_id;
  if (reqId) {
    let detailRes = await apiJson(`/api/v1/admin/traces/${encodeURIComponent(reqId)}`, { apiKey: key });
    if (!detailRes.ok && detailRes.status === 404) {
      await new Promise((r) => setTimeout(r, 250));
      detailRes = await apiJson(`/api/v1/admin/traces/${encodeURIComponent(reqId)}`, { apiKey: key });
    }
    if (detailRes.ok) {
      state.selectedRequestId = reqId;
      state.selectedTrace = detailRes.data;
    }
  }
  renderTracePanel();
}

/* Tickets & Feedback Data */
async function refreshTicketsAndFeedback() {
  const useAdmin = state.ticketScope === "admin" && state.adminMode;
  const path = useAdmin ? "/api/v1/admin/tickets" : "/api/v1/tickets";
  const key = useAdmin ? adminApiKey() : activeApiKey();

  const [ticketsRes, summaryRes] = await Promise.all([
    key ? apiJson(path, { apiKey: key }) : Promise.resolve({ ok: false, status: 401, data: null }),
    state.adminMode
      ? apiJson("/api/v1/feedback/summary", { apiKey: adminApiKey() })
      : Promise.resolve({ ok: false, status: 403, data: null }),
  ]);

  if (ticketsRes.ok && Array.isArray(ticketsRes.data)) {
    state.tickets = ticketsRes.data;
    const openCount = state.tickets.filter((t) => t.status === "open").length;
    const badge = document.getElementById("tickets-tab-badge");
    badge.textContent = String(openCount);
    badge.classList.toggle("hidden", openCount === 0);
  } else {
    state.tickets = [];
  }

  state.feedbackSummary = summaryRes.ok ? summaryRes.data : null;
  renderTicketsPanel(ticketsRes.ok ? null : ticketsRes.status);
}

/* Rendering: Scenarios */
function renderScenarios() {
  const bar = document.getElementById("scenario-list");
  bar.innerHTML = INTERVIEW_SCENARIOS.map(
    (s) => `
      <button type="button" class="scenario-chip" data-scenario="${s.id}" title="${escapeHtml(s.desc)}">
        <span class="scenario-dot" style="background:${s.color}"></span>
        ${escapeHtml(s.shortBadge || s.badge)}
      </button>
    `
  ).join("");

  const grid = document.getElementById("empty-scenario-grid");
  if (grid) {
    grid.innerHTML = INTERVIEW_SCENARIOS.map(
      (s) => `
        <button type="button" class="scenario-card" data-scenario="${s.id}">
          <div class="scenario-card-top">
            <span class="scenario-card-title">${escapeHtml(s.badge)}</span>
            <span class="pill pill-neutral">${escapeHtml(DEMO_ROLES[s.role].label.split(" ")[0])}</span>
          </div>
          <div class="scenario-card-desc">${escapeHtml(s.desc)}</div>
          <div class="scenario-card-q">${escapeHtml(s.question)}</div>
        </button>
      `
    ).join("");
  }
}

function triggerScenario(scenarioId) {
  const scenario = INTERVIEW_SCENARIOS.find((s) => s.id === scenarioId);
  if (!scenario || state.streaming) return;
  state.role = scenario.role;
  state.threadId = makeThreadId();
  syncControls();
  switchTab("trace");
  sendQuestion(scenario.question);
}

/* Rendering: Chat */
function renderChat() {
  const container = document.getElementById("chat-messages");
  if (!state.messages.length) {
    container.innerHTML = `
      <div id="empty-state" class="empty-state">
        <div class="empty-head">
          <h3>左右分屏对照：对外安全脱敏 × 对内可观测审计</h3>
          <p>
            左侧严格模拟业务员工通过 <code>POST /api/v1/query/stream</code> 获取脱敏结果（绝不暴露受限文档存在性或内部提示词）；
            右侧在管理员鉴权下实时拉取 <code>audit.db</code>，完整呈现 V3 路由决策、Decimal 精确计算、四类拒答归因与 HITL 工单闭环。
          </p>
        </div>
        <div id="empty-scenario-grid" class="empty-scenario-grid"></div>
        <div class="disclaimer-line">
          虚构教学数据（鑫存半导体 16 篇制度 / 49 切片）· 系统严格只读，不声称已执行放行、停机、审批或付款。
        </div>
      </div>
    `;
    renderScenarios();
    return;
  }

  container.innerHTML = state.messages
    .map((m) => {
      if (m.kind === "user") {
        return `
          <div class="msg-row msg-user">
            <div class="msg-meta">
              <span>${escapeHtml(m.roleLabel)}</span>
              <span>·</span>
              <span class="mono">${escapeHtml(m.threadId)}</span>
            </div>
            <div class="msg-bubble-user">${escapeHtml(m.text)}</div>
          </div>
        `;
      }

      const isSelected = m.requestId && m.requestId === state.selectedRequestId;
      const statusLabel = STATUS_LABELS[m.status] || m.status;
      const stageHtml = m.stageText
        ? `<div class="sse-stage-bar"><span class="spinner"></span><span>SSE 实时阶段：${escapeHtml(m.stageText)}</span></div>`
        : "";

      let quickReplyText = "";
      if (m.status === "need_clarification") {
        const slots = m.missingSlots || [];
        const ans = m.answerText || "";
        if (slots.includes("unit_price") || ans.includes("单价")) quickReplyText = "含税单价200元";
        else if (slots.includes("station_days") || ans.includes("驻厂天数")) quickReplyText = "确认驻厂3天";
        else if (slots.includes("fab") || ans.includes("厂区")) quickReplyText = "属于 FAB1 厂区";
        else if (slots.includes("wafer_type") || ans.includes("片型")) quickReplyText = "是工程片";
      }

      const missingHtml =
        m.missingSlots && m.missingSlots.length
          ? `
            <div class="callout-banner callout-clarify">
              <div class="slot-pills">
                <strong>缺失业务参数：</strong>
                ${m.missingSlots
                  .map(
                    (s) =>
                      `<code class="pill pill-need_clarification">${escapeHtml(s)}${SLOT_LABELS[s] ? ` (${escapeHtml(SLOT_LABELS[s])})` : ""}</code>`
                  )
                  .join("")}
              </div>
              ${
                quickReplyText
                  ? `<button type="button" class="btn btn-subtle btn-xs quick-reply-btn" data-role="${escapeHtml(m.roleKey || "staff")}" data-thread="${escapeHtml(m.threadId)}" data-reply="${escapeHtml(quickReplyText)}">同会话一键续答：${escapeHtml(quickReplyText)} →</button>`
                  : ""
              }
            </div>
          `
          : "";

      const ticketHtml = m.ticketId
        ? `
          <div class="callout-banner callout-escalate">
            <div>
              <strong>已创建脱敏转人工工单：</strong>
              <code class="mono">${escapeHtml(m.ticketId)}</code>
            </div>
            <button type="button" class="btn btn-subtle btn-xs goto-tickets-btn">去右侧工单台管理员结单 →</button>
          </div>
        `
        : "";

      const rejectHintHtml =
        m.status === "rejected"
          ? `
            <div class="callout-banner callout-reject">
              <span><strong>对外安全掩码生效：</strong>用户侧仅见统一拒答，不泄露文档是否存在或权限归因；请在右侧「Trace 透视」查看管理员内部归因。</span>
            </div>
          `
          : "";

      const citationsHtml =
        m.citations && m.citations.length
          ? `
            <div class="citations-block">
              <button type="button" class="citations-toggle" data-toggle-cite="${escapeHtml(m.id)}">
                ${m.citationsOpen ? "▾" : "▸"} 制度原文引用溯源（${m.citations.length} 条，无权文档号已脱敏）
              </button>
              ${
                m.citationsOpen
                  ? `<div class="citations-list">
                      ${m.citations
                        .map(
                          (c) => `
                        <div class="citation-item ${m.highlightedRef === c.ref_id ? "highlighted" : ""}" data-cite-box="${escapeHtml(m.id)}-${c.ref_id}">
                          <div class="citation-head">
                            <span class="citation-title">[${c.ref_id}] ${escapeHtml(c.doc_id)} · ${escapeHtml(c.version)} · ${escapeHtml(c.section)}</span>
                            <span class="citation-loc">${escapeHtml(c.location)}</span>
                          </div>
                          <pre class="citation-quote">${escapeHtml(c.quote)}</pre>
                        </div>
                      `
                        )
                        .join("")}
                    </div>`
                  : ""
              }
            </div>
          `
          : "";

      const feedbackFormHtml = m.feedbackOpen
        ? `
          <form class="feedback-form" data-feedback-form="${escapeHtml(m.id)}">
            <div class="feedback-form-row">
              <select name="resolved" class="select-input">
                <option value="true">已解决</option>
                <option value="false">未解决</option>
              </select>
              <select name="rating" class="select-input">
                <option value="5">5 分 · 非常准确</option>
                <option value="4">4 分 · 较满意</option>
                <option value="3">3 分 · 一般</option>
                <option value="2">2 分 · 欠佳</option>
                <option value="1">1 分 · 不可用</option>
              </select>
              <select name="feedback_type" class="select-input">
                <option value="accurate">准确 (accurate)</option>
                <option value="inaccurate">不准确 (inaccurate)</option>
                <option value="missing_citation">缺引用 (missing_citation)</option>
                <option value="wrong_refusal">误拒答 (wrong_refusal)</option>
                <option value="slow">响应慢 (slow)</option>
                <option value="other">其他 (other)</option>
              </select>
            </div>
            <div class="feedback-form-row">
              <input name="comment" type="text" class="text-input" placeholder="补充简短反馈备注（可选）" />
              <button type="submit" class="btn btn-primary btn-xs">提交反馈</button>
            </div>
          </form>
        `
        : "";

      const footerHtml = m.requestId
        ? `
          <div class="msg-footer">
            <div class="feedback-actions">
              ${
                m.feedbackDone
                  ? `<span class="pill pill-answered">已提交用户反馈</span>`
                  : `<button type="button" class="btn btn-ghost btn-xs toggle-feedback-btn" data-msg-id="${escapeHtml(m.id)}">提交评价反馈</button>`
              }
            </div>
            <button type="button" class="btn btn-ghost btn-xs inspect-trace-btn" data-req-id="${escapeHtml(m.requestId)}">
              在右侧透视 Trace (${escapeHtml(shortId(m.requestId))}) →
            </button>
          </div>
          ${feedbackFormHtml}
        `
        : "";

      return `
        <div class="msg-row">
          <div class="msg-card-assistant ${isSelected ? "selected" : ""}" data-select-req="${escapeHtml(m.requestId || "")}">
            <div class="msg-card-head">
              <div class="msg-card-head-left">
                <span class="pill pill-${escapeHtml(m.status)}">${escapeHtml(statusLabel)}</span>
                <span class="mono" style="font-size:11px;color:var(--text-muted)">${escapeHtml(m.threadId)}</span>
              </div>
              <div class="msg-card-head-right">
                ${m.requestId ? `<code class="mono" style="font-size:11px;color:var(--text-muted)">${escapeHtml(shortId(m.requestId))}</code>` : ""}
              </div>
            </div>
            ${stageHtml}
            <div class="answer-body">${renderAnswerHtml(m.answerText, m.id)}</div>
            ${missingHtml}
            ${ticketHtml}
            ${rejectHintHtml}
            ${citationsHtml}
            ${footerHtml}
          </div>
        </div>
      `;
    })
    .join("");
}

function scrollChatBottom() {
  const el = document.getElementById("chat-messages");
  el.scrollTop = el.scrollHeight;
}

/* Rendering: Tab 1 (Admin Trace Inspector) */
function renderNodePill(node) {
  let cls = "node-pill";
  if (node === "post_reject_audit" || node === "evidence_gate") cls += " node-guard";
  else if (node === "route_request") cls += " node-route";
  else if (node === "tool_exec" || node === "expand_references") cls += " node-tool";
  return `<span class="${cls}">${escapeHtml(node)}</span>`;
}

function renderToolCall(call) {
  const name = call.tool_name || "unknown";
  if (name === "calculate" && call.result && Array.isArray(call.result.results)) {
    const items = call.result.results
      .map(
        (r) => `
        <div class="calc-row">
          <span>${escapeHtml(r.label ? `${r.label}: ` : "")}${escapeHtml(r.expression || "")}</span>
          <span class="calc-result">= ${escapeHtml(r.rounded ?? r.value ?? r.error ?? "")}${r.inexact ? " (四舍五入)" : ""}</span>
        </div>
      `
      )
      .join("");
    return `
      <div class="tool-item">
        <div class="tool-head">
          <span class="pill pill-v1">Decimal AST 计算器 · calculate</span>
          <span class="mono" style="font-size:11px;color:var(--text-muted)">${call.result.results.length} 条精确计算</span>
        </div>
        ${items}
      </div>
    `;
  }
  return `
    <div class="tool-item">
      <div class="tool-head">
        <span class="pill pill-v2">${escapeHtml(name)}</span>
      </div>
      <pre class="json-pre">${escapeHtml(JSON.stringify({ arguments: call.arguments, result: call.result }, null, 2))}</pre>
    </div>
  `;
}

function renderSignalMeter(label, value, danger = false) {
  if (value === undefined || value === null || value === "") return "";
  const num = Number(value);
  const pct = Number.isFinite(num) ? Math.max(0, Math.min(100, Math.round(num * 100))) : 0;
  return `
    <div class="signal-item">
      <div class="signal-name">${escapeHtml(label)}</div>
      <div class="signal-val">${Number.isFinite(num) ? num.toFixed(3) : escapeHtml(value)}</div>
      <div class="meter-track"><div class="meter-fill ${danger ? "danger" : ""}" style="width:${pct}%"></div></div>
    </div>
  `;
}

function renderTracePanel() {
  const root = document.getElementById("trace-content");
  if (!state.adminMode) {
    root.innerHTML = `
      <div class="notice-box">
        <strong>当前处于纯用户视角（权限隔离验证）</strong>
        <p>普通业务身份无权读取 <code>/api/v1/admin/traces</code>，服务端强制返回 HTTP 403。开启顶部「管理员工程透视」可切换管理员密钥查看内部审计轨迹。</p>
        <button id="test-rbac-403-btn" type="button" class="btn btn-subtle">现场实测普通员工越权调审计接口 (预期 403)</button>
        <div id="rbac-test-output" class="rbac-result hidden"></div>
      </div>
    `;
    return;
  }

  const t = state.selectedTrace;
  if (!t) {
    root.innerHTML = `
      <div class="notice-box">
        <strong>等待选择或产生审计轨迹</strong>
        <p>点击左侧任意「面试演示剧本」或发送问题后，此处实时展示 V3 路由决策、LangGraph 节点流、Decimal 计算明细、四类内部拒答归因与 Token/延迟分布。</p>
        <button id="reload-traces-btn" type="button" class="btn btn-subtle">从 audit.db 加载历史轨迹</button>
      </div>
    `;
    return;
  }

  const sig = t.evidence_signals || {};
  const route = t.route_taken || sig.final_route || "unknown";
  const routeText =
    route === "v1"
      ? "v1 · 零工具快路径"
      : route === "v2"
        ? "v2 · 按需工具编排"
        : route === "reject"
          ? "reject · 前置安全拦截"
          : route;
  const reasons = String(sig.router_reasons || "")
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);
  const toolsAttached = sig.tools_schema_attached;
  const tok = t.token_usage || {};
  const lat = t.latency_ms || {};
  const reasonLabel = REASON_LABELS[t.internal_reason] || t.internal_reason;

  const recentHtml = state.recentTraces.length
    ? `
      <div class="card">
        <div class="card-title">
          <span>最近审计记录 (SQLite WAL · audit.db)</span>
          <button id="reload-traces-btn" type="button" class="btn btn-ghost btn-xs">刷新</button>
        </div>
        <div class="trace-list">
          ${state.recentTraces
            .map(
              (item) => `
            <button type="button" class="trace-row-btn ${item.request_id === t.request_id ? "active" : ""}" data-load-trace="${escapeHtml(item.request_id)}">
              <div class="trace-row-left">
                <span class="pill pill-${escapeHtml(item.route_taken)}">${escapeHtml(item.route_taken || "—")}</span>
                <span class="pill pill-${escapeHtml(item.status)}">${escapeHtml(STATUS_LABELS[item.status] || item.status)}</span>
                <span class="mono" style="font-size:11px;color:var(--text-secondary)">${escapeHtml(item.user_id)}</span>
                ${item.internal_reason ? `<span class="pill pill-neutral">${escapeHtml(item.internal_reason)}</span>` : ""}
              </div>
              <div class="trace-row-right">${fmtNum(item.token_usage?.total_tokens ?? 0)} tok · ${fmtTime(item.created_at)}</div>
            </button>
          `
            )
            .join("")}
        </div>
      </div>
    `
    : "";

  root.innerHTML = `
    <div class="card">
      <div class="card-title">
        <span>V3 路由决策与工具按需挂载</span>
        <code class="mono" style="font-size:11px;color:var(--text-muted)">${escapeHtml(shortId(t.request_id))}</code>
      </div>
      <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;margin-bottom:8px;">
        <span class="pill pill-${escapeHtml(route)}">${escapeHtml(routeText)}</span>
        <span class="pill ${toolsAttached ? "pill-v2" : "pill-v1"}">
          ${toolsAttached ? "已挂载工具 Schema" : "零工具 Schema（0 工具税）"}
        </span>
        <span class="pill pill-neutral">用户：${escapeHtml(t.user_id)}</span>
        <span class="pill pill-neutral">步数：${t.steps}</span>
      </div>
      <div style="font-size:11.5px;color:var(--text-secondary);display:flex;flex-direction:column;gap:5px;">
        <div>
          <strong>触发路由信号：</strong>
          ${
            reasons.length
              ? reasons
                  .map((r) => `<span class="pill pill-neutral">${escapeHtml(ROUTE_REASON_LABELS[r] || r)}</span>`)
                  .join(" ")
              : `<span class="pill pill-neutral">未进入路由（证据门槛前置拦截）</span>`
          }
        </div>
        <div>
          <strong>实际挂载工具：</strong>
          ${
            t.mounted_tools && t.mounted_tools.length
              ? t.mounted_tools.map((tool) => `<code class="pill pill-v2">${escapeHtml(tool)}</code>`).join(" ")
              : `<span class="pill ${route === "reject" ? "pill-reject" : "pill-v1"}">${route === "reject" ? "无（未进入生成阶段）" : "无（纯检索生成）"}</span>`
          }
        </div>
      </div>
    </div>

    <div class="card">
      <div class="card-title">
        <span>成本与分阶段延迟</span>
        <span class="mono" style="font-size:11px;color:var(--text-muted)">LLM 调用 ${t.llm_calls} 次</span>
      </div>
      <div class="kpi-grid">
        <div class="kpi-box">
          <div class="kpi-label">总 Token 消耗</div>
          <div class="kpi-value">${fmtNum(tok.total_tokens ?? 0)}</div>
          <div class="kpi-sub">In ${fmtNum(tok.prompt_tokens ?? 0)} · Out ${fmtNum(tok.completion_tokens ?? 0)} · Think ${fmtNum(tok.reasoning_tokens ?? 0)}</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">端到端延迟</div>
          <div class="kpi-value">${fmtMs(lat.total_ms)}</div>
          <div class="kpi-sub">检索 ${fmtMs(lat.retrieval_ms)} · 生成 ${fmtMs(lat.generation_ms)} · 审计 ${fmtMs(lat.audit_ms)}</div>
        </div>
      </div>
    </div>

    <div class="card">
      <div class="card-title"><span>LangGraph 执行轨迹 (${(t.node_trace || []).length} 节点)</span></div>
      <div class="node-flow">
        ${(t.node_trace || []).map((n, i) => `${i > 0 ? '<span class="node-arrow">→</span>' : ""}${renderNodePill(n)}`).join("")}
      </div>
    </div>

    <div class="card">
      <div class="card-title">
        <span>安全护栏与内部归因（仅管理员可见）</span>
        ${t.internal_reason ? `<span class="pill pill-${escapeHtml(t.internal_reason)}">${escapeHtml(reasonLabel)}</span>` : `<span class="pill pill-answered">正常放行</span>`}
      </div>
      <div class="signal-grid">
        ${renderSignalMeter("授权池最高余弦 (auth_max_cosine)", sig.auth_max_cosine, false)}
        ${renderSignalMeter("授权池词覆盖 (auth_max_coverage)", sig.auth_max_coverage, false)}
        ${renderSignalMeter("受限池探针余弦 (denied_max_cosine)", sig.denied_max_cosine, true)}
        ${renderSignalMeter("受限-授权余弦差 (cos_margin)", sig.cos_margin, true)}
        <div class="signal-item">
          <div class="signal-name">证据门槛 / 探针来源</div>
          <div class="signal-val">${sig.gate_allow === false ? "拦截" : "放行"} · ${escapeHtml(sig.probe_source || "none")}</div>
        </div>
        <div class="signal-item">
          <div class="signal-name">无权文档号脱敏计数</div>
          <div class="signal-val">${fmtNum(sig.redacted_doc_ids_count ?? 0)} 处</div>
        </div>
      </div>
    </div>

    ${
      t.tool_calls && t.tool_calls.length
        ? `<div class="card">
            <div class="card-title"><span>工具调用明细 (${t.tool_calls.length} 次)</span></div>
            ${t.tool_calls.map(renderToolCall).join("")}
          </div>`
        : ""
    }

    ${
      t.retrieved_chunks && t.retrieved_chunks.length
        ? `<div class="card">
            <div class="card-title"><span>ACL 授权后命中切片 (${t.retrieved_chunks.length} 片)</span></div>
            <table class="chunk-table">
              <thead><tr><th>切片 ID</th><th>文档 ID</th><th>融合分</th></tr></thead>
              <tbody>
                ${t.retrieved_chunks
                  .map(
                    (c) => `<tr>
                      <td class="mono">${escapeHtml(c.chunk_id)}</td>
                      <td class="mono">${escapeHtml(c.doc_id)}</td>
                      <td class="mono">${Number(c.score ?? 0).toFixed(4)}</td>
                    </tr>`
                  )
                  .join("")}
              </tbody>
            </table>
          </div>`
        : ""
    }

    ${recentHtml}
  `;
}

/* Rendering: Tab 2 (HITL Tickets & Feedback) */
function renderTicketsPanel(errorStatus = null) {
  const root = document.getElementById("tickets-content");
  const canResolve = state.ticketScope === "admin" && state.adminMode;

  let ticketsHtml = "";
  if (errorStatus === 401 || errorStatus === 403) {
    ticketsHtml = `
      <div class="notice-box">
        <strong>鉴权限制（HTTP ${errorStatus}）</strong>
        <p>${errorStatus === 403 ? "当前身份无权查看租户全量工单，请切换至「我的工单」或开启顶部管理员工程透视。" : "请先配置有效 X-API-Key。"}</p>
      </div>
    `;
  } else if (!state.tickets.length) {
    ticketsHtml = `
      <div class="notice-box">
        <strong>暂无转人工工单</strong>
        <p>点击左侧「HITL 转人工 + 工单结单」演示剧本，触发系统自动创建脱敏工单并在此演示管理员结单回流。</p>
      </div>
    `;
  } else {
    ticketsHtml = state.tickets
      .slice()
      .reverse()
      .map((tk) => {
        const resolveBlock =
          tk.status === "open" && canResolve
            ? `
              <form class="resolve-form" data-resolve-ticket="${escapeHtml(tk.ticket_id)}">
                <textarea name="resolution_note" required placeholder="输入管理员人工处置结论（系统自动脱敏受限文档号）…">经行政与制度负责人核定，未列明城市按审批单据实核销，待下版制度修订纳入。</textarea>
                <div class="resolve-row">
                  <select name="suggested_category" class="select-input">
                    <option value="refusal_out_of_scope">超出范围/缺字典 (refusal_out_of_scope)</option>
                    <option value="clarification_multi_turn">多轮追问 (clarification_multi_turn)</option>
                    <option value="multi_hop_calc">跨文档计算 (multi_hop_calc)</option>
                    <option value="version_conflict">版本冲突 (version_conflict)</option>
                    <option value="acl_security">权限安全 (acl_security)</option>
                    <option value="single_hop_code">单跳规范 (single_hop_code)</option>
                  </select>
                  <label style="font-size:11.5px;display:inline-flex;align-items:center;gap:4px;color:var(--text-secondary);">
                    <input type="checkbox" name="export_candidate_case" checked />
                    导出候选回归草稿
                  </label>
                </div>
                <div>
                  <button type="submit" class="btn btn-primary btn-xs">管理员确认结单</button>
                </div>
              </form>
            `
            : tk.status === "resolved"
              ? `
                <div class="resolved-box">
                  <div><strong>已由 ${escapeHtml(tk.resolved_by || "admin")} 结单：</strong>${escapeHtml(tk.resolution_note || "")}</div>
                  ${
                    tk.candidate_case_id
                      ? `<div class="mono" style="margin-top:4px;font-size:11px;">候选回归草稿：${escapeHtml(tk.candidate_case_id)} (pending_human_review → candidate_cases.jsonl)</div>`
                      : ""
                  }
                </div>
              `
              : "";

        return `
          <div class="ticket-card">
            <div class="ticket-head">
              <div>
                <code class="mono" style="font-weight:700;font-size:12px;">${escapeHtml(tk.ticket_id)}</code>
                <span class="pill pill-${escapeHtml(tk.status)}" style="margin-left:5px;">${tk.status === "open" ? "待处理 open" : "已结单 resolved"}</span>
              </div>
              <span class="mono" style="font-size:11px;color:var(--text-muted)">${escapeHtml(tk.user_id)} · ${fmtTime(tk.created_at)}</span>
            </div>
            <div class="ticket-query">${escapeHtml(tk.user_query)}</div>
            <div class="ticket-summary">
              <div><strong>转人工原因：</strong>${escapeHtml(tk.reason)}</div>
              <div style="margin-top:3px;"><strong>脱敏摘要：</strong>${escapeHtml(tk.safe_summary)}</div>
            </div>
            ${resolveBlock}
          </div>
        `;
      })
      .join("");
  }

  const fb = state.feedbackSummary;
  const fbHtml = fb
    ? `
      <div class="card card-subtle">
        <div class="card-title">
          <span>用户反馈只读汇总 (/api/v1/feedback/summary)</span>
          <span class="pill pill-neutral">绝不自动改写路由</span>
        </div>
        <div class="kpi-grid">
          <div class="kpi-box">
            <div class="kpi-label">累计反馈 / 解决率</div>
            <div class="kpi-value">${fmtNum(fb.total)} 条 · ${fb.resolved_rate !== null ? `${Math.round(fb.resolved_rate * 100)}%` : "—"}</div>
          </div>
          <div class="kpi-box">
            <div class="kpi-label">平均评分</div>
            <div class="kpi-value">${fb.avg_rating !== null ? `${fb.avg_rating.toFixed(2)} / 5` : "—"}</div>
          </div>
        </div>
        ${
          Object.keys(fb.by_type || {}).length
            ? `<div style="margin-top:8px;display:flex;gap:5px;flex-wrap:wrap;">
                ${Object.entries(fb.by_type)
                  .map(([k, v]) => `<span class="pill pill-neutral">${escapeHtml(k)}: ${v}</span>`)
                  .join("")}
              </div>`
            : ""
        }
      </div>
    `
    : "";

  root.innerHTML = `${fbHtml}${ticketsHtml}`;
}

/* Rendering: Tab 3 (Ablation & Blind Test Benchmarks) */
function renderBenchmarksPanel() {
  const root = document.getElementById("benchmarks-content");
  const renderCellLines = (val) => {
    const m = String(val).match(/^([^(]+?)\s*(\([^)]+\))$/);
    if (!m) return escapeHtml(val);
    return `<div>${escapeHtml(m[1])}</div><div style="font-size:10px;color:var(--text-muted);font-weight:400;">${escapeHtml(m[2])}</div>`;
  };

  const renderTable = (rows) => `
    <div class="bench-table-wrap">
      <table class="bench-table">
        <thead>
          <tr>
            <th>版本 / 能力</th>
            <th>通过率</th>
            <th>泄露/归因</th>
            <th>路由/降级</th>
            <th>均 Token</th>
            <th>成功成本</th>
          </tr>
        </thead>
        <tbody>
          ${rows
            .map(
              (r) => `
            <tr class="${r.highlight ? "row-highlight" : ""}">
              <td>
                <div>${escapeHtml(r.stage)}</div>
                <div style="font-size:10px;color:var(--text-muted);font-weight:400;line-height:1.3;">${escapeHtml(r.desc)}</div>
              </td>
              <td>${renderCellLines(r.pass)}</td>
              <td><div>${escapeHtml(r.leakFree)}</div><div style="font-size:10px;color:var(--text-muted);font-weight:400;">${escapeHtml(r.aclAttr)}</div></td>
              <td>${escapeHtml(r.route)}</td>
              <td>${renderCellLines(r.avgTok)}</td>
              <td>${renderCellLines(r.costPerOk)}</td>
            </tr>
          `
            )
            .join("")}
        </tbody>
      </table>
    </div>
  `;

  root.innerHTML = `
    <div class="kpi-grid">
      ${BENCHMARK_DATA.heroKpis
        .map(
          (k) => `
        <div class="kpi-box">
          <div class="kpi-label">${escapeHtml(k.label)}</div>
          <div class="kpi-value" style="font-size:15px;">${escapeHtml(k.value)}</div>
          <div class="kpi-sub">${escapeHtml(k.sub)}</div>
        </div>
      `
        )
        .join("")}
    </div>

    <div class="card">
      <div class="card-title">
        <span>Dev 28 题单变量消融演进（同条件实测日志）</span>
      </div>
      ${renderTable(BENCHMARK_DATA.devRows)}
    </div>

    <div class="card">
      <div class="card-title">
        <span>Blind 24 题一次性未见盲测（冻结算法，零调参）</span>
      </div>
      ${renderTable(BENCHMARK_DATA.blindRows)}
    </div>

    <div class="card">
      <div class="card-title"><span>被实验证伪或主动关闭的方案（架构取舍依据）</span></div>
      <div class="finding-list">
        ${BENCHMARK_DATA.falsified
          .map(
            (f) => `
          <div class="finding-item">
            <strong>${escapeHtml(f.title)}</strong>
            <span>${escapeHtml(f.detail)}</span>
          </div>
        `
          )
          .join("")}
      </div>
    </div>

    <div class="card">
      <div class="card-title"><span>盲测暴露的诚实限制与 V4 演进方向</span></div>
      <div class="finding-list">
        ${BENCHMARK_DATA.honestGaps
          .map(
            (g) => `
          <div class="finding-item warn">
            <strong>${escapeHtml(g.title)}</strong>
            <span>${escapeHtml(g.detail)}</span>
          </div>
        `
          )
          .join("")}
      </div>
    </div>
  `;
}

/* UI Sync & Tab Switching */
function syncControls() {
  document.getElementById("role-select").value = state.role;
  const customInput = document.getElementById("custom-key-input");
  customInput.classList.toggle("hidden", state.role !== "custom");
  document.getElementById("thread-id-badge").textContent = state.threadId;
  document.getElementById("admin-mode-toggle").checked = state.adminMode;
  const info = roleDisplay();
  document.getElementById("composer-role-hint").textContent = `当前身份：${info.label} · ${info.scope}`;
}

function updateSendButton() {
  const btn = document.getElementById("send-btn");
  const label = document.getElementById("send-btn-label");
  btn.disabled = state.streaming;
  label.textContent = state.streaming ? "流式响应中…" : "发送 (SSE)";
}

function switchTab(tabName) {
  state.activeTab = tabName;
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    const active = btn.dataset.tab === tabName;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", String(active));
  });
  document.querySelectorAll(".tab-panel").forEach((panel) => {
    panel.classList.toggle("active", panel.id === `tab-${tabName}`);
  });
  if (tabName === "trace") refreshTraces();
  if (tabName === "tickets") refreshTicketsAndFeedback();
}

/* Event Bindings */
function bindEvents() {
  document.getElementById("health-pill").addEventListener("click", () => {
    fetchHealth();
    showToast("已刷新服务健康状态");
  });

  document.getElementById("role-select").addEventListener("change", (e) => {
    state.role = e.target.value;
    syncControls();
    if (state.activeTab === "tickets") refreshTicketsAndFeedback();
  });

  document.getElementById("custom-key-input").addEventListener("input", (e) => {
    state.customKey = e.target.value;
  });

  document.getElementById("new-thread-btn").addEventListener("click", () => {
    state.threadId = makeThreadId();
    syncControls();
    showToast(`已切换新会话：${state.threadId}`);
  });

  document.getElementById("admin-mode-toggle").addEventListener("change", (e) => {
    state.adminMode = e.target.checked;
    if (state.adminMode) {
      refreshTraces();
      refreshTicketsAndFeedback();
    } else {
      renderTracePanel();
      if (state.activeTab === "tickets") refreshTicketsAndFeedback();
    }
  });

  document.getElementById("clear-chat-btn").addEventListener("click", () => {
    state.messages = [];
    state.threadId = makeThreadId();
    syncControls();
    renderChat();
  });

  document.addEventListener("click", async (e) => {
    const scenarioBtn = e.target.closest("[data-scenario]");
    if (scenarioBtn) {
      triggerScenario(scenarioBtn.dataset.scenario);
      return;
    }

    const citeRef = e.target.closest(".cite-ref");
    if (citeRef) {
      e.stopPropagation();
      const msg = state.messages.find((m) => m.id === citeRef.dataset.msgId);
      if (msg) {
        msg.citationsOpen = true;
        msg.highlightedRef = Number(citeRef.dataset.refId);
        renderChat();
        const box = document.querySelector(`[data-cite-box="${CSS.escape(msg.id)}-${msg.highlightedRef}"]`);
        box?.scrollIntoView({ behavior: "smooth", block: "nearest" });
      }
      return;
    }

    const toggleCite = e.target.closest("[data-toggle-cite]");
    if (toggleCite) {
      e.stopPropagation();
      const msg = state.messages.find((m) => m.id === toggleCite.dataset.toggleCite);
      if (msg) {
        msg.citationsOpen = !msg.citationsOpen;
        renderChat();
      }
      return;
    }

    const quickReply = e.target.closest(".quick-reply-btn");
    if (quickReply) {
      e.stopPropagation();
      if (quickReply.dataset.role) state.role = quickReply.dataset.role;
      state.threadId = quickReply.dataset.thread;
      syncControls();
      sendQuestion(quickReply.dataset.reply);
      return;
    }

    const gotoTickets = e.target.closest(".goto-tickets-btn");
    if (gotoTickets) {
      e.stopPropagation();
      state.ticketScope = state.adminMode ? "admin" : "mine";
      document.getElementById("tickets-scope-admin").classList.toggle("active", state.ticketScope === "admin");
      document.getElementById("tickets-scope-mine").classList.toggle("active", state.ticketScope === "mine");
      switchTab("tickets");
      return;
    }

    const toggleFeedback = e.target.closest(".toggle-feedback-btn");
    if (toggleFeedback) {
      e.stopPropagation();
      const msg = state.messages.find((m) => m.id === toggleFeedback.dataset.msgId);
      if (msg) {
        msg.feedbackOpen = !msg.feedbackOpen;
        renderChat();
      }
      return;
    }

    const inspectBtn = e.target.closest(".inspect-trace-btn");
    if (inspectBtn) {
      e.stopPropagation();
      state.selectedRequestId = inspectBtn.dataset.reqId;
      renderChat();
      switchTab("trace");
      await refreshTraces(state.selectedRequestId);
      return;
    }

    const selectCard = e.target.closest("[data-select-req]");
    if (selectCard && selectCard.dataset.selectReq && !e.target.closest("form, button, input, select, textarea")) {
      state.selectedRequestId = selectCard.dataset.selectReq;
      renderChat();
      if (state.adminMode) {
        await refreshTraces(state.selectedRequestId);
      }
      return;
    }

    const traceRow = e.target.closest("[data-load-trace]");
    if (traceRow) {
      await refreshTraces(traceRow.dataset.loadTrace);
      return;
    }

    if (e.target.closest("#reload-traces-btn")) {
      await refreshTraces();
      showToast("已刷新审计轨迹");
      return;
    }

    if (e.target.closest("#test-rbac-403-btn")) {
      const res = await apiJson("/api/v1/admin/traces", { apiKey: DEMO_ROLES.staff.key });
      const box = document.getElementById("rbac-test-output");
      if (box) {
        box.classList.remove("hidden");
        box.textContent = `GET /api/v1/admin/traces (X-API-Key: cxsim-staff-key)\n→ HTTP ${res.status} ${JSON.stringify(res.data)}`;
      }
    }
  });

  document.addEventListener("submit", async (e) => {
    const fbForm = e.target.closest("[data-feedback-form]");
    if (fbForm) {
      e.preventDefault();
      const msg = state.messages.find((m) => m.id === fbForm.dataset.feedbackForm);
      if (!msg || !msg.requestId) return;
      const fd = new FormData(fbForm);
      const body = {
        request_id: msg.requestId,
        resolved: fd.get("resolved") === "true",
        rating: Number(fd.get("rating")),
        feedback_type: String(fd.get("feedback_type")),
        comment: String(fd.get("comment") || ""),
      };
      if (msg.ticketId) body.ticket_id = msg.ticketId;
      const key = msg.roleKey && DEMO_ROLES[msg.roleKey] ? DEMO_ROLES[msg.roleKey].key : activeApiKey();
      const res = await apiJson("/api/v1/feedback", { method: "POST", apiKey: key, body });
      if (res.ok) {
        msg.feedbackOpen = false;
        msg.feedbackDone = true;
        renderChat();
        showToast("已记录用户反馈（只读统计，不改写路由）");
        if (state.adminMode) refreshTicketsAndFeedback();
      } else {
        showToast(`反馈提交失败：HTTP ${res.status}`, true);
      }
      return;
    }

    const resolveForm = e.target.closest("[data-resolve-ticket]");
    if (resolveForm) {
      e.preventDefault();
      const ticketId = resolveForm.dataset.resolveTicket;
      const fd = new FormData(resolveForm);
      const body = {
        resolution_note: String(fd.get("resolution_note") || "").trim(),
        suggested_category: String(fd.get("suggested_category") || "refusal_out_of_scope"),
        export_candidate_case: fd.get("export_candidate_case") === "on",
      };
      if (!body.resolution_note) return;
      const res = await apiJson(`/api/v1/tickets/${encodeURIComponent(ticketId)}/resolve`, {
        method: "POST",
        apiKey: adminApiKey(),
        body,
      });
      if (res.ok) {
        showToast(`工单 ${ticketId} 已结单${res.data?.candidate_case_id ? `并导出草稿 ${res.data.candidate_case_id}` : ""}`);
        await refreshTicketsAndFeedback();
      } else {
        showToast(`结单失败：HTTP ${res.status} ${res.data?.detail || ""}`, true);
      }
    }
  });

  document.getElementById("chat-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const input = document.getElementById("question-input");
    const idem = document.getElementById("idempotency-input");
    const q = input.value;
    if (!q.trim() || state.streaming) return;
    input.value = "";
    const idemVal = idem.value;
    idem.value = "";
    sendQuestion(q, { idempotencyKey: idemVal });
  });

  document.getElementById("question-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      document.getElementById("chat-form").requestSubmit();
    }
  });

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  document.getElementById("tickets-scope-admin").addEventListener("click", () => {
    state.ticketScope = "admin";
    document.getElementById("tickets-scope-admin").classList.add("active");
    document.getElementById("tickets-scope-mine").classList.remove("active");
    refreshTicketsAndFeedback();
  });

  document.getElementById("tickets-scope-mine").addEventListener("click", () => {
    state.ticketScope = "mine";
    document.getElementById("tickets-scope-mine").classList.add("active");
    document.getElementById("tickets-scope-admin").classList.remove("active");
    refreshTicketsAndFeedback();
  });

  document.getElementById("refresh-tickets-btn").addEventListener("click", async () => {
    await refreshTicketsAndFeedback();
    showToast("已刷新工单与反馈汇总");
  });
}

/* Bootstrap */
async function init() {
  syncControls();
  renderScenarios();
  renderChat();
  renderBenchmarksPanel();
  bindEvents();
  await fetchHealth();
  if (state.adminMode) {
    await Promise.all([refreshTraces(), refreshTicketsAndFeedback()]);
  } else {
    renderTracePanel();
  }
}

init();
