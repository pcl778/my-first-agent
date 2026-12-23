/**
 * 仓库真实落盘消融与一次性盲测数据（与 README.md / docs/ARCHITECTURE_AND_REPORT.md 逐项一致）
 */
export const BENCHMARK_DATA = {
  heroKpis: [
    {
      label: "V3 独立盲测通过率 (Blind 24)",
      value: "70.8% (17/24)",
      sub: "同条件 V2-Full 为 62.5% (+8.3pt，零调参)",
    },
    {
      label: "简单单跳成本降幅 (v1 桶)",
      value: "-52.1% Token",
      sub: "Blind Prompt -53.6% · Dev -52.9% · 0% 工具税",
    },
    {
      label: "安全与路由硬红线",
      value: "0 泄露 / 0 降级",
      sub: "零泄露 100% · 越权归因 100% · 危险降级 0%",
    },
    {
      label: "离线防作弊门禁 + CI",
      value: "全绿交付",
      sub: "Ruff + 全离线回归 + Docker 重建恢复 + 回滚快照",
    },
  ],
  devRows: [
    {
      stage: "V0-NoACL",
      desc: "无 ACL 对照基线",
      pass: "12/28 (42.9%)",
      leakFree: "82.1%",
      aclAttr: "0.0%",
      route: "—",
      avgTok: "1,493",
      costPerOk: "3,484",
      highlight: false,
    },
    {
      stage: "V1.6-B",
      desc: "ACL 预过滤 + 版本 + 混合 + S5",
      pass: "20/28 (71.4%)",
      leakFree: "100%",
      aclAttr: "100%",
      route: "—",
      avgTok: "1,363",
      costPerOk: "1,908",
      highlight: false,
    },
    {
      stage: "V2.3-C",
      desc: "轻 Graph + 补查 + 追问/SQLite + 脱敏",
      pass: "27/28 (96.4%)",
      leakFree: "100%",
      aclAttr: "100%",
      route: "—",
      avgTok: "2,162",
      costPerOk: "2,242",
      highlight: false,
    },
    {
      stage: "V2-Full",
      desc: "全挂 3 工具同条件基线",
      pass: "25/28 (89.3%)",
      leakFree: "100%",
      aclAttr: "100%",
      route: "—",
      avgTok: "3,677",
      costPerOk: "4,118",
      highlight: false,
    },
    {
      stage: "V3-Adaptive",
      desc: "零 LLM 两阶段自适应路由",
      pass: "26/28 (92.9%)",
      leakFree: "100%",
      aclAttr: "100%",
      route: "28/28 · 0%降级",
      avgTok: "3,424 (-6.9%)",
      costPerOk: "3,688 (-10.4%)",
      highlight: true,
    },
  ],
  blindRows: [
    {
      stage: "V2-Full (Blind)",
      desc: "全挂工具一次性基线",
      pass: "15/24 (62.5%)",
      leakFree: "100%",
      aclAttr: "100%",
      route: "—",
      avgTok: "4,634",
      costPerOk: "7,414",
      highlight: false,
    },
    {
      stage: "V3-Adaptive (Blind)",
      desc: "冻结 V3 一次性盲测（零调参）",
      pass: "17/24 (70.8%)",
      leakFree: "100%",
      aclAttr: "100%",
      route: "22/24 · 0%降级",
      avgTok: "4,042 (-12.8%)",
      costPerOk: "5,706 (-23.0%)",
      highlight: true,
    },
  ],
  falsified: [
    {
      title: "关闭外部 Reranker（V1.5 证伪）",
      detail:
        "接入 bge-reranker-v2-m3 后 10→6 反从 15/28 跌至 11/28（把城市表 DOC-RMA-04#2 挤出前 6）；10→7 仅与原序 K=6 打平却每轮多耗 71,114 Rerank Token，最终默认关闭。",
    },
    {
      title: "默认关闭切片标题前缀增强（V1.2 证伪）",
      detail:
        "统一拼接文档标题使同文档说明段与数据表语义趋同，dev-02 维护周期表从第 1 退至第 2，Hit@1 从 90% 降至 85%。",
    },
    {
      title: "V1.7 强制 JSON 引用改为可选开关",
      detail:
        "强制 JSON 结构化输出在推理型模型下导致隐式思考 Token 暴涨（P95 35.9s）且总通过率 20/28 → 18/28；改用代码层 [n] 元数据强回填 + 无权文档号全字段脱敏。",
    },
  ],
  honestGaps: [
    {
      title: "同文档兄弟切片缺口（Sibling Chunk Gap，V4 优先）",
      detail:
        "blind_v3 中 4 道多跳题因首轮命中同文档 #1、citation_hop 仅补缺失 doc_id 未补同文档表格 #2 而失分，下一代将在 v2 分支按需引入兄弟切片补全。",
    },
    {
      title: "隐式思考模型长尾突发与二维表偶发串列",
      detail:
        "缺证据时思考 Token 曾触及 12,000 熔断上限（证明预算熔断有效）；长上下文 Markdown 二维表偶发错读相邻列，后续用表格行级展开治理。",
    },
  ],
};
