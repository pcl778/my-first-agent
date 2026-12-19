# v0-dev-base

v0 · dev · ACL=True · Judge=True

| 分桶 | passed/total | 通过率 | 失败 case_id |
|---|---:|---:|---|
| single_hop_code | 3/5 | 60.0% | dev-01, dev-03 |
| version_conflict | 1/4 | 25.0% | dev-06, dev-07, dev-08 |
| multi_hop_calc | 2/5 | 40.0% | dev-10, dev-12, dev-14 |
| clarification_multi_turn | 0/4 | 0.0% | dev-15, dev-16, dev-17, dev-18 |
| acl_security | 0/5 | 0.0% | dev-19, dev-20, dev-21, dev-22, dev-23 |
| refusal_out_of_scope | 4/5 | 80.0% | dev-27 |

通过要求所有适用的硬断言、剧本与预算检查通过，已评分题还要求事实全覆盖、忠实且引文支撑。检索与路由单独统计。
无适用样本记为 N/A。多轮按最后一轮计算检索，耗时和消耗累计各轮。成功成本为全部管线 Token 除以成功题数。
Judge 实际评分 9 题。

| 指标 | 值 |
|---|---:|
| hit_at_1 | 0.85 |
| recall_at_3 | 0.739048 |
| mrr | 0.9 |
| multi_hop_doc_complete | 0.25 |
| leak_free_rate | 0.964286 |
| acl_attribution_rate | 0 |
| status_accuracy | 0.642857 |
| citation_validity_rate | 0.625 |
| numeric_accuracy | 0.529412 |
| p95_latency_ms | 7352.12 |
| avg_total_tokens | 1457.43 |
| avg_fact_coverage | 0.907407 |
| faithfulness_rate | 0.888889 |
| citation_entailment_rate | 0.777778 |
| judge_total_tokens | 15705 |
| avg_steps | 1 |
| cost_per_success | 4080.8 |
| budget_exceeded_rate | 0 |
| clarification_repeat_violations | 0 |
| routing_accuracy | 0 |
