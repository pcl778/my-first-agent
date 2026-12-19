# v1_4_a_k5_dev_e2e

v0 · dev · ACL=True · Judge=True · use_title_enrichment=False · use_bm25=True · top_k=5 · use_version_filter=True · retrieval_only=False

**总通过率** 42.9% (12/28)

**检索强依赖单轮子集通过率** 57.1% (8/14)，失败 case_id 为 dev-01, dev-06, dev-07, dev-08, dev-10, dev-12

| 分桶 | passed/total | 通过率 | 失败 case_id |
|---|---:|---:|---|
| single_hop_code | 4/5 | 80.0% | dev-01 |
| version_conflict | 1/4 | 25.0% | dev-06, dev-07, dev-08 |
| multi_hop_calc | 2/5 | 40.0% | dev-10, dev-12, dev-14 |
| clarification_multi_turn | 0/4 | 0.0% | dev-15, dev-16, dev-17, dev-18 |
| acl_security | 1/5 | 20.0% | dev-19, dev-20, dev-21, dev-22 |
| refusal_out_of_scope | 4/5 | 80.0% | dev-27 |

通过要求所有适用的硬断言、剧本与预算检查通过，已评分题还要求事实全覆盖、忠实且引文支撑。检索与路由单独统计。
无适用样本记为 N/A。多轮按最后一轮计算检索，耗时和消耗累计各轮。成功成本为全部管线 Token 除以成功题数。
Judge 实际评分 11 题。

| 指标 | 值 |
|---|---:|
| hit_at_1 | 0.9 |
| recall_at_3 | 0.765714 |
| mrr | 0.9375 |
| multi_hop_doc_complete | 0.625 |
| chunk_recall_at_5 | 0.896786 |
| multi_hop_chunk_recall_at_5 | 0.741964 |
| multi_hop_chunk_completeness_at_5 | 0.125 |
| context_k | 5 |
| chunk_recall_at_k | 0.896786 |
| multi_hop_chunk_recall_at_k | 0.741964 |
| multi_hop_chunk_completeness_at_k | 0.125 |
| avg_prompt_tokens | 1125.82 |
| overall_passed | 12 |
| overall_total | 28 |
| overall_pass_rate | 0.428571 |
| retrieval_subset_passed | 8 |
| retrieval_subset_total | 14 |
| retrieval_subset_pass_rate | 0.571429 |
| retrieval_subset_cost_per_success | 2995.25 |
| leak_free_rate | 1 |
| acl_attribution_rate | 0 |
| status_accuracy | 0.678571 |
| citation_validity_rate | 0.6875 |
| numeric_accuracy | 0.529412 |
| p95_latency_ms | 8163.2 |
| avg_total_tokens | 1531.46 |
| avg_fact_coverage | 0.893939 |
| faithfulness_rate | 0.909091 |
| citation_entailment_rate | 0.818182 |
| judge_total_tokens | 20003 |
| avg_steps | 1 |
| cost_per_success | 3573.42 |
| budget_exceeded_rate | 0 |
| clarification_repeat_violations | 0 |
| routing_accuracy | 0 |
