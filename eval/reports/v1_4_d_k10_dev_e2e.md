# v1_4_d_k10_dev_e2e

v0 · dev · ACL=True · Judge=True · use_title_enrichment=False · use_bm25=True · top_k=10 · use_version_filter=True · retrieval_only=False

**总通过率** 57.1% (16/28)

**检索强依赖单轮子集通过率** 85.7% (12/14)，失败 case_id 为 dev-09, dev-13

| 分桶 | passed/total | 通过率 | 失败 case_id |
|---|---:|---:|---|
| single_hop_code | 5/5 | 100.0% | — |
| version_conflict | 3/4 | 75.0% | dev-09 |
| multi_hop_calc | 3/5 | 60.0% | dev-13, dev-14 |
| clarification_multi_turn | 0/4 | 0.0% | dev-15, dev-16, dev-17, dev-18 |
| acl_security | 1/5 | 20.0% | dev-19, dev-20, dev-21, dev-22 |
| refusal_out_of_scope | 4/5 | 80.0% | dev-27 |

通过要求所有适用的硬断言、剧本与预算检查通过，已评分题还要求事实全覆盖、忠实且引文支撑。检索与路由单独统计。
无适用样本记为 N/A。多轮按最后一轮计算检索，耗时和消耗累计各轮。成功成本为全部管线 Token 除以成功题数。
Judge 实际评分 14 题。

| 指标 | 值 |
|---|---:|
| hit_at_1 | 0.9 |
| recall_at_3 | 0.765714 |
| mrr | 0.9375 |
| multi_hop_doc_complete | 1 |
| chunk_recall_at_5 | 0.896786 |
| multi_hop_chunk_recall_at_5 | 0.741964 |
| multi_hop_chunk_completeness_at_5 | 0.125 |
| context_k | 10 |
| chunk_recall_at_k | 1 |
| multi_hop_chunk_recall_at_k | 1 |
| multi_hop_chunk_completeness_at_k | 1 |
| avg_prompt_tokens | 2098.75 |
| overall_passed | 16 |
| overall_total | 28 |
| overall_pass_rate | 0.571429 |
| retrieval_subset_passed | 12 |
| retrieval_subset_total | 14 |
| retrieval_subset_pass_rate | 0.857143 |
| retrieval_subset_cost_per_success | 3088.42 |
| leak_free_rate | 1 |
| acl_attribution_rate | 0 |
| status_accuracy | 0.785714 |
| citation_validity_rate | 0.875 |
| numeric_accuracy | 0.882353 |
| p95_latency_ms | 9432.71 |
| avg_total_tokens | 2464.5 |
| avg_fact_coverage | 1 |
| faithfulness_rate | 1 |
| citation_entailment_rate | 0.857143 |
| judge_total_tokens | 36804 |
| avg_steps | 1 |
| cost_per_success | 4312.88 |
| budget_exceeded_rate | 0 |
| clarification_repeat_violations | 0 |
| routing_accuracy | 0 |
