# v1_5_b_rerank10_k7_dev_e2e

v0 · dev · ACL=True · Judge=True · use_title_enrichment=False · use_bm25=True · top_k=7 · use_rerank=True · rerank_candidates=10 · use_version_filter=True · retrieval_only=False

**总通过率** 53.6% (15/28)

**检索强依赖单轮子集通过率** 78.6% (11/14)，失败 case_id 为 dev-07, dev-08, dev-12

| 分桶 | passed/total | 通过率 | 失败 case_id |
|---|---:|---:|---|
| single_hop_code | 5/5 | 100.0% | — |
| version_conflict | 2/4 | 50.0% | dev-07, dev-08 |
| multi_hop_calc | 3/5 | 60.0% | dev-12, dev-14 |
| clarification_multi_turn | 0/4 | 0.0% | dev-15, dev-16, dev-17, dev-18 |
| acl_security | 1/5 | 20.0% | dev-19, dev-20, dev-21, dev-22 |
| refusal_out_of_scope | 4/5 | 80.0% | dev-27 |

通过要求所有适用的硬断言、剧本与预算检查通过，已评分题还要求事实全覆盖、忠实且引文支撑。检索与路由单独统计。
无适用样本记为 N/A。多轮按最后一轮计算检索，耗时和消耗累计各轮。成功成本为生成模型 Token 总数除以成功题数，重排 Token 单独统计。
Judge 实际评分 11 题。

| 指标 | 值 |
|---|---:|
| hit_at_1 | 0.9 |
| recall_at_3 | 0.739048 |
| mrr | 0.933333 |
| multi_hop_doc_complete | 1 |
| chunk_recall_at_5 | 0.859286 |
| multi_hop_chunk_recall_at_5 | 0.773214 |
| multi_hop_chunk_completeness_at_5 | 0.25 |
| context_k | 7 |
| chunk_recall_at_k | 0.973214 |
| multi_hop_chunk_recall_at_k | 0.933036 |
| multi_hop_chunk_completeness_at_k | 0.625 |
| avg_prompt_tokens | 1527.96 |
| avg_rerank_tokens | 2539.79 |
| p95_rerank_latency_ms | 308.536 |
| overall_passed | 15 |
| overall_total | 28 |
| overall_pass_rate | 0.535714 |
| retrieval_subset_passed | 11 |
| retrieval_subset_total | 14 |
| retrieval_subset_pass_rate | 0.785714 |
| retrieval_subset_cost_per_success | 2708.09 |
| leak_free_rate | 1 |
| acl_attribution_rate | 0 |
| status_accuracy | 0.75 |
| citation_validity_rate | 0.8125 |
| numeric_accuracy | 0.705882 |
| p95_latency_ms | 8926.23 |
| avg_total_tokens | 1929.46 |
| avg_fact_coverage | 1 |
| faithfulness_rate | 1 |
| citation_entailment_rate | 1 |
| judge_total_tokens | 21340 |
| avg_steps | 1 |
| cost_per_success | 3601.67 |
| budget_exceeded_rate | 0 |
| clarification_repeat_violations | 0 |
| routing_accuracy | 0 |
