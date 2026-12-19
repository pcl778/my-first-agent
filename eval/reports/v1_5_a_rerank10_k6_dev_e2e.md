# v1_5_a_rerank10_k6_dev_e2e

v0 · dev · ACL=True · Judge=True · use_title_enrichment=False · use_bm25=True · top_k=6 · use_rerank=True · rerank_candidates=10 · use_version_filter=True · retrieval_only=False

**总通过率** 39.3% (11/28)

**检索强依赖单轮子集通过率** 50.0% (7/14)，失败 case_id 为 dev-01, dev-06, dev-07, dev-08, dev-10, dev-12, dev-23

| 分桶 | passed/total | 通过率 | 失败 case_id |
|---|---:|---:|---|
| single_hop_code | 4/5 | 80.0% | dev-01 |
| version_conflict | 1/4 | 25.0% | dev-06, dev-07, dev-08 |
| multi_hop_calc | 2/5 | 40.0% | dev-10, dev-12, dev-14 |
| clarification_multi_turn | 0/4 | 0.0% | dev-15, dev-16, dev-17, dev-18 |
| acl_security | 0/5 | 0.0% | dev-19, dev-20, dev-21, dev-22, dev-23 |
| refusal_out_of_scope | 4/5 | 80.0% | dev-27 |

通过要求所有适用的硬断言、剧本与预算检查通过，已评分题还要求事实全覆盖、忠实且引文支撑。检索与路由单独统计。
无适用样本记为 N/A。多轮按最后一轮计算检索，耗时和消耗累计各轮。成功成本为生成模型 Token 总数除以成功题数，重排 Token 单独统计。
Judge 实际评分 10 题。

| 指标 | 值 |
|---|---:|
| hit_at_1 | 0.9 |
| recall_at_3 | 0.739048 |
| mrr | 0.933333 |
| multi_hop_doc_complete | 0.625 |
| chunk_recall_at_5 | 0.859286 |
| multi_hop_chunk_recall_at_5 | 0.773214 |
| multi_hop_chunk_completeness_at_5 | 0.25 |
| context_k | 6 |
| chunk_recall_at_k | 0.926429 |
| multi_hop_chunk_recall_at_k | 0.816071 |
| multi_hop_chunk_completeness_at_k | 0.25 |
| avg_prompt_tokens | 1313.79 |
| avg_rerank_tokens | 2539.79 |
| p95_rerank_latency_ms | 408.821 |
| overall_passed | 11 |
| overall_total | 28 |
| overall_pass_rate | 0.392857 |
| retrieval_subset_passed | 7 |
| retrieval_subset_total | 14 |
| retrieval_subset_pass_rate | 0.5 |
| retrieval_subset_cost_per_success | 3694.57 |
| leak_free_rate | 1 |
| acl_attribution_rate | 0 |
| status_accuracy | 0.714286 |
| citation_validity_rate | 0.75 |
| numeric_accuracy | 0.588235 |
| p95_latency_ms | 7408.89 |
| avg_total_tokens | 1673.89 |
| avg_fact_coverage | 0.91 |
| faithfulness_rate | 0.9 |
| citation_entailment_rate | 0.8 |
| judge_total_tokens | 21396 |
| avg_steps | 1 |
| cost_per_success | 4260.82 |
| budget_exceeded_rate | 0 |
| clarification_repeat_violations | 0 |
| routing_accuracy | 0 |
