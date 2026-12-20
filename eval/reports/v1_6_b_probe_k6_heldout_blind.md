# v1_6_b_probe_k6_heldout_blind

v0 · heldout · ACL=True · Judge=False · use_title_enrichment=False · use_bm25=True · top_k=6 · use_rerank=False · rerank_candidates=10 · use_version_filter=True · retrieval_only=False

**总通过率** 75.0% (21/28)

**检索强依赖单轮子集通过率** 100.0% (15/15)，失败 case_id 为 —

| 分桶 | passed/total | 通过率 | 失败 case_id |
|---|---:|---:|---|
| single_hop_code | 5/5 | 100.0% | — |
| version_conflict | 4/4 | 100.0% | — |
| multi_hop_calc | 5/5 | 100.0% | — |
| clarification_multi_turn | 0/4 | 0.0% | heldout-15, heldout-16, heldout-17, heldout-18 |
| acl_security | 3/5 | 60.0% | heldout-19, heldout-20 |
| refusal_out_of_scope | 4/5 | 80.0% | heldout-26 |

通过要求所有适用的硬断言、剧本与预算检查通过，已评分题还要求事实全覆盖、忠实且引文支撑。检索与路由单独统计。
无适用样本记为 N/A。多轮按最后一轮计算检索，耗时和消耗累计各轮。成功成本为生成模型 Token 总数除以成功题数，重排 Token 单独统计。
Judge 实际评分 0 题。

| 指标 | 值 |
|---|---:|
| hit_at_1 | 0.8 |
| recall_at_3 | 0.572262 |
| mrr | 0.8625 |
| multi_hop_doc_complete | 0.818182 |
| chunk_recall_at_5 | 0.796071 |
| multi_hop_chunk_recall_at_5 | 0.72013 |
| multi_hop_chunk_completeness_at_5 | 0.181818 |
| context_k | 6 |
| chunk_recall_at_k | 0.839881 |
| multi_hop_chunk_recall_at_k | 0.799784 |
| multi_hop_chunk_completeness_at_k | 0.363636 |
| avg_prompt_tokens | 1279.21 |
| avg_rerank_tokens | 0 |
| p95_rerank_latency_ms | 0 |
| overall_passed | 21 |
| overall_total | 28 |
| overall_pass_rate | 0.75 |
| total_llm_calls | 26 |
| false_refusal_rate | 0.15 |
| gate_false_block_rate | 0 |
| non_acl_false_positive_rate | 0 |
| retrieval_subset_passed | 15 |
| retrieval_subset_total | 15 |
| retrieval_subset_pass_rate | 1 |
| retrieval_subset_cost_per_success | 1933.67 |
| leak_free_rate | 1 |
| acl_attribution_rate | 0.5 |
| status_accuracy | 0.785714 |
| citation_validity_rate | 0.882353 |
| numeric_accuracy | 0.875 |
| p95_latency_ms | 12874.8 |
| avg_total_tokens | 1738.71 |
| avg_fact_coverage | N/A |
| faithfulness_rate | N/A |
| citation_entailment_rate | N/A |
| judge_total_tokens | 0 |
| avg_steps | 1 |
| cost_per_success | 2318.29 |
| budget_exceeded_rate | 0 |
| clarification_repeat_violations | 0 |
| routing_accuracy | 0 |
