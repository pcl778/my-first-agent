# v2_3_b1_root_query_prior_chunks_k6_dev_e2e

v2 · dev · ACL=True · Judge=True · use_title_enrichment=False · use_bm25=True · top_k=6 · use_rerank=False · rerank_candidates=10 · use_version_filter=True · retrieval_only=False · use_evidence_gate=True · use_acl_probe=True · use_citation_check=False · citation_mode=quote · use_multi_step=True · multi_step_mode=citation_hop · max_context_chunks=10 · max_search_calls=2 · use_calculator=False · max_calc_calls=2 · use_clarification=True · sqlite_memory=True

**总通过率** 85.7% (24/28)

**检索强依赖单轮子集通过率** 85.7% (12/14)，失败 case_id 为 dev-11, dev-23

| 分桶 | passed/total | 通过率 | 失败 case_id |
|---|---:|---:|---|
| single_hop_code | 5/5 | 100.0% | — |
| version_conflict | 4/4 | 100.0% | — |
| multi_hop_calc | 3/5 | 60.0% | dev-11, dev-14 |
| clarification_multi_turn | 3/4 | 75.0% | dev-17 |
| acl_security | 4/5 | 80.0% | dev-23 |
| refusal_out_of_scope | 5/5 | 100.0% | — |

通过要求所有适用的硬断言、剧本与预算检查通过，已评分题还要求事实全覆盖、忠实且引文支撑。检索与路由单独统计。
无适用样本记为 N/A。多轮按最后一轮计算检索，耗时和消耗累计各轮。成功成本为生成模型 Token 总数除以成功题数，重排 Token 单独统计。
Judge 实际评分 15 题。

| 指标 | 值 |
|---|---:|
| hit_at_1 | 0.9 |
| recall_at_3 | 0.765714 |
| mrr | 0.9375 |
| multi_hop_doc_complete | 1 |
| chunk_recall_at_5 | 0.896786 |
| multi_hop_chunk_recall_at_5 | 0.741964 |
| multi_hop_chunk_completeness_at_5 | 0.125 |
| context_k | 6 |
| chunk_recall_at_k | 0.958929 |
| multi_hop_chunk_recall_at_k | 0.897321 |
| multi_hop_chunk_completeness_at_k | 0.625 |
| avg_prompt_tokens | 1761.39 |
| avg_completion_tokens | 362.643 |
| avg_rerank_tokens | 0 |
| p95_rerank_latency_ms | 0 |
| overall_passed | 24 |
| overall_total | 28 |
| overall_pass_rate | 0.857143 |
| total_llm_calls | 23 |
| total_citation_retries | 0 |
| total_citation_downgrades | 0 |
| citation_downgrade_rate | 0 |
| false_refusal_rate | 0 |
| gate_false_block_rate | 0 |
| non_acl_false_positive_rate | 0 |
| retrieval_subset_passed | 12 |
| retrieval_subset_total | 14 |
| retrieval_subset_pass_rate | 0.857143 |
| retrieval_subset_cost_per_success | 2990.33 |
| leak_free_rate | 0.964286 |
| acl_attribution_rate | 1 |
| status_accuracy | 0.964286 |
| citation_validity_rate | 1 |
| numeric_accuracy | 1 |
| p95_latency_ms | 6680.55 |
| avg_total_tokens | 2124.04 |
| avg_fact_coverage | 1 |
| faithfulness_rate | 0.933333 |
| citation_entailment_rate | 0.866667 |
| judge_total_tokens | 32866 |
| avg_steps | 0.821429 |
| cost_per_success | 2478.04 |
| budget_exceeded_rate | 0 |
| clarification_repeat_violations | 0 |
| routing_accuracy | 0 |
| avg_final_context_chunks | 6.32143 |
| final_chunk_recall | 0.9875 |
| final_multi_hop_chunk_completeness | 0.875 |
| total_tool_calls | 13 |
