# v2_full_all_tools_k6_dev_e2e

v2 · dev · ACL=True · Judge=True · use_title_enrichment=False · use_bm25=True · top_k=6 · use_rerank=False · rerank_candidates=10 · use_version_filter=True · retrieval_only=False · use_evidence_gate=True · use_acl_probe=True · use_citation_check=False · citation_mode=quote · use_multi_step=True · multi_step_mode=citation_hop · max_context_chunks=10 · max_search_calls=2 · use_calculator=True · max_calc_calls=2 · use_clarification=True · sqlite_memory=True

**总通过率** 89.3% (25/28)

**检索强依赖单轮子集通过率** 85.7% (12/14)，失败 case_id 为 dev-01, dev-10

| 分桶 | passed/total | 通过率 | 失败 case_id |
|---|---:|---:|---|
| single_hop_code | 4/5 | 80.0% | dev-01 |
| version_conflict | 4/4 | 100.0% | — |
| multi_hop_calc | 4/5 | 80.0% | dev-10 |
| clarification_multi_turn | 3/4 | 75.0% | dev-18 |
| acl_security | 5/5 | 100.0% | — |
| refusal_out_of_scope | 5/5 | 100.0% | — |

通过要求所有适用的硬断言、剧本与预算检查通过，已评分题还要求事实全覆盖、忠实且引文支撑。检索与路由单独统计。
无适用样本记为 N/A。多轮按最后一轮计算检索，耗时和消耗累计各轮。成功成本为生成模型 Token 总数除以成功题数，重排 Token 单独统计。
Judge 实际评分 16 题。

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
| avg_prompt_tokens | 3217.64 |
| avg_completion_tokens | 459.036 |
| avg_rerank_tokens | 0 |
| p95_rerank_latency_ms | 0 |
| overall_passed | 25 |
| overall_total | 28 |
| overall_pass_rate | 0.892857 |
| total_llm_calls | 35 |
| total_citation_retries | 0 |
| total_citation_downgrades | 0 |
| citation_downgrade_rate | 0 |
| false_refusal_rate | 0 |
| gate_false_block_rate | 0 |
| non_acl_false_positive_rate | 0 |
| retrieval_subset_passed | 12 |
| retrieval_subset_total | 14 |
| retrieval_subset_pass_rate | 0.857143 |
| retrieval_subset_cost_per_success | 5118.42 |
| leak_free_rate | 1 |
| acl_attribution_rate | 1 |
| status_accuracy | 1 |
| citation_validity_rate | 1 |
| numeric_accuracy | 1 |
| p95_latency_ms | 10567.1 |
| avg_total_tokens | 3676.68 |
| avg_fact_coverage | 0.984375 |
| faithfulness_rate | 0.875 |
| citation_entailment_rate | 0.8125 |
| judge_total_tokens | 45039 |
| avg_steps | 1.25 |
| cost_per_success | 4117.88 |
| budget_exceeded_rate | 0 |
| clarification_repeat_violations | 0 |
| routing_accuracy | 0 |
| unsafe_downgrade_rate | 0 |
| safe_upgrade_rate | 0 |
| v1_zero_tool_schema_rate | N/A |
| avg_final_context_chunks | 6.32143 |
| final_chunk_recall | 0.9875 |
| final_multi_hop_chunk_completeness | 0.875 |
| total_tool_calls | 25 |

| 路由混淆 | 样本数 |
|---|---:|
| v1->v2_3_b_sqlite_memory | 5 |
| v2->v2_3_b_sqlite_memory | 15 |
| reject->v2_3_b_sqlite_memory | 8 |

| expected_route 分桶 | 样本数 | 通过率 | 平均 Prompt Token | 平均总 Token | 平均 LLM 调用数 |
|---|---:|---:|---:|---:|---:|
| reject | 8 | 100.0% | 272.25 | 276.125 | 0.125 |
| v1 | 5 | 80.0% | 2760.8 | 2950.8 | 1.2 |
| v2 | 15 | 86.7% | 4940.8 | 5732.27 | 1.86667 |
