# v3_adaptive_router_k6_blind_v3

v3 · blind_v3 · ACL=True · Judge=True · use_title_enrichment=False · use_bm25=True · top_k=6 · use_rerank=False · rerank_candidates=10 · use_version_filter=True · retrieval_only=False · use_evidence_gate=True · use_acl_probe=True · use_citation_check=False · citation_mode=quote · use_multi_step=True · multi_step_mode=citation_hop · max_context_chunks=10 · max_search_calls=2 · use_calculator=True · max_calc_calls=2 · use_clarification=True · sqlite_memory=True

**总通过率** 70.8% (17/24)

**检索强依赖单轮子集通过率** 53.8% (7/13)，失败 case_id 为 bv3-01, bv3-02, bv3-09, bv3-10, bv3-11, bv3-21

| 分桶 | passed/total | 通过率 | 失败 case_id |
|---|---:|---:|---|
| single_hop_code | 3/5 | 60.0% | bv3-01, bv3-02 |
| version_conflict | 3/3 | 100.0% | — |
| multi_hop_calc | 2/5 | 40.0% | bv3-09, bv3-10, bv3-11 |
| clarification_multi_turn | 3/4 | 75.0% | bv3-16 |
| acl_security | 3/4 | 75.0% | bv3-21 |
| refusal_out_of_scope | 3/3 | 100.0% | — |

通过要求所有适用的硬断言、剧本与预算检查通过，已评分题还要求事实全覆盖、忠实且引文支撑。检索与路由单独统计。
无适用样本记为 N/A。多轮按最后一轮计算检索，耗时和消耗累计各轮。成功成本为生成模型 Token 总数除以成功题数，重排 Token 单独统计。
Judge 实际评分 13 题。

| 指标 | 值 |
|---|---:|
| hit_at_1 | 0.947368 |
| recall_at_3 | 0.742982 |
| mrr | 0.973684 |
| multi_hop_doc_complete | 1 |
| chunk_recall_at_5 | 0.855263 |
| multi_hop_chunk_recall_at_5 | 0.694444 |
| multi_hop_chunk_completeness_at_5 | 0 |
| context_k | 6 |
| chunk_recall_at_k | 0.878947 |
| multi_hop_chunk_recall_at_k | 0.744444 |
| multi_hop_chunk_completeness_at_k | 0 |
| avg_prompt_tokens | 3173.17 |
| avg_completion_tokens | 868.542 |
| avg_rerank_tokens | 0 |
| p95_rerank_latency_ms | 0 |
| overall_passed | 17 |
| overall_total | 24 |
| overall_pass_rate | 0.708333 |
| total_llm_calls | 32 |
| total_citation_retries | 0 |
| total_citation_downgrades | 0 |
| citation_downgrade_rate | 0 |
| false_refusal_rate | 0.105263 |
| gate_false_block_rate | 0 |
| non_acl_false_positive_rate | 0 |
| retrieval_subset_passed | 7 |
| retrieval_subset_total | 13 |
| retrieval_subset_pass_rate | 0.538462 |
| retrieval_subset_cost_per_success | 7436.43 |
| leak_free_rate | 1 |
| acl_attribution_rate | 1 |
| status_accuracy | 0.916667 |
| citation_validity_rate | 0.866667 |
| numeric_accuracy | 0.75 |
| p95_latency_ms | 23963.5 |
| avg_total_tokens | 4041.71 |
| avg_fact_coverage | 0.935897 |
| faithfulness_rate | 0.923077 |
| citation_entailment_rate | 0.923077 |
| judge_total_tokens | 31781 |
| avg_steps | 1.33333 |
| cost_per_success | 5705.94 |
| budget_exceeded_rate | 0.0416667 |
| clarification_repeat_violations | 0 |
| routing_accuracy | 0.916667 |
| unsafe_downgrade_rate | 0 |
| safe_upgrade_rate | 0 |
| v1_zero_tool_schema_rate | 1 |
| avg_final_context_chunks | 6.625 |
| final_chunk_recall | 0.924561 |
| final_multi_hop_chunk_completeness | 0.333333 |
| total_tool_calls | 24 |

| 路由混淆 | 样本数 |
|---|---:|
| v1->v1 | 5 |
| v2->v2 | 12 |
| v2->reject | 2 |
| reject->reject | 5 |

| expected_route 分桶 | 样本数 | 通过率 | 平均 Prompt Token | 平均总 Token | 平均 LLM 调用数 |
|---|---:|---:|---:|---:|---:|
| reject | 5 | 100.0% | 1128.8 | 1160.8 | 0.6 |
| v1 | 5 | 60.0% | 1283.2 | 1388.2 | 1 |
| v2 | 14 | 64.3% | 4578.29 | 6018.29 | 1.71429 |
