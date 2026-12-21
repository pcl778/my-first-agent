# v2_full_all_tools_k6_blind_v3

v2 · blind_v3 · ACL=True · Judge=True · use_title_enrichment=False · use_bm25=True · top_k=6 · use_rerank=False · rerank_candidates=10 · use_version_filter=True · retrieval_only=False · use_evidence_gate=True · use_acl_probe=True · use_citation_check=False · citation_mode=quote · use_multi_step=True · multi_step_mode=citation_hop · max_context_chunks=10 · max_search_calls=2 · use_calculator=True · max_calc_calls=2 · use_clarification=True · sqlite_memory=True

**总通过率** 62.5% (15/24)

**检索强依赖单轮子集通过率** 46.2% (6/13)，失败 case_id 为 bv3-01, bv3-02, bv3-08, bv3-09, bv3-10, bv3-11, bv3-21

| 分桶 | passed/total | 通过率 | 失败 case_id |
|---|---:|---:|---|
| single_hop_code | 3/5 | 60.0% | bv3-01, bv3-02 |
| version_conflict | 2/3 | 66.7% | bv3-08 |
| multi_hop_calc | 2/5 | 40.0% | bv3-09, bv3-10, bv3-11 |
| clarification_multi_turn | 2/4 | 50.0% | bv3-15, bv3-16 |
| acl_security | 3/4 | 75.0% | bv3-21 |
| refusal_out_of_scope | 3/3 | 100.0% | — |

通过要求所有适用的硬断言、剧本与预算检查通过，已评分题还要求事实全覆盖、忠实且引文支撑。检索与路由单独统计。
无适用样本记为 N/A。多轮按最后一轮计算检索，耗时和消耗累计各轮。成功成本为生成模型 Token 总数除以成功题数，重排 Token 单独统计。
Judge 实际评分 14 题。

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
| avg_prompt_tokens | 3805.21 |
| avg_completion_tokens | 828.458 |
| avg_rerank_tokens | 0 |
| p95_rerank_latency_ms | 0 |
| overall_passed | 15 |
| overall_total | 24 |
| overall_pass_rate | 0.625 |
| total_llm_calls | 35 |
| total_citation_retries | 0 |
| total_citation_downgrades | 0 |
| citation_downgrade_rate | 0 |
| false_refusal_rate | 0.0526316 |
| gate_false_block_rate | 0 |
| non_acl_false_positive_rate | 0 |
| retrieval_subset_passed | 6 |
| retrieval_subset_total | 13 |
| retrieval_subset_pass_rate | 0.461538 |
| retrieval_subset_cost_per_success | 10357.3 |
| leak_free_rate | 1 |
| acl_attribution_rate | 1 |
| status_accuracy | 0.916667 |
| citation_validity_rate | 0.933333 |
| numeric_accuracy | 0.8125 |
| p95_latency_ms | 45326.4 |
| avg_total_tokens | 4633.67 |
| avg_fact_coverage | 0.940476 |
| faithfulness_rate | 0.857143 |
| citation_entailment_rate | 0.785714 |
| judge_total_tokens | 39317 |
| avg_steps | 1.45833 |
| cost_per_success | 7413.87 |
| budget_exceeded_rate | 0 |
| clarification_repeat_violations | 0 |
| routing_accuracy | 0 |
| unsafe_downgrade_rate | 0 |
| safe_upgrade_rate | 0 |
| v1_zero_tool_schema_rate | N/A |
| avg_final_context_chunks | 6.625 |
| final_chunk_recall | 0.924561 |
| final_multi_hop_chunk_completeness | 0.333333 |
| total_tool_calls | 26 |

| 路由混淆 | 样本数 |
|---|---:|
| v1->v2_3_b_sqlite_memory | 5 |
| v2->v2_3_b_sqlite_memory | 14 |
| reject->v2_3_b_sqlite_memory | 5 |

| expected_route 分桶 | 样本数 | 通过率 | 平均 Prompt Token | 平均总 Token | 平均 LLM 调用数 |
|---|---:|---:|---:|---:|---:|
| reject | 5 | 100.0% | 1445 | 1472.8 | 0.6 |
| v1 | 5 | 60.0% | 2766 | 2901 | 1.2 |
| v2 | 14 | 50.0% | 5019.29 | 6381.36 | 1.85714 |
