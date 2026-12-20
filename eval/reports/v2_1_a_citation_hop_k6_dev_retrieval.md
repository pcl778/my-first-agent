# v2_1_a_citation_hop_k6_dev_retrieval

v2 · dev · ACL=True · Judge=False · use_title_enrichment=False · use_bm25=True · top_k=6 · use_rerank=False · rerank_candidates=10 · use_version_filter=True · retrieval_only=True · use_evidence_gate=True · use_acl_probe=True · use_citation_check=False · citation_mode=quote · use_multi_step=True · multi_step_mode=citation_hop · max_context_chunks=10

| L1 指标 | 值 | 样本数 |
|---|---:|---:|
| hit_at_1 | 0.9 | 20 |
| recall_at_3 | 0.765714 | 20 |
| mrr | 0.9375 | 20 |
| multi_hop_doc_complete | 1 | 8 |
| chunk_recall_at_k | 0.958929 | 20 |
| multi_hop_chunk_recall_at_k | 0.897321 | 8 |
| multi_hop_chunk_completeness_at_k | 0.625 | 8 |
| final_chunk_recall | 0.9875 | 20 |
| final_multi_hop_chunk_completeness | 0.875 | 8 |
| chunk_recall_at_5 | 0.896786 | 20 |
| multi_hop_chunk_recall_at_5 | 0.741964 | 8 |
| multi_hop_chunk_completeness_at_5 | 0.125 | 8 |
| avg_final_context_chunks | 6.53571 | 28 |
| total_tool_calls | 9 | 28 |
| avg_rerank_tokens | 0 | 28 |
| p95_rerank_latency_ms | 0 | 28 |

## 逐题 Top-6 召回对照表

全量排名从 1 起算。N/A 表示未提供全量排名或该切片不在候选中。

| case_id | 理论上限@6 | 实际 Recall@6 | 缺失切片 | 金标全量排名 | Top-6（按排名） |
|---|---:|---:|---|---|---|
| dev-01 | 1 | 1 | — | DOC-ADM-01#1: 1 | DOC-ADM-01#1, DOC-ADM-01#2, DOC-ADM-01#3, DOC-RMA-04#1, DOC-ADM-04#1, DOC-ADM-03#2 |
| dev-02 | 1 | 1 | — | DOC-FAB-05#1: 1 | DOC-FAB-05#1, DOC-FAB-05#2, DOC-FAB-05#3, DOC-ADM-04#1, DOC-FAB-02#3, DOC-FAB-04#2 |
| dev-03 | 1 | 1 | — | DOC-FAB-05#1: 1, DOC-FAB-05#2: 2 | DOC-FAB-05#1, DOC-FAB-05#2, DOC-FAB-05#3, DOC-FAB-04#2, DOC-FAB-04#3, DOC-ADM-03#2 |
| dev-04 | 1 | 1 | — | DOC-RMA-01#1: 1 | DOC-RMA-01#1, DOC-RMA-01#3, DOC-RMA-03#2, DOC-RMA-02#1, DOC-RMA-01#2, DOC-RMA-03#1 |
| dev-05 | 1 | 1 | — | DOC-ADM-04#1: 1 | DOC-ADM-04#1, DOC-ADM-04#3, DOC-ADM-04#2, DOC-ADM-03#3, DOC-RMA-04#1, DOC-RMA-04#3 |
| dev-06 | 1 | 1 | — | DOC-FAB-01#1: 3, DOC-FAB-01#2: 2, DOC-FAB-02#1: 5, DOC-FAB-02#2: 1, DOC-FAB-03#1: 6 | DOC-FAB-02#2, DOC-FAB-01#2, DOC-FAB-01#1, DOC-FAB-02#3, DOC-FAB-02#1, DOC-FAB-03#1 |
| dev-07 | 0.857143 | 0.714286 | DOC-RMA-04#1, DOC-RMA-04#2 | DOC-ADM-02#1: 3, DOC-ADM-02#2: 4, DOC-ADM-02#3: 5, DOC-ADM-03#1: 1, DOC-ADM-03#2: 6, DOC-RMA-04#1: 8, DOC-RMA-04#2: 10 | DOC-ADM-03#1, DOC-ADM-03#3, DOC-ADM-02#1, DOC-ADM-02#2, DOC-ADM-02#3, DOC-ADM-03#2 |
| dev-08 | 0.857143 | 0.714286 | DOC-RMA-04#1, DOC-RMA-04#2 | DOC-RMA-04#1: 7, DOC-RMA-04#2: 10, DOC-ADM-02#1: 5, DOC-ADM-02#2: 4, DOC-ADM-02#3: 3, DOC-ADM-03#1: 2, DOC-ADM-03#3: 1 | DOC-ADM-03#3, DOC-ADM-03#1, DOC-ADM-02#3, DOC-ADM-02#2, DOC-ADM-02#1, DOC-ADM-04#1 |
| dev-09 | 1 | 1 | — | DOC-FAB-02#1: 1, DOC-FAB-02#2: 2 | DOC-FAB-02#1, DOC-FAB-02#2, DOC-FAB-02#3, DOC-FAB-03#1, DOC-FAB-03#3, DOC-RMA-03#1 |
| dev-10 | 1 | 1 | — | DOC-FAB-02#2: 1, DOC-FAB-03#1: 4, DOC-FAB-03#2: 6, DOC-FAB-04#1: 3, DOC-FAB-04#2: 5 | DOC-FAB-02#2, DOC-FAB-03#3, DOC-FAB-04#1, DOC-FAB-03#1, DOC-FAB-04#2, DOC-FAB-03#2 |
| dev-11 | 1 | 1 | — | DOC-FAB-02#2: 2, DOC-FAB-03#1: 1, DOC-FAB-03#2: 3 | DOC-FAB-03#1, DOC-FAB-02#2, DOC-FAB-03#2, DOC-FAB-03#3, DOC-FAB-04#1, DOC-FAB-02#3 |
| dev-12 | 1 | 1 | — | DOC-RMA-04#1: 5, DOC-RMA-04#2: 6, DOC-ADM-03#1: 1, DOC-ADM-03#2: 2 | DOC-ADM-03#1, DOC-ADM-03#2, DOC-ADM-03#3, DOC-ADM-04#1, DOC-RMA-04#1, DOC-RMA-04#2 |
| dev-13 | 1 | 1 | — | DOC-RMA-02#1: 2, DOC-RMA-02#2: 3, DOC-RMA-02#3: 1 | DOC-RMA-02#3, DOC-RMA-02#1, DOC-RMA-02#2, DOC-RMA-03#1, DOC-RMA-01#3, DOC-ADM-04#2 |
| dev-14 | 1 | 1 | — | DOC-RMA-02#2: 2 | DOC-RMA-02#3, DOC-RMA-02#2, DOC-RMA-02#1, DOC-RMA-03#2, DOC-RMA-03#1, DOC-ADM-03#2 |
| dev-15 | 1 | 0.75 | DOC-FAB-03#3 | DOC-FAB-02#2: 1, DOC-FAB-03#1: 2, DOC-FAB-03#2: 6, DOC-FAB-03#3: 7 | DOC-FAB-02#2, DOC-FAB-03#1, DOC-FAB-02#3, DOC-FAB-02#1, DOC-FAB-04#1, DOC-FAB-03#2 |
| dev-16 | 1 | 1 | — | DOC-FAB-04#1: 2, DOC-FAB-04#2: 1 | DOC-FAB-04#2, DOC-FAB-04#1, DOC-FAB-03#3, DOC-FAB-03#2, DOC-RMA-03#3, DOC-ADM-01#2 |
| dev-17 | 1 | 1 | — | DOC-RMA-02#1: 3, DOC-RMA-02#2: 1, DOC-RMA-02#3: 2 | DOC-RMA-02#2, DOC-RMA-02#3, DOC-RMA-02#1, DOC-RMA-03#4, DOC-RMA-01#3, DOC-RMA-03#1 |
| dev-18 | 1 | 1 | — | DOC-RMA-04#1: 4, DOC-RMA-04#2: 6, DOC-ADM-03#1: 2, DOC-ADM-03#2: 3, DOC-ADM-03#3: 1 | DOC-ADM-03#3, DOC-ADM-03#1, DOC-ADM-03#2, DOC-RMA-04#1, DOC-ADM-04#1, DOC-RMA-04#2 |
| dev-23 | 1 | 1 | — | DOC-RMA-03#1: 2, DOC-RMA-03#2: 1, DOC-RMA-03#4: 3 | DOC-RMA-03#2, DOC-RMA-03#1, DOC-RMA-03#4, DOC-FAB-03#3, DOC-FAB-04#1, DOC-RMA-03#3 |
| dev-27 | 1 | 1 | — | DOC-RMA-04#2: 4 | DOC-ADM-03#1, DOC-ADM-03#3, DOC-RMA-04#3, DOC-RMA-04#2, DOC-ADM-03#2, DOC-RMA-04#1 |
