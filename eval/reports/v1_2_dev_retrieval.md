# v1_2_dev_retrieval

v0 · dev · ACL=True · Judge=False · use_title_enrichment=True · use_version_filter=True · retrieval_only=True

| L1 指标 | 值 | 样本数 |
|---|---:|---:|
| hit_at_1 | 0.85 | 20 |
| recall_at_3 | 0.761548 | 20 |
| mrr | 0.9 | 20 |
| multi_hop_doc_complete | 0.75 | 8 |
| chunk_recall_at_5 | 0.839286 | 20 |
| multi_hop_chunk_recall_at_5 | 0.723214 | 8 |
| multi_hop_chunk_completeness_at_5 | 0.25 | 8 |

## 逐题 Top-5 召回对照表

全量排名从 1 起算。N/A 表示未提供全量排名或该切片不在候选中。

| case_id | 理论上限@5 | 实际 Recall@5 | 缺失切片 | 金标全量排名 | Top-5（按排名） |
|---|---:|---:|---|---|---|
| dev-01 | 1 | 1 | — | DOC-ADM-01#1: 1 | DOC-ADM-01#1, DOC-ADM-01#2, DOC-ADM-01#3, DOC-ADM-04#1, DOC-RMA-04#1 |
| dev-02 | 1 | 1 | — | DOC-FAB-05#1: 2 | DOC-FAB-05#2, DOC-FAB-05#1, DOC-FAB-05#3, DOC-FAB-04#2, DOC-FAB-02#3 |
| dev-03 | 1 | 1 | — | DOC-FAB-05#1: 2, DOC-FAB-05#2: 1 | DOC-FAB-05#2, DOC-FAB-05#1, DOC-FAB-05#3, DOC-FAB-04#2, DOC-FAB-04#1 |
| dev-04 | 1 | 1 | — | DOC-RMA-01#1: 1 | DOC-RMA-01#1, DOC-RMA-01#3, DOC-RMA-01#2, DOC-RMA-03#2, DOC-RMA-02#1 |
| dev-05 | 1 | 1 | — | DOC-ADM-04#1: 1 | DOC-ADM-04#1, DOC-ADM-04#3, DOC-ADM-04#2, DOC-ADM-03#3, DOC-ADM-03#1 |
| dev-06 | 1 | 0.6 | DOC-FAB-01#1, DOC-FAB-02#1 | DOC-FAB-01#1: 6, DOC-FAB-01#2: 2, DOC-FAB-02#1: 7, DOC-FAB-02#2: 1, DOC-FAB-03#1: 3 | DOC-FAB-02#2, DOC-FAB-01#2, DOC-FAB-03#1, DOC-FAB-01#3, DOC-FAB-02#3 |
| dev-07 | 0.714286 | 0.571429 | DOC-ADM-03#2, DOC-RMA-04#1, DOC-RMA-04#2 | DOC-ADM-02#1: 2, DOC-ADM-02#2: 5, DOC-ADM-02#3: 4, DOC-ADM-03#1: 1, DOC-ADM-03#2: 6, DOC-RMA-04#1: 10, DOC-RMA-04#2: 12 | DOC-ADM-03#1, DOC-ADM-02#1, DOC-ADM-03#3, DOC-ADM-02#3, DOC-ADM-02#2 |
| dev-08 | 0.714286 | 0.714286 | DOC-RMA-04#1, DOC-RMA-04#2 | DOC-RMA-04#1: 10, DOC-RMA-04#2: 9, DOC-ADM-02#1: 5, DOC-ADM-02#2: 3, DOC-ADM-02#3: 4, DOC-ADM-03#1: 2, DOC-ADM-03#3: 1 | DOC-ADM-03#3, DOC-ADM-03#1, DOC-ADM-02#2, DOC-ADM-02#3, DOC-ADM-02#1 |
| dev-09 | 1 | 1 | — | DOC-FAB-02#1: 2, DOC-FAB-02#2: 1 | DOC-FAB-02#2, DOC-FAB-02#1, DOC-FAB-02#3, DOC-FAB-04#2, DOC-FAB-04#1 |
| dev-10 | 1 | 0.8 | DOC-FAB-04#1 | DOC-FAB-02#2: 1, DOC-FAB-03#1: 2, DOC-FAB-03#2: 4, DOC-FAB-04#1: 8, DOC-FAB-04#2: 5 | DOC-FAB-02#2, DOC-FAB-03#1, DOC-FAB-03#3, DOC-FAB-03#2, DOC-FAB-04#2 |
| dev-11 | 1 | 1 | — | DOC-FAB-02#2: 4, DOC-FAB-03#1: 1, DOC-FAB-03#2: 2 | DOC-FAB-03#1, DOC-FAB-03#2, DOC-FAB-03#3, DOC-FAB-02#2, DOC-FAB-02#3 |
| dev-12 | 1 | 0.5 | DOC-RMA-04#1, DOC-RMA-04#2 | DOC-RMA-04#1: 7, DOC-RMA-04#2: 9, DOC-ADM-03#1: 2, DOC-ADM-03#2: 1 | DOC-ADM-03#2, DOC-ADM-03#1, DOC-ADM-03#3, DOC-ADM-04#1, DOC-RMA-04#3 |
| dev-13 | 1 | 1 | — | DOC-RMA-02#1: 3, DOC-RMA-02#2: 2, DOC-RMA-02#3: 1 | DOC-RMA-02#3, DOC-RMA-02#2, DOC-RMA-02#1, DOC-RMA-03#4, DOC-RMA-03#2 |
| dev-14 | 1 | 1 | — | DOC-RMA-02#2: 2 | DOC-RMA-02#3, DOC-RMA-02#2, DOC-RMA-02#1, DOC-RMA-03#4, DOC-RMA-03#2 |
| dev-15 | 1 | 1 | — | DOC-FAB-02#2: 2, DOC-FAB-03#1: 1, DOC-FAB-03#2: 3, DOC-FAB-03#3: 5 | DOC-FAB-03#1, DOC-FAB-02#2, DOC-FAB-03#2, DOC-FAB-02#3, DOC-FAB-03#3 |
| dev-16 | 1 | 1 | — | DOC-FAB-04#1: 2, DOC-FAB-04#2: 1 | DOC-FAB-04#2, DOC-FAB-04#1, DOC-RMA-04#3, DOC-RMA-04#1, DOC-FAB-03#3 |
| dev-17 | 1 | 1 | — | DOC-RMA-02#1: 3, DOC-RMA-02#2: 1, DOC-RMA-02#3: 2 | DOC-RMA-02#2, DOC-RMA-02#3, DOC-RMA-02#1, DOC-RMA-03#4, DOC-RMA-03#2 |
| dev-18 | 1 | 0.6 | DOC-RMA-04#1, DOC-RMA-04#2 | DOC-RMA-04#1: 7, DOC-RMA-04#2: 6, DOC-ADM-03#1: 2, DOC-ADM-03#2: 3, DOC-ADM-03#3: 1 | DOC-ADM-03#3, DOC-ADM-03#1, DOC-ADM-03#2, DOC-ADM-04#1, DOC-RMA-04#3 |
| dev-23 | 1 | 1 | — | DOC-RMA-03#1: 3, DOC-RMA-03#2: 1, DOC-RMA-03#4: 2 | DOC-RMA-03#2, DOC-RMA-03#4, DOC-RMA-03#1, DOC-RMA-03#3, DOC-FAB-03#3 |
| dev-27 | 1 | 0 | DOC-RMA-04#2 | DOC-RMA-04#2: 6 | DOC-ADM-03#1, DOC-ADM-03#3, DOC-ADM-03#2, DOC-RMA-04#3, DOC-ADM-04#1 |
