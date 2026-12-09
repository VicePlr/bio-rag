# Bio-Inspired Context-Gated Hierarchical RAG (`vHPC → mPFC → dHPC + Theta Loop`) Benchmark Report

- **Corpus Sizes (Unique Deduplicated Passages):** `HotpotQA` = **9,603** docs, `2WikiMultiHopQA` = **6,403** docs, `MuSiQue` = **10,347** docs, `Pooled_All3` = **26,311** docs
- **Zero Label Leakage Verified:** `example.env_id` is strictly withheld from `vHPC`, `mPFC`, and `dHPC`.

## Table 1: Open-Corpus Brain-Module Ablation (`All@5`, `All@20`, `Recall@5`, `Recall@20`, `nDCG@5`)

| Variant | HotpotQA `All@5 / All@20` (`Rec@5 / @20`) | 2Wiki `All@5 / All@20` (`Rec@5 / @20`) | MuSiQue `All@5 / All@20` (`Rec@5 / @20`) | Macro `All@5 / All@20` |
| :--- | :---: | :---: | :---: | :---: |
| **1_flat_hybrid_baseline** | `83.4 / 94.8` (`91.45/97.25`) | `44.2 / 56.0` (`73.08/79.57`) | `14.62 / 33.5` (`52.41/68.21`) | **`47.41 / 61.43`** |
| **2_dhpc_graph_only** | `83.5 / 97.8` (`91.25/98.75`) | `56.2 / 72.1` (`80.45/89.0`) | `17.25 / 39.88` (`51.08/72.11`) | **`52.32 / 69.93`** |
| **3_theta_loop_no_vhpc_mpfc_gate** | `84.9 / 98.5` (`92.05/99.1`) | `61.4 / 75.1` (`83.43/90.48`) | `19.25 / 44.38` (`52.35/74.23`) | **`55.18 / 72.66`** |
| **4_vhpc_mpfc_gate_1cycle_no_theta** | `84.6 / 97.8` (`91.85/98.75`) | `56.2 / 71.3` (`80.45/88.7`) | `17.38 / 40.25` (`51.09/72.21`) | **`52.73 / 69.78`** |
| **5_bio_rag_flat_dhpc** | `88.5 / 97.6` (`93.95/98.65`) | `52.9 / 66.8` (`78.25/85.72`) | `18.25 / 41.12` (`54.04/72.18`) | **`53.22 / 68.51`** |
| **6_bio_rag_full_graph_theta** | `85.6 / 98.4` (`92.3/99.05`) | `61.9 / 75.2` (`83.45/90.58`) | `19.38 / 44.25` (`52.24/73.95`) | **`55.63 / 72.62`** |

## Table 2: Pooled Cross-Dataset Intrusion Stress Test (`All@5 / All@20` + `CIR@5` + `OIDR` + `Delta_IM`)

| Variant (Pooled ~35k Corpus) | HotpotQA `All@5 / @20` | 2Wiki `All@5 / @20` | MuSiQue `All@5 / @20` | Macro `All@5 / @20` | `CIR@5 (%)` ↓ | `OIDR (%)` ↓ | `Delta_IM` ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1_flat_hybrid_baseline** | `81.6 / 93.8` | `43.9 / 54.7` | `13.0 / 28.75` | **`46.17 / 59.08`** | `12.95` | `0.0` | `+0.0000` |
| **2_dhpc_graph_only** | `81.5 / 97.0` | `54.2 / 70.1` | `15.75 / 35.0` | **`50.48 / 67.37`** | `12.72` | `9.1` | `-0.0313` |
| **3_theta_loop_no_vhpc_mpfc_gate** | `84.3 / 97.3` | `60.7 / 73.8` | `18.5 / 39.62` | **`54.5 / 70.24`** | `12.45` | `10.76` | `-0.0818` |
| **4_vhpc_mpfc_gate_1cycle_no_theta** | `82.4 / 97.2` | `54.6 / 69.9` | `16.38 / 34.88` | **`51.13 / 67.33`** | `13.31` | `8.47` | `-0.0332` |
| **5_bio_rag_flat_dhpc** | `87.6 / 96.9` | `51.0 / 64.7` | `17.75 / 35.62` | **`52.12 / 65.74`** | `12.81` | `3.39` | `-0.0264` |
| **6_bio_rag_full_graph_theta** | `85.1 / 97.3` | `61.0 / 73.8` | `18.38 / 39.5` | **`54.83 / 70.2`** | `12.83` | `10.32` | `-0.0821` |

## Table 3: MuSiQue Multi-Hop Depth Breakdown (Open-Corpus: Baseline vs. Full Bio-RAG)

| Method | `2-Hop` `All@5 / All@20` (`Rec@5 / @20`) | `3-Hop` `All@5 / All@20` (`Rec@5 / @20`) | `4-Hop` `All@5 / All@20` (`Rec@5 / @20`) |
| :--- | :---: | :---: | :---: |
| **1_flat_hybrid_baseline** | `35.58 / 61.42` (`64.98/80.34`) | `8.27 / 34.21` (`55.26/72.81`) | `0.0 / 4.87` (`36.99/51.5`) |
| **2_dhpc_graph_only** | `44.94 / 74.91` (`68.35/87.27`) | `6.02 / 37.97` (`51.38/75.06`) | `0.75 / 6.74` (`33.52/54.03`) |
| **4_vhpc_mpfc_gate_1cycle_no_theta** | `45.32 / 75.66` (`68.91/87.64`) | `6.02 / 38.35` (`51.13/75.44`) | `0.75 / 6.74` (`33.24/53.56`) |
| **6_bio_rag_full_graph_theta** | `49.44 / 77.15` (`70.6/88.39`) | `7.52 / 44.36` (`51.75/76.82`) | `1.12 / 11.24` (`34.36/56.65`) |

## Table 4: Failure Mode Distribution (Full Bio-Inspired RAG on Pooled Stress Corpus)

| Failure Category | Count | Share of Failures |
| :--- | :---: | :---: |
| (1) Cross-Context Intrusion | 223 | 16.4% |
| (2) mPFC Over-Inhibition | 228 | 16.8% |
| (3) Bridge Buried in Ranks 6-20 | 235 | 17.3% |
| (4) Missing Deep Multi-Hop Bridge (>20) | 506 | 37.2% |
| (5) False Confidence on Unanswerable | 169 | 12.4% |