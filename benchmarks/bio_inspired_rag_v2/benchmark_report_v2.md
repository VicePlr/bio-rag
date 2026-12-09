# Bio-Inspired RAG v2 (`vHPC → ACh → DG → CA3 → mPFC Theta → CA1/Subiculum + dACC`) Report

- **Corpus Sizes (Unique Deduplicated Passages):** `HotpotQA` = **9,603** docs, `2WikiMultiHopQA` = **6,403** docs, `MuSiQue` = **10,347** docs, `Pooled_All3` = **26,311** docs
- **Zero Label Leakage Verified:** `example.env_id` and ground-truth answerability labels are strictly withheld.

## Table 1: Open-Corpus Progressive Brain-Circuit Ablation (`v1` → `v2` @5 & @20)

| Variant | HotpotQA `All@5 / @20` (`Rec@5/@20`) | 2Wiki `All@5 / @20` (`Rec@5/@20`) | MuSiQue `All@5 / @20` (`Rec@5/@20`) | Macro `All@5 / @20` | Macro `MRR` | `Abstain F1 / AUROC` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1_flat_hybrid_baseline** | `83.4 / 94.8` (`91.45/97.25`) | `44.2 / 56.0` (`73.08/79.57`) | `14.62 / 33.5` (`52.52/68.21`) | **`47.41 / 61.43`** | `93.39` | `24.52 / 49.98` |
| **2_bio_rag_v1_full** | `85.2 / 98.4` (`92.1/99.05`) | `61.9 / 75.0` (`83.47/90.42`) | `19.75 / 44.5` (`52.2/74.05`) | **`55.62 / 72.63`** | `82.66` | `13.75 / 46.7` |
| **3_v2_ach_cholinergic_switch** | `89.2 / 98.3` (`94.1/99.0`) | `63.0 / 74.8` (`83.75/89.83`) | `19.88 / 44.25` (`52.36/73.81`) | **`57.36 / 72.45`** | `85.0` | `13.14 / 46.74` |
| **4_v2_ach_plus_dg_sentence** | `89.0 / 98.6` (`94.05/99.15`) | `63.4 / 75.3` (`83.93/90.03`) | `20.38 / 45.38` (`53.69/74.5`) | **`57.59 / 73.09`** | `85.69` | `17.56 / 45.96` |
| **5_bio_rag_v2_pure_0model** | `89.4 / 98.9` (`94.25/99.3`) | `64.8 / 76.8` (`84.58/90.72`) | `20.5 / 46.25` (`51.38/74.76`) | **`58.23 / 73.98`** | `87.82` | `32.14 / 50.48` |
| **6_bio_rag_v2_ca1_cross_encoder** | `94.4 / 99.0` (`96.95/99.35`) | `66.9 / 77.3` (`85.82/90.95`) | `27.12 / 45.88` (`59.57/75.09`) | **`62.81 / 74.06`** | `91.62` | `34.18 / 54.33` |

## Table 2: Pooled Cross-Dataset Stress Test (`26,311` Merged Docs — @5 & @20)

| Variant (Pooled 26.3k Corpus) | HotpotQA `All@5 / @20` | 2Wiki `All@5 / @20` | MuSiQue `All@5 / @20` | Macro `All@5 / @20` | `OIDR (%)` ↓ | `Abstain F1 / AUROC` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1_flat_hybrid_baseline** | `81.7 / 93.8` | `43.9 / 54.7` | `13.0 / 28.75` | **`46.2 / 59.08`** | `0.0` | `29.71 / 50.41` |
| **2_bio_rag_v1_full** | `85.0 / 97.3` | `60.5 / 73.9` | `17.88 / 39.62` | **`54.46 / 70.27`** | `10.57` | `15.92 / 47.34` |
| **3_v2_ach_cholinergic_switch** | `88.0 / 97.2` | `61.6 / 73.4` | `17.88 / 39.38` | **`55.83 / 69.99`** | `8.97` | `15.75 / 47.41` |
| **4_v2_ach_plus_dg_sentence** | `87.7 / 97.5` | `61.8 / 73.5` | `19.0 / 40.62` | **`56.17 / 70.54`** | `8.85` | `16.1 / 48.69` |
| **5_bio_rag_v2_pure_0model** | `87.0 / 97.2` | `63.2 / 75.6` | `18.38 / 40.75` | **`56.19 / 71.18`** | `11.32` | `31.68 / 51.05` |
| **6_bio_rag_v2_ca1_cross_encoder** | `93.3 / 97.7` | `64.5 / 76.3` | `23.62 / 40.88` | **`60.47 / 71.63`** | `6.51` | `32.75 / 53.56` |

## Table 3: MuSiQue Multi-Hop Depth Breakdown (`2-Hop`, `3-Hop`, `4-Hop`)

| Variant | `2-Hop` `All@5 / All@20` | `3-Hop` `All@5 / All@20` | `4-Hop` `All@5 / All@20` |
| :--- | :---: | :---: | :---: |
| **1_flat_hybrid_baseline** | `35.58 / 61.42` | `8.27 / 34.21` | `0.0 / 4.87` |
| **2_bio_rag_v1_full** | `49.81 / 77.15` | `7.52 / 45.49` | `1.87 / 10.86` |
| **3_v2_ach_cholinergic_switch** | `49.81 / 77.15` | `7.52 / 44.74` | `2.25 / 10.86` |
| **4_v2_ach_plus_dg_sentence** | `50.19 / 78.65` | `10.15 / 45.11` | `0.75 / 12.36` |
| **5_bio_rag_v2_pure_0model** | `50.19 / 80.9` | `10.15 / 45.86` | `1.12 / 11.99` |
| **6_bio_rag_v2_ca1_cross_encoder** | `59.93 / 80.15` | `18.8 / 44.36` | `2.62 / 13.11` |

## Table 4: Failure Mode Distribution (`6_bio_rag_v2_ca1_cross_encoder` on Pooled 26.3k Corpus)

| Failure Category | Count | Share |
| :--- | :---: | :---: |
| (1) Cross-Context Intrusion | 274 | 25.5% |
| (2) mPFC Over-Inhibition | 129 | 12.0% |
| (3) Bridge Buried in Ranks 6-20 | 169 | 15.7% |
| (4) Missing Deep Multi-Hop Bridge (>20) | 461 | 42.9% |
| (5) False Confidence on Unanswerable | 41 | 3.8% |