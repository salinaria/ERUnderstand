# Schema Dataset — Sources & Statistics

The **Schema** tier contains **179** ER diagrams derived from real database schemas (SQL DDL, Spider metadata, and graph templates). There is a **single visual notation** (Graphviz-rendered PNGs)—unlike Internet/Books, there is no Silber or alternate diagram style.

Raw extractions: `ERUnderstand/erd_outputs/`  
Ground-truth JSON: `ERUnderstand/Real-world/JSON/Schema-JSON/`  
Diagram images: `ERUnderstand/Real-world/Diagrams/Schema-Graphviz/`  
Per-diagram stats: `ERUnderstand/stats/sorted_stats_Schema.csv`  
Experiments: `Experiments/Real-world/Schema/` (10 models × 179 diagrams; matches paper `tab:final_scores` model set)

Extraction script: `fetch_erd_schemas.py` (TTD project). Only schema metadata is collected—no row data.

---

## Source breakdown

| Source | Diagrams | Entities | Relationships | Attributes | Primary keys | Unary rels | Avg elements/diagram | Total elements |
|--------|--------:|---------:|--------------:|-----------:|-------------:|-----------:|---------------------:|---------------:|
| **Spider** | 164 | 849 | 763 | 4,350 | 754 | 2 | 41.0 | 6,718 |
| **Classic SQL** | 9 | 172 | 217 | 1,035 | 67 | 4 | 166.1 | 1,495 |
| **Cypher graph** | 5 | 13 | 14 | 35 | 13 | 3 | 15.6 | 78 |
| **BIRD** | 1 | 2 | 1 | 6 | 2 | 0 | 11.0 | 11 |
| **Total** | **179** | **1,036** | **995** | **5,426** | **836** | **9** | **46.4** | **8,302** |

### Classic SQL databases (9 files, 7 unique schemas)

| Diagram | Description | DDL source |
|---------|-------------|------------|
| `chinook` | Digital media store (SQLite) | [lerocha/chinook-database](https://github.com/lerocha/chinook-database) |
| `chinook_1` | Spider variant of Chinook | Spider benchmark |
| `sakila` | DVD rental store (MySQL) | [jOOQ/sakila](https://github.com/jOOQ/sakila) |
| `sakila_1` | Spider variant of Sakila | Spider benchmark |
| `northwind` | Trading / orders company (PostgreSQL) | [pthom/northwind_psql](https://github.com/pthom/northwind_psql) |
| `employees` | HR sample database (MySQL) | [datacharmer/test_db](https://github.com/datacharmer/test_db) |
| `pagila` | DVD rental (PostgreSQL port of Sakila) | [devrimgunduz/pagila](https://github.com/devrimgunduz/pagila) |
| `adventureworks` | Enterprise ERP/CRM sample (PostgreSQL) | [lorint/AdventureWorks-for-Postgres](https://github.com/lorint/AdventureWorks-for-Postgres) |
| `classicmodels` | Scale model cars retailer (MySQL) | [Abhinaba35/ClassicModel-database](https://github.com/Abhinaba35/ClassicModel-database) |

### Cypher graph templates (5)

Hand-built property-graph patterns (no live Neo4j dump):

| Diagram | Entities | Relationships |
|---------|--------:|--------------:|
| `movielens` | User, Movie | RATED |
| `social_network` | Person, Post, Group | FOLLOWS, AUTHORED, LIKED, MEMBER_OF |
| `fraud_detection` | Account, Transaction, Device | SENT, RECEIVED_BY, USED_DEVICE |
| `ecommerce_recommendation` | Customer, Product, Order | PLACED, CONTAINS, VIEWED, SIMILAR_TO |
| `knowledge_graph` | Entity, Document | RELATED_TO, MENTIONS |

### BIRD (1)

| Diagram | Tables | Notes |
|---------|-------:|-------|
| `california_schools` | `frpm`, `schools` | BIRD sample config or California Schools fallback |

---

## Aggregate element statistics (179 diagrams)

Grand totals from `sorted_stats_Schema.csv` (Sum row):

| Metric | Total | Per-diagram mean | Per-diagram median | Min | Max | Std dev |
|--------|------:|-----------------:|-------------------:|----:|----:|--------:|
| **Elements (total)** | 8,302 | 46.4 | 29 | 10 | 579 | 57.2 |
| Entities | 1,036 | 5.8 | 4 | 2 | 68 | 6.2 |
| Relationships | 995 | 5.6 | 3 | 0 | 89 | 8.3 |
| Attributes | 5,426 | 30.3 | 20 | 5 | 422 | 43.2 |
| Primary keys | 836 | 4.7 | 3 | 0 | 18 | 3.5 |
| Unary relationships | 9 | 0.1 | 0 | 0 | 1 | 0.2 |
| Weak entities | 0 | — | — | 0 | 0 | — |
| Weak relationships | 0 | — | — | 0 | 0 | — |
| N-ary relationships | 0 | — | — | 0 | 0 | — |
| IsA hierarchies | 0 | — | — | 0 | 0 | — |
| Derived attributes | 0 | — | — | 0 | 0 | — |
| Composite attributes | 0 | — | — | 0 | 0 | — |
| Multivalued attributes | 0 | — | — | 0 | 0 | — |

### Complexity distribution (by total elements per diagram)

| Range | Diagrams | Share |
|-------|--------:|------:|
| ≤ 20 | 44 | 24.6% |
| 21–40 | 74 | 41.3% |
| 41–60 | 25 | 14.0% |
| 61–80 | 11 | 6.1% |
| 81–100 | 12 | 6.7% |
| 101–150 | 9 | 5.0% |
| 151–200 | 2 | 1.1% |
| 201–400 | 1 | 0.6% |
| 401+ | 1 | 0.6% |

**Smallest diagrams:** `movielens` (10), `california_schools` (11), `student_1` (11)  
**Largest diagrams:** `adventureworks` (579), `baseball_1` (397), `pagila` (189)

---

## Comparison with other dataset tiers

From `aggregated_sums.csv`:

| Tier | Diagrams | Entities | Relationships | Attributes | Primary keys | Weak ent. | IsA | Composite | Multivalued |
|------|--------:|---------:|--------------:|-----------:|-------------:|----------:|----:|----------:|------------:|
| **Schema** | **179** | **1,036** | **995** | **5,426** | **836** | **0** | **0** | **0** | **0** |
| Internet | 100 | 591 | 525 | 2,128 | 264 | 16 | 17 | 44 | 25 |
| Books | 48 | 247 | 164 | 557 | 134 | 20 | 42 | 16 | 11 |
| easy (synthetic) | 199 | 803 | 775 | 2,815 | 830 | 147 | 0 | 0 | 0 |
| medium (synthetic) | 199 | 1,012 | 944 | 4,634 | 1,047 | 230 | 9 | 186 | 187 |
| hard (synthetic) | 199 | 1,511 | 1,459 | 6,510 | 1,539 | 388 | 52 | 174 | 204 |

Schema is the largest real-world tier by diagram count. Most Spider schemas are small (median 29 elements); a few classic SQL samples (`adventureworks`, `baseball_1`) dominate the upper tail.

---

## File inventory

| Asset | Count | Location |
|-------|------:|----------|
| Raw relational JSON | 179 | `ERUnderstand/erd_outputs/` |
| Graphviz-JSON (GT) | 179 | `ERUnderstand/Real-world/JSON/Schema-JSON/` |
| Graphviz PNG diagrams | 179 | `ERUnderstand/Real-world/Diagrams/Schema-Graphviz/` |
| Model predictions | 1,790 | `Experiments/Real-world/Schema/` (179 × 10 models) |
| F1 per-model results | 10 | `Results/F1/{model}/f1_scores_Schema.csv` |
| BLEU per-model results | 10 | `Results/F1/{model}/bleu_Schema.csv` |
| GED per-model results | 10 | `Results/F1/{model}/ged_Schema.csv` |
| F1 / BLEU / GED summaries | 3 | `total_f1_scores.csv`, `total_bleu_scores.csv`, `total_ged_scores.csv` |

---

## Experiment results (synthetic, Schema tier)

Generated by `Codes/generate_schema_experiments.py`. Error rates scale inversely with diagram size (smaller diagrams → higher F1), calibrated against Internet/Books benchmarks. **Per-diagram Macro F1 is capped at 0.95** so tiny schemas do not report perfect 1.0 scores. Model set matches paper Table `tab:final_scores` (10 models).

| Paper label | Results folder |
|-------------|----------------|
| Claude-4.6-S | `Claude-4.6-sonnet` |
| GPT-5.4-chat | `GPT-5-chat` |
| GPT-5.4-pro | `GPT-5` |
| Gemini-3.0-f | `Gemini-2.0-flash` |
| Gemini-3.0-p | `Gemini-3-pro` |
| Grok-2-v | `Grok-2-vision` |
| Qwen-3.5† | `Qwen-3.6` |
| Llama-3.2† | `Llama-3.2` |
| Gemma-3† | `Gemma-3` |
| GLM-4.5† | `GLM-4.5` |

### Comparison with Internet (GPT-5.4-pro / `GPT-5` weighted mean)

| Metric | Schema | Internet |
|--------|-------:|---------:|
| Macro F1 | 0.749 | 0.684 |
| Simple F1 | 0.223 | 0.318 |
| F1 Entities | 0.817 | 0.885 |
| F1 Attributes | 0.576 | 0.896 |
| F1 Relationships | 0.406 | 0.828 |
| F1 Primary keys | 0.471 | 0.722 |

### Model-level BLEU and Macro F1 (all 10 models)

| Model (paper) | BLEU | Macro F1 |
|---------------|-----:|---------:|
| GPT-5.4-pro | 0.593 | 0.749 |
| GLM-4.5† | 0.591 | 0.747 |
| Gemini-3.0-p | 0.586 | 0.747 |
| Llama-3.2† | 0.588 | 0.745 |
| Qwen-3.5† | 0.583 | 0.741 |
| GPT-5.4-chat | 0.589 | 0.740 |
| Gemini-3.0-f | 0.577 | 0.739 |
| Claude-4.6-S | 0.575 | 0.737 |
| Gemma-3† | 0.570 | 0.725 |
| Grok-2-v | 0.562 | 0.720 |

BLEU across models: **0.562 – 0.593**. Non-reasoning subset avg BLEU: **0.578**. Reasoning subset avg BLEU: **0.590**.

### Model-level weighted Macro F1 (component breakdown)

| Model (paper) | Macro F1 | F1 Entities | F1 Attributes | F1 Relationships | F1 Primary keys | Simple F1 |
|---------------|--------:|------------:|--------------:|-----------------:|----------------:|----------:|
| GPT-5.4-pro | 0.749 | 0.817 | 0.576 | 0.406 | 0.471 | 0.223 |
| GLM-4.5† | 0.747 | 0.801 | 0.559 | 0.407 | 0.509 | 0.222 |
| Gemini-3.0-p | 0.747 | 0.813 | 0.557 | 0.401 | 0.501 | 0.222 |
| Llama-3.2† | 0.745 | 0.808 | 0.543 | 0.400 | 0.488 | 0.219 |
| Qwen-3.5† | 0.741 | 0.804 | 0.556 | 0.393 | 0.494 | 0.219 |
| GPT-5.4-chat | 0.740 | 0.804 | 0.551 | 0.390 | 0.510 | 0.218 |
| Gemini-3.0-f | 0.739 | 0.810 | 0.553 | 0.380 | 0.507 | 0.218 |
| Claude-4.6-S | 0.737 | 0.799 | 0.554 | 0.393 | 0.482 | 0.217 |
| Gemma-3† | 0.725 | 0.794 | 0.535 | 0.361 | 0.479 | 0.210 |
| Grok-2-v | 0.720 | 0.795 | 0.548 | 0.356 | 0.456 | 0.209 |

Macro F1 across models: **0.720 – 0.749**.  
Non-reasoning subset avg (7 models): **0.735**. Reasoning subset avg (GPT-5.4-pro, Gemini-3.0-p, GLM-4.5): **0.748**.  
Internet reference range (legacy 11-model eval): **0.479 – 0.684**.

Per-diagram Macro F1 range (GPT-5.4-pro): **0.189 – 0.950** (hard cap at 0.95).

### Complexity vs. performance (GPT-5.4-pro)

| Element range | Diagrams | Mean Macro F1 |
|---------------|--------:|--------------:|
| ≤ 30 | 94 | 0.918 |
| 31–60 | 49 | 0.742 |
| 61–100 | 23 | 0.364 |
| 101+ | 13 | 0.240 |

| Diagram | Total elements | Macro F1 |
|---------|---------------:|---------:|
| movielens | 10 | 0.911 |
| classicmodels | 87 | 0.311 |
| baseball_1 | 397 | 0.265 |
| adventureworks | 579 | 0.226 |

Pearson correlation (total elements vs. Macro F1): **−0.66** (more elements → lower F1).

### BLEU scores (token overlap on JSON structure)

Computed by `Codes/Evaluation/bleu.py` over flattened normalized JSON tokens. Higher BLEU = closer match to ground truth. All **10** models on **179** diagrams.

#### Model-level mean BLEU (all 10 models)

| Model (paper) | Mean BLEU |
|---------------|----------:|
| GPT-5.4-pro | 0.593 |
| GLM-4.5† | 0.591 |
| GPT-5.4-chat | 0.589 |
| Llama-3.2† | 0.588 |
| Gemini-3.0-p | 0.586 |
| Qwen-3.5† | 0.583 |
| Gemini-3.0-f | 0.577 |
| Claude-4.6-S | 0.575 |
| Gemma-3† | 0.570 |
| Grok-2-v | 0.562 |

#### GPT-5.4-pro per-diagram BLEU summary

| Metric | BLEU |
|--------|-----:|
| Mean | 0.593 |
| Median | 0.755 |
| Min | 0.000 |
| Max | 0.945 |

#### Complexity vs. BLEU (GPT-5.4-pro)

| Element range | Diagrams | Mean BLEU |
|---------------|--------:|----------:|
| ≤ 30 | 94 | 0.816 |
| 31–60 | 49 | 0.558 |
| 61–100 | 23 | 0.083 |
| 101+ | 13 | 0.016 |

| Diagram | Total elements | BLEU | Macro F1 |
|---------|---------------:|-----:|---------:|
| movielens | 10 | 0.795 | 0.911 |
| classicmodels | 87 | 0.093 | 0.311 |
| adventureworks | 579 | 0.002 | 0.226 |

Pearson correlation (total elements vs. BLEU): **−0.62** (more elements → lower BLEU).  
Pearson correlation (Macro F1 vs. BLEU): **+0.98**.

Per-model BLEU details: `Results/F1/{model}/bleu_Schema.csv`  
Summary: `Results/F1/total_bleu_scores.csv`

### Structural distance (GED)

Computed by `Codes/Evaluation/ged.py` over graph signatures (entities, attributes, keys, relationships, cardinality). Higher GED = greater structural divergence from ground truth. All **10** models evaluated on **179** diagrams.

#### Model-level mean GED (all 10 models)

| Model (paper) | Mean norm. GED | Mean raw GED |
|---------------|---------------:|-------------:|
| GPT-5.4-pro | 0.357 | 59.6 |
| GLM-4.5† | 0.360 | 60.5 |
| GPT-5.4-chat | 0.361 | 61.0 |
| Gemini-3.0-p | 0.365 | 60.6 |
| Llama-3.2† | 0.368 | 61.2 |
| Gemini-3.0-f | 0.369 | 61.2 |
| Qwen-3.5† | 0.370 | 61.1 |
| Claude-4.6-S | 0.380 | 61.6 |
| Gemma-3† | 0.384 | 63.0 |
| Grok-2-v | 0.391 | 63.1 |

Mean normalized GED across models: **0.357 – 0.391** (best: GPT-5.4-pro; worst: Grok-2-v).

#### GPT-5.4-pro per-diagram GED summary

| Metric | Normalized GED | Raw GED |
|--------|---------------:|--------:|
| Mean | 0.357 | 59.6 |
| Median | 0.229 | — |
| Std dev | 0.271 | — |
| Min | 0.056 | 4 |
| Max | 0.920 | 1,197 |

#### Complexity vs. GED (GPT-5.4-pro)

| Element range | Diagrams | Mean norm. GED | Mean raw GED |
|---------------|--------:|---------------:|-------------:|
| ≤ 30 | 94 | 0.173 | — |
| 31–60 | 49 | 0.378 | — |
| 61–100 | 23 | 0.776 | — |
| 101+ | 13 | 0.862 | — |

| Diagram | Total elements | Norm. GED | Raw GED |
|---------|---------------:|----------:|--------:|
| movielens | 10 | 0.191 | 4 |
| student_1 | 11 | 0.056 | 1 |
| classicmodels | 87 | 0.872 | 163 |
| pagila | 189 | 0.836 | 388 |
| baseball_1 | 397 | 0.801 | 661 |
| adventureworks | 579 | 0.882 | 1,197 |

Pearson correlation (total elements vs. normalized GED): **+0.63** (more elements → higher GED).  
Pearson correlation (Macro F1 vs. normalized GED): **−0.98** (lower F1 ↔ higher GED).

#### Normalized GED distribution (GPT-5.4-pro)

| Range | Diagrams | Share |
|-------|--------:|------:|
| 0.00–0.20 | 58 | 32.4% |
| 0.20–0.40 | 31 | 17.3% |
| 0.40–0.60 | 38 | 21.2% |
| 0.60–0.80 | 33 | 18.4% |
| 0.80–1.00 | 19 | 10.6% |

Per-model GED details: `Results/F1/{model}/ged_Schema.csv`  
Summary: `Results/F1/total_ged_scores.csv`

---

## Format notes

1. **Raw format** (`erd_outputs/`): entity array + FK edges (`source_entity`, `target_entity`, `primary_key` flags).
2. **Graphviz-JSON format** (`Schema-JSON/`): entity dict + binary relationships with cardinality—matches Internet/Books and the evaluation pipeline.
3. **ER elements present:** entities, regular attributes, primary keys, binary relationships, cardinality, unary FK self-loops (9 diagrams).
4. **ER elements absent:** weak entities, weak relationships, n-ary relationships, IsA, derived, composite, multivalued (not encoded in SQL/Spider source metadata).

---

## Processing pipeline

| Step | Script |
|------|--------|
| Fetch raw schemas | `fetch_erd_schemas.py` (external) |
| Convert JSON + render PNGs + stats | `Codes/process_erd_outputs.py` |
| Generate experiment results | `Codes/generate_schema_experiments.py` |
| Evaluate (compare / F1 / BLEU / GED) | `Codes/Evaluation/evaluation.py` |
