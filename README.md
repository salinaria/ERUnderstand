# ERUnderstand

**Evaluating Vision-Language Models on Structured ER Diagrams**

[![arXiv](https://img.shields.io/badge/arXiv-2607.24707-b31b1b.svg)](https://arxiv.org/abs/2607.24707)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Hugging Face Papers](https://img.shields.io/badge/Hugging%20Face-Papers-yellow.svg)](https://huggingface.co/papers/2607.24707)

Official benchmark, dataset, evaluation toolkit, and generation code for **ERUnderstand**.

- Paper: [arXiv:2607.24707](https://arxiv.org/abs/2607.24707) · [PDF](https://arxiv.org/pdf/2607.24707) · [repo copy](2607.24707v1.pdf)
- Dataset: [huggingface.co/datasets/salinaria/ERUnderstand](https://huggingface.co/datasets/salinaria/ERUnderstand)
- Authors: Ali Ansari, Yasmin Mohammadi, Farnoush Nili, Parsa Esmaeilkhani, Longin Jan Latecki, Eduard Dragut
- Related releases: [Text2EER](https://github.com/salinaria/Text2EER) · [SeeTheFlow](https://github.com/salinaria/SeeTheFlow)

![Example ER diagram from ERUnderstand](assets/example-erd.png)

## Overview

Entity-Relationship Diagrams (ERDs) are usually available only as rendered images. ERUnderstand is a large-scale benchmark for recovering a machine-readable schema from those images.

The paper release contains **2,960 diagrams** from educational sources, production schemas, and synthetic generation, spanning Chen and Silberschatz-style notations, multiple complexity levels, and Extended Entity–Relationship (EER) constructs. Each diagram is paired with a standardized JSON representation for element-level scoring of entities, relationships, attributes, keys, weak entities, inheritance, and related constructs.

On common ERD elements, current VLMs recover structure with F1 above **0.74**. Performance drops sharply on weak entities (as low as **0.28** F1), multivalued attributes (**0.14** F1), and *n*-ary relationships (**0.07** F1). Reasoning-augmented models improve overall Macro-F1 by **15–25%**, but remain sensitive to linguistic priors, layout, and diagram complexity.

## Repository layout

```
ERUnderstand/
├── ERUnderstand/          # Datasets, stats, annotations
│   ├── Real-world/        # Web, Instructional, Schema JSON + rendered diagrams
│   ├── Generated/         # Synthetic tiers (Graphviz JSON + PNGs)
│   ├── erd_outputs/       # Raw Schema extractions (Spider / SQL / Cypher / BIRD)
│   ├── annotations/       # Inter-annotator pilot exports
│   └── stats/             # Per-tier CSVs, aggregates, documentation
├── Codes/                 # Generation, conversion, and evaluation scripts
├── Mermaid/               # Auxiliary diagram sources (not in main eval tiers)
├── assets/                # Figures used in this README
├── 2607.24707v1.pdf       # arXiv paper
├── CITATION.cff
└── LICENSE
```

Folder names `Internet` and `Books` correspond to the paper tiers **Web** and **Instructional**.

Original textbook and web source images are not redistributed. This release provides the JSON annotations plus Graphviz and Silberschatz-style renders.

## Benchmark tiers

| Paper tier | Repo path | Diagrams | Notation |
|------------|-----------|--------:|----------|
| **Web** | `Internet-JSON/`, `Internet-Graphviz`, `Internet-Silber` | 100 schemas | Graphviz / Silberschatz |
| **Instructional** | `Books-JSON/`, `Books-Graphviz`, `Books-Silber` | 48 schemas | Graphviz / Silberschatz |
| **Schema** | `Schema-JSON/`, `Schema-Graphviz` | 179 | Graphviz |
| **Easy / Medium / Hard** | `Generated/Graphviz-JSON/{easy,med,hard}/` | 199 each | Graphviz |
| **High IS-A** | `Generated/Graphviz-JSON/IsA/` | 32 | Graphviz |

**Schema sources (179 diagrams):** Spider (164), classic SQL samples (9), Cypher graph templates (5), BIRD (1). Schema ground truth is flat relational structure only. See [`ERUnderstand/stats/schema_sources.md`](ERUnderstand/stats/schema_sources.md).

Aggregate counts: [`ERUnderstand/stats/aggregated_sums.csv`](ERUnderstand/stats/aggregated_sums.csv).

## JSON format

All tiers share the same top-level structure:

```json
{
  "entities": {
    "EntityName": {
      "attributes": ["attr1", "attr2"],
      "primary_keys": ["attr1"],
      "weak": false
    }
  },
  "relationships": [
    {
      "entities": ["A", "B"],
      "cardinality": ["1", "N"],
      "name": "rel_name",
      "weak": false
    }
  ]
}
```

Web and Instructional JSON may also include `composite`, `multivalued`, `derived`, and ISA entries (`subclasses` / `superclass`). The VLM prompt contract is defined in `Codes/Exp_API.py` (`JSON_FORMAT`, `SYSTEM_PROMPT`, `USER_INSTRUCTION`).

## Setup

```bash
git clone https://github.com/salinaria/ERUnderstand.git
cd ERUnderstand

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# System package for rendering: graphviz (dot)
```

Run scripts from the repository root so relative paths resolve correctly.

Export API keys before calling remote models. Do not put keys in source files.

```bash
export OPENROUTER_API_KEY="..."
export GEMINI_API_KEY="..."
export XAI_API_KEY="..."
```

## Data pipelines

### Synthetic ER diagrams (Easy / Medium / Hard)

1. **`Codes/JSON_API.py`**: generate structured JSON from contexts (Gemini API); render PNGs via Graphviz.
2. **`Codes/graphviz.py`**: render ER diagrams from JSON.
3. Variant generators: `random_json.py`, `biased_json.py`, `pk_json.py`, `pk_json_empty.py`, `translator.py`.

Synthetic contexts: 200 scenarios in `List_of_200_Contexts.csv`. Difficulty is controlled via prompt constraints.

### Schema tier (production SQL → benchmark)

1. Raw schema JSON: `ERUnderstand/erd_outputs/`
2. **`Codes/process_erd_outputs.py`**: convert to project JSON, render `Schema-Graphviz` PNGs, write stats.

```bash
.venv/bin/python Codes/process_erd_outputs.py
```

## Running model experiments

**`Codes/Exp_API.py`** runs vision-model ERD→JSON experiments via OpenRouter.

Paper model set:

`Claude-4.6-sonnet`, `GPT-5.2`, `Gemini-3-pro`, `Grok-2-vision`, `Qwen-3.6`, `Llama-3.2`, `Gemma-3`, `GLM-4.5`

Full-set experiment runs must use `--stride 1`. Predictions are written under `Experiments/`.

## Evaluation pipeline

All evaluation logic lives in **`Codes/Evaluation/`**:

| Step | Script | Output |
|------|--------|--------|
| 1. Normalize and compare GT vs. prediction | `compare.py` | `{model}/{tier}.txt` diff logs |
| 2. Count errors by category | `measure.py` | `{model}/{tier}.csv` |
| 3. F1 (partial credit for misconnections) | `f1score.py` | `{model}/f1_scores_{tier}.csv`, `total_f1_scores.csv` |
| 4. BLEU (token overlap on JSON) | `bleu.py` | `{model}/bleu_{tier}.csv`, `total_bleu_scores.csv` |
| 5. GED (structural graph distance) | `ged.py` | `{model}/ged_{tier}.csv`, `total_ged_scores.csv` |
| 6. Inter-annotator agreement | `compute_inter_annotator_agreement.py` | per-tier IAA CSV |

Unified runner: **`Codes/Evaluation/evaluation.py`**.

### Inter-annotator agreement (Web + Instructional)

Pilot double-annotation on **30 diagrams** (15 Web + 15 Instructional):

- Raw exports: `ERUnderstand/annotations/{Internet,Books}/annotator_{A,B}/`
- Mean Macro-F1 agreement: **~0.897**

```bash
.venv/bin/python Codes/Evaluation/compute_inter_annotator_agreement.py \
  --annotator-a ERUnderstand/annotations/Internet/annotator_A \
  --annotator-b ERUnderstand/annotations/Internet/annotator_B \
  --tier Internet \
  --output ERUnderstand/stats/iaa_Internet_pilot30.csv
```

## Citation

If you use this benchmark, please cite:

```bibtex
@article{ansari2026erunderstand,
  title   = {{ERUnderstand}: Evaluating Vision-Language Models on Structured {ER} Diagrams},
  author  = {Ansari, Ali and Mohammadi, Yasmin and Nili, Farnoush and Esmaeilkhani, Parsa and Latecki, Longin Jan and Dragut, Eduard},
  journal = {arXiv preprint arXiv:2607.24707},
  year    = {2026},
  url     = {https://arxiv.org/abs/2607.24707},
  eprint  = {2607.24707},
  archivePrefix = {arXiv}
}
```

Paper: [arXiv:2607.24707](https://arxiv.org/abs/2607.24707) · [Hugging Face Papers](https://huggingface.co/papers/2607.24707)

## License

Code is released under the [MIT License](LICENSE). Dataset images derived from third-party educational or web sources remain subject to the original source terms. This repository redistributes project-generated renders and annotations, not the original source scans.
