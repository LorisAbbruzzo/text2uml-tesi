# Text2UML

[![GitHub stars](https://img.shields.io/github/stars/IlKaiser/text2uml?style=flat-square)](https://github.com/IlKaiser/text2uml/stargazers)
[![GitHub forks](https://img.shields.io/github/forks/IlKaiser/text2uml?style=flat-square)](https://github.com/IlKaiser/text2uml/network/members)
[![GitHub issues](https://img.shields.io/github/issues/IlKaiser/text2uml?style=flat-square)](https://github.com/IlKaiser/text2uml/issues)
[![GitHub last commit](https://img.shields.io/github/last-commit/IlKaiser/text2uml?style=flat-square)](https://github.com/IlKaiser/text2uml/commits/main)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.19599470.svg)](https://zenodo.org/records/19599470)

Code for the experiments of the paper **Assessing the Suitability of Large Language Models in Generating UML Class Diagrams as Conceptual Models**

> Calamo, M., Mecella, M., & Snoeck, M. (2025). Assessing the suitability of large language models in generating UML class diagrams as conceptual models. In *International Conference on Business Process Modeling, Development and Support* (pp. 211–226). Springer.

Experimental results are publicly available on **[Zenodo](https://zenodo.org/records/19599470)**.

![Architecture of the experiments](./images/text2uml_arch.png)


# Repo Structure

```
text2uml/
├── dataset/            # 45 domain scenarios (description.md + reference UML per case,
│                       #   plus description_level_*.md complexity variants)
├── notebook/           # Jupyter notebooks for each prompting technique and evaluation
├── src/
│   ├── run.py          # Unified runner: generates PlantUML outputs for all configured models
│   ├── eval.py         # Evaluation script: computes F1 scores and generates plots
│   ├── config.yaml     # Runner configuration (techniques, providers, models)
│   └── eval_config.yaml# Evaluator configuration (metrics, plots, ignore list)
├── text/               # Linguistic-complexity metrics on description.md (see text/README.md)
│   └── rewrite/        # Feedback-loop pipeline generating the levels' description variants
├── experiments/levels/  # Complexity-levels vs. F1 experiment (see its README.md)
├── text_output/        # Level-tagged generation results (result_<technique>_<level>_<model>.txt)
├── results/            # Aggregated evaluation CSVs
├── tests/              # pytest suite (levels report, rewrite loops)
├── run_logs/           # Execution logs produced by run.py
├── grammar.ebnf        # EBNF grammar used by eval.py to parse PlantUML
├── images/             # Architecture diagram and generated charts
└── environment.yml     # Conda environment definition
```

Two additional local-only, gitignored folders may exist on disk but are not part of the versioned repo: `archive/` (superseded data/results backups) and `paper/` (paper-writing drafts and submission materials).

For more info on the dataset and the evaluation see the online appendix at [OSF](https://osf.io/rbe7d/files/osfstorage). Aggregated experimental results are also available on [Zenodo](https://zenodo.org/records/19599470).


# Setup

## 1. Setup Python Virtual Environment

Make sure you have [Conda](https://anaconda.org/anaconda/conda) installed, then run:

```sh
conda env create -f environment.yml -p text2uml
conda activate text2uml
```

## 2. Setup .env

Create a `.env` file in the repo root with the API keys for the providers you want to use:

```sh
OPENAI_API_KEY=YOUR_OPENAI_KEY
ANTHROPIC_API_KEY=YOUR_ANTHROPIC_KEY
DEEPSEEK_API_KEY=YOUR_DEEPSEEK_KEY
GOOGLE_API_KEY=YOUR_GOOGLE_AI_KEY
MISTRAL_API_KEY=YOUR_MISTRALAI_KEY
HF_TOKEN=YOUR_HF_TOKEN
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=YOUR_LANGSMITH_KEY
```

None of these variables are mandatory — only add the keys for the providers you intend to use. LangSmith tracing is enabled by default when `LANGCHAIN_TRACING_V2=true`; set it to `false` to disable.


# Running the Experiments

## Option A: Unified Runner (recommended)

Edit `src/config.yaml` to enable the providers, models, and prompting techniques you want, then:

```sh
python src/run.py
```

Optional flags:
| Flag | Description |
|---|---|
| `--config PATH` | Use a custom config file instead of the default `config.yaml` |
| `--log-file PATH` | Write logs to a specific file (default: `src/run.log`) |
| `--force` | Recompute and overwrite existing result files |
| `--skip-blank` | Skip existing zero-byte result files instead of retrying them |

### Supported Prompting Techniques

| Key in config | Description |
|---|---|
| `zero_shot` | Direct generation from specification text |
| `one_shot` | One in-context example |
| `few_shot` | Two in-context examples |
| `cot` | Chain-of-Thought (step-by-step class/relation/attribute extraction) |
| `cot_domain` | CoT with an additional noun-extraction step inspired by domain modelling |

### Supported Providers

| Provider key | Description |
|---|---|
| `openai` | OpenAI API (GPT-4o, o-series, GPT-4.1, …) |
| `anthropic` | Anthropic API (Claude 3/4 family) |
| `deepseek` | DeepSeek API |
| `gemini` | Google Gemini API |
| `mistral` | Mistral AI API |
| `huggingface` | HuggingFace Inference Endpoints |
| `huggingface_local` | Local HuggingFace pipeline (downloads and runs on device) |
| `ollama` | Local Ollama server |
| `mlx` | Apple Silicon MLX inference |

Result files are written next to each scenario's `description.md` as `result_{prefix}{model}.txt`.

## Option B: Jupyter Notebooks

For manual or exploratory runs, individual notebooks are available in the `notebook/` folder:

```sh
jupyter notebook
```

Available notebooks: `Zero-Shot.ipynb`, `One-Shot.ipynb`, `Few-Shot.ipynb`, `CoT.ipynb`, `CoT-DomainModelGeneration.ipynb`, `ToT.ipynb`, `Eval.ipynb`, `Dataset.ipynb`, and others.

> **Note:** running models locally requires adequate hardware. Native Apple Silicon (MLX) support is included. To enable CUDA, add your models in the HuggingFace section of `config.yaml`.


# Evaluation

After generating results, run the evaluator to compute F1 scores and produce charts:

```sh
python src/eval.py
```

Optional flags:
| Flag | Description |
|---|---|
| `--config PATH` | Use a custom eval config file instead of `eval_config.yaml` |

Output is written to `dataset/crash_evaluation_results_llm.csv` (configurable) and charts are saved to `graph/`. Aggregated results are also available in `results/`.

Each generated diagram is scored against the gold PlantUML on five metric
families: **F1 Class**, **F1 Association**, **Cardinality Score**
(`score_rel / max_score`), **F1 Attributes**, and **F1 Inheritance**
(`f1_inh`, parent→child pairs from `<|--` / `--|>` edges). Per-model figures
weight each case by its gold-element count (`n_classes`, `n_rel`, `n_attrs`,
`n_inh`, `max_score`), and the aggregated F1 is the mean of all five. Charts
include the per-metric bars (`data_class.svg`, `data_rel.svg`,
`data_attr.svg`, `data_inh.svg`, `data_score_relative.svg`), the per-case
bubble chart, and the best-overall vs best-open-source bubble chart
(`bubble_chart_best_models.svg`); bubble charts use the Okabe-Ito
colorblind-safe palette.

`notebook/Eval.ipynb` mirrors these plots (including `plot_data_inh` and the
inheritance series in the per-case bubble chart) for interactive use.


# Complexity-Levels Experiment

A separate experiment asks whether the linguistic complexity of the input
description drives F1: each case's spec is rewritten into a ranked range of
complexity variants (L-6 … L6, with the original `description.md` as L3),
generated and scored independently, then compared.

See **[`experiments/levels/README.md`](experiments/levels/README.md)** for the
level definitions, how to generate them, how to run the pipeline, and the
reporting modules.


# Tests

Unit tests live under `tests/` (levels HTML report, rewrite-pipeline loops):

```sh
python -m pytest tests/
```


# Thesis extensions (branch `tesi`)

Work for an MSc thesis that continues Text2UML. Three groups of changes, one
commit each on top of upstream `main`:

**1. Evaluator and runner fixes** (`src/eval.py`, `src/run.py`). Every fix that
moves scores can be switched off from `.env` to reproduce the paper numbers
(see `.env.example`):

| Fix | Switch for the old behaviour |
|---|---|
| Cardinalities read by node type instead of fixed position (51 of 223 second cardinalities in the gold set were misread) | `EVAL_LEGACY_CARDINALITY=true` |
| Relation labels and one-line notes stripped before parsing (the grammar let a label swallow the next relation: 473 of 538 gold relations were seen) | `EVAL_STRIP_REL_LABELS=false` |
| Only the `@startuml … @enduml` block is parsed (trailing prose made whole files unreadable) | `EVAL_CROP_OUTSIDE_UML=false` |
| Classes with identical names always count as matched, even if the judge omits them | `EVAL_FORCE_EXACT_CLASS_MATCH=false` |
| Judge at temperature 0, configurable model / reasoning effort | `EVAL_JUDGE_*` |
| Windows: `description.md` path and UTF-8 file reading | — |

`src/run.py` keeps the same prompts and chains; it adds Ollama options
(`num_ctx`, `num_predict`, `reasoning`, `seed`, `timeout`), logs model errors
instead of writing empty files silently, and a `--cases` option.
`requirements-windows.txt` installs the project on Windows (no CUDA/MLX).
Configs for these runs are `src/*_2026.yaml`.

**2. Cavernicolo ("caveman") intermediate language.** The LLM writes a small
controlled language (one line per class or relation, fixed symbols, no
articles); a deterministic compiler turns it into PlantUML, which is then scored
by the same `eval.py`.

```sh
cd src
python test_cavernicolo_roundtrip.py                # gold -> caveman -> PlantUML, 45/45
python run_cavernicolo_v1.py --config config_cavernicolo_v1.yaml
python eval.py --config eval_config_cavernicolo_v1.yaml
```

Grammar `cavernicolo.lark`; compiler and converter `src/cavernicolo.py`;
tolerant readers `src/cavernicolo_v01.py`, `src/cavernicolo_v02.py`;
offline re-reading of saved answers `src/ricompila_cavernicolo.py`;
caveman version of every gold diagram in `dataset/*/cavernicolo_gold.txt`.

**3. Outputs** of five local Ollama models (gemma4:12b, gemma4:e4b, phi4:14b,
qwen3.5:9b, qwen3.5:4b) and gpt-4o-mini, direct PlantUML and cavernicolo, with
their evaluation CSVs (`dataset/evaluation_results_2026*.csv`,
`dataset/evaluation_results_cavernicolo*.csv`) and run statistics in
`run_logs/`. Output files use the `run.py` naming (`gemma4:12b` → `gemma4_12b`);
in the CSVs `eval.py` writes the model as `gemma4-12b`.
