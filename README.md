# Decontamination

An n-gram-based decontamination tool for LLM post-training datasets.

--------------------

# TL;DR

```bash
uv pip install https://github.com/OpenEuroLLM/post-training-decontamination.git

uv run es build         # Build an Elasticsearch apptainer image
uv run es prepare       # Prepare the image mounts and single-node configuration
uv run es run           # Run the Elasticsearch container

uv run ds index         # Index datasets defined in `configs/datasets.yaml`
uv run ds search        # Find overlap with benchmarks defined in `configs/benchmarks.yaml`
uv run ds remove [--huggingface-id <huggingface-id>]  # Decontaminate and (optionally) push to HF
```

--------------------

# Installation

```bash
uv pip install https://github.com/OpenEuroLLM/post-training-decontamination.git
```

# CLI

## Configuration

All commands can be configured using either:
1. command arguments. Check
  - `uv run es [subcommand] --help`
  - `uv run ds [subcommand] --help`
2. a YAML config file with the `--config <config_file>` argument. Check
  - `configs/es/build.yaml`
  - `configs/es/prepare.yaml`
  - `configs/es/run.yaml`
  - `configs/ds/index.yaml`
  - `configs/ds/search.yaml`
  - `configs/ds/remove.yaml`

## Autocompletion

To enable autocompletion for the CLI, run the following commands:
```bash
uv run es --install-completion [bash|zsh|fish]
uv run ds --install-completion [bash|zsh|fish]
```

# Usage

Run the commands below from the repository root so the CLI can find the default config files.

## 1. Run `elasticsearch` container

```bash
uv run es build         # Build an Elasticsearch apptainer image
uv run es prepare       # Prepare the image mounts and single-node configuration
uv run es run           # Run the Elasticsearch container
```

Elasticsearch is used as a search engine to efficiently index the training datasets and perform n-gram search for overlap with evaluation benchmarks.
Set `jvm_cpus` in `configs/es/run.yaml` to override the processor count, which defaults to CPU affinity.
Image names in the Elasticsearch configs can use `{auto-arch}` for the OCI architecture suffix.

## 2. Index datasets into Elasticsearch

```bash
uv run ds index
```

Configure the training datasets in `configs/datasets.yaml`.

```yaml
- display_name: Dolci-Instruct-SFT             # Display label.
  description: "Original Dolci Instruct SFT."  # Dataset description.
  path: allenai/Dolci-Instruct-SFT             # Hugging Face dataset repository.
  revision: <commit_sha>                       # Hub commit that pins the training data.
  subset: default                              # One subset, a list, or null.
  split: train                                 # Dataset split to index.
  messages_field: messages                     # Column containing conversation turns.
  query_filter: [role, user]                   # Keep turns whose role is user.
  query_field: content                         # Message field containing the text to index.
  index_name: null                             # Use the generated name, or set one for a single subset.
```

## 3. Find contaminated samples

```bash
uv run ds search
```

Configure the benchmarks in `configs/benchmarks.yaml`. The search runs each subset and split combination.

```yaml
- ...
  path: <benchmark_path>  # Benchmark dataset path.
  subset: [en, fr]        # One subset, a list, or null.
  split: test             # One split or a list.
  query_fields: [prompt]  # Fields to search for overlap.
  is_chat: false          # true extracts user turns, false uses raw fields, null autodetects.
  revision: <commit_sha>  # Pins the Hugging Face dataset version.
```

Configure the search in `configs/ds/search.yaml`.

```yaml
datasets: !include ../datasets.yaml      # Training datasets to search.
benchmarks: !include ../benchmarks.yaml  # Benchmark prompts to query.
ngram_size: 8                            # Tokens per n-gram.
match_threshold: 0.5                     # Required benchmark token coverage (strictly greater than this value).
top_k: 10                                # Maximum hits per n-gram, selected in a deterministic order.
search_batch_size: 64                    # N-gram queries per request (1 uses individual searches).
max_concurrent_searches: null            # Concurrent searches per batch (null uses Elasticsearch's default).
prompt_batch_size: 1                     # Benchmark prompts grouped for search.
requests_in_flight: 1                    # Maximum simultaneous HTTP requests.
output_dir: outputs                      # Directory for the result CSVs.
```

Search writes two files to `output_dir`:

- `summary.csv` records the settings and contamination counts for each dataset–benchmark comparison.
- `matches.csv` lists one row per flagged training–benchmark example pair. Each row contains the training and benchmark row IDs and the corresponding `summary.csv` ID.

## 4. Remove contaminated samples

```bash
uv run ds remove [--huggingface-id <huggingface-id>]
```

The decontaminated dataset is saved to
- `outputs/<dataset_name>-decontaminated/` locally, and
- `<huggingface-id>/<dataset_name>-decontaminated/` on Hugging Face (if `--huggingface-id` is provided).

If you changed the search output directory, set `summary_path` in `configs/ds/remove.yaml` to its `summary.csv`.
The remove command reads `matches.csv` from the same directory.

--------------------

# Command abbreviations

- `es` -> `elasticsearch`
- `ds` -> `datasets`

--------------------

# Acknowledgements

The decontamination scripts in this project are adapted from [allenai/open-instruct](https://github.com/allenai/open-instruct), AllenAI's post-training codebase. See their [Contamination checks](https://github.com/allenai/open-instruct#contamination-checks) section for the original implementation.

--------------------

# License

This project is licensed under the Apache License 2.0 - see the [LICENSE](LICENSE) file for details.
