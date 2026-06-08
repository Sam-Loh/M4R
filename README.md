# Attention Mechanisms through Optimal Transport

This repository contains the code used for my M4R project on viewing Transformer attention through the lens of optimal transport. The project studies how replacing row-softmax attention with Sinkhorn-style transport maps changes attention mass, with a focus on unbalanced optimal transport (UOT).

The code is split into three parts:

1. a synthetic sensor-array task, used to study how different row and column marginal penalties affect noisy inputs;
2. small autoregressive language-modelling experiments, used to test whether column constraints are compatible with causal masking;
3. hallucination-detection experiments, where attention and UOT-derived marginal statistics are used as probe features.

## Repository layout

| File | Purpose |
|------|---------|
| `model.py` | Shared UOT-attention modules for the sensor-array experiments. |
| `sensor_grid_search.py` | Runs the sensor grid search over `(tau1, tau2)` and writes training histories, plots, models, and checkpoints. |
| `make_qknorm_figs.py` | Builds the QK-normalisation report figures from saved sensor JSON histories. |
| `make_massp_figs.py` | Builds the mass-penalty report figures from saved sensor JSON histories. |
| `sensor_problem_notebook.ipynb` | Notebook version of the sensor-array analysis and report figures. |
| `SinkGPT_experiments.ipynb` | Small autoregressive language-modelling experiments for causal leakage and row relaxation. |
| `run_hallucination_eval.py` | Feature extraction and sparse-probe evaluation for hallucination detection. |
| `shakespeare.txt` | Main corpus for the small SinkGPT language-modelling experiments. |
| `austen_ood_corpus.txt` | Out-of-distribution text corpus for SinkGPT evaluation. |
| `wikitext_ood_corpus.txt` | Additional out-of-distribution text corpus for SinkGPT evaluation. |

Generated outputs are not committed. The main generated folders are ignored by `.gitignore`.

## Installation

Create a virtual environment and install the base requirements:

```bash
python -m venv m4r_venv
m4r_venv\Scripts\activate      # Windows
# source m4r_venv/bin/activate  # macOS/Linux
python -m pip install --upgrade pip
```

Install PyTorch first. Choose exactly one of the following.
For CPU-only:

```bash
python -m pip install torch torchvision torchaudio
```

For NVIDIA GPU, install the CUDA wheel matching your driver/CUDA setup. For example, for CUDA 12.8:

```bash
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
```

Then install the remaining project requirements:

```bash
python -m pip install -r requirements.txt
```

Check whether PyTorch can access the GPU:

```bash
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
```

The hallucination experiments require access to HuggingFace models such as LLaMA or Phi. If running 4-bit quantised inference on a CUDA GPU, also install:

```bash
pip install -r requirements-llm-gpu.txt
```

Do not install `requirements-llm-gpu.txt` before installing the correct PyTorch wheel. `accelerate` depends on PyTorch, so pip may otherwise install a non-CUDA Torch wheel automatically.

## Sensor-array experiments

A quick smoke test can be run with a small number of training steps:

```bash
python sensor_grid_search.py --steps 10 --workers 1 --out_path smoke_results --eval_interval 10
```

For the QK-normalisation experiments used in the report:

```bash
python sensor_grid_search.py --qk_norm --workers 1 --out_path results_qknorm
python make_qknorm_figs.py
```

For the mass-penalty experiments:

```bash
python sensor_grid_search.py --mass_penalty --workers 1 --out_path results_masspenalty
python make_massp_figs.py
```

The full grid uses 36 `(tau1, tau2)` combinations and the default number of training steps is large. Increase `--workers` if running on a machine where parallel CPU jobs are appropriate.

## SinkGPT experiments

The SinkGPT notebook trains small autoregressive models on the included Shakespeare corpus and evaluates them on in-distribution and out-of-distribution text. The notebook focuses on two checks:

1. whether column-constrained Sinkhorn attention leaks future-token information under causal masking;
2. whether row-relaxed attention with `tau2 = 0` can be used without breaking autoregressive causality.

Run the notebook from a Jupyter environment after installing `requirements.txt`.

## Hallucination-detection experiments

The hallucination script extracts attention-based features from instruction-tuned language models and evaluates unsupervised scores and sparse logistic probes.

Example commands:

```bash
python run_hallucination_eval.py --model llama --datasets gsm8k --num-examples 1000
python run_hallucination_eval.py --model phi --datasets gsm8k nq_open --num-examples 1000
```

For a small test run:

```bash
python run_hallucination_eval.py --model phi --datasets trivia_qa --num-examples 10
```

These experiments are much more hardware-dependent than the sensor experiments. A CUDA-capable GPU is recommended for reasonable runtime.

The hallucination sparse-probe code was tested with scikit-learn 1.3–1.7. Newer scikit-learn versions deprecate the `penalty` argument in `LogisticRegressionCV`; using the pinned range avoids API-transition warnings.

## Reproducing the report figures

The report figures are produced from saved JSON histories. The expected workflow is:

```bash
python sensor_grid_search.py --qk_norm --out_path results_qknorm
python make_qknorm_figs.py

python sensor_grid_search.py --mass_penalty --out_path results_masspenalty
python make_massp_figs.py
```

The figure scripts write to `report_figs/`.

## Notes on generated files

The following are generated during experiments and are intentionally ignored:

- model checkpoints: `*.pt`, `*.pth`, `*.ckpt`, `*.safetensors`;
- sensor output folders: `long_horizon_results/`, `results_qknorm/`, `results_masspenalty/`, `report_figs/`;
- hallucination output folders: `feature_cache/`, `results_llama/`, `results_phi35/`;
- Python and Jupyter cache files.

If exact trained checkpoints are needed, they should be stored separately rather than committed directly to the repository.
