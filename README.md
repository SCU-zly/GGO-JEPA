# DeepGGO — Multi-View Consistency V-JEPA for Chest CT World Model

> **Zero-miss, minimal overcalling** — a world model for preoperative diagnosis of invasive lung adenocarcinoma.

[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

## Overview

DeepGGO builds a **world model** for full-volume chest CT by pretraining a V-JEPA (Video Joint Embedding Predictive Architecture) backbone on ~60,000–100,000 CT volumes. The core ambition is to **break scaling laws** — achieving superior cross-center / cross-device generalization beyond what conventional data scaling would predict.

### Why a World Model for Chest CT?

Current chest CT AI relies on supervised learning with cropped nodule patches, missing global anatomical context. A world model learns to:

| Capability | Description |
|---|---|
| **B. Physical Modeling** | Learn the physical regularities of lung tissue — how anatomy constrains what can appear where |
| **C. Self-Supervised Representation** | Learn universal visual representations without labels via JEPA |
| **A. Future Prediction** | Predict lesion progression trajectories |
| **D. Multi-Modal Causal Reasoning** | Align imaging with radiology reports via grounded semantics |

### Core Innovation

We introduce **Multi-View Consistency JEPA** — an extension of V-JEPA that enforces domain-invariant representations by exposing the model to diverse "views" of the same CT volume (window-level variations, noise, artifacts) and requiring the latent space to remain consistent across them.

## Architecture

```
                      Input CT Volume (D × H × W)
                              │
              ┌───────────────┴───────────────┐
              ▼                               ▼
       View Generator 1                View Generator 2
         (Original)               (Window/Level Shift)
              │                               │
              ▼                               ▼
       z₁ = ViT-Enc(x₁)              z₂ = ViT-Enc(x₂)
              │                               │
   ┌──────────┼───────────┐                   │
   ▼          ▼           ▼                   ▼
Predictor  Grounding  Consistency ◄───────────┘
   │          │           │
   ▼          ▼           ▼
L_JEPA   L_grounding  L_consistency(z₁, z₂)
```

### Loss Function

$$\mathcal{L}_{total} = \alpha \cdot \mathcal{L}_{JEPA} + \beta \cdot \mathcal{L}_{consistency} + \gamma \cdot \mathcal{L}_{grounding}$$

- **$\mathcal{L}_{JEPA}$**: Predict masked latent-space representations (L1 loss)
- **$\mathcal{L}_{consistency}$**: MSE between representations of the same CT under different views, with EMA target
- **$\mathcal{L}_{grounding}$**: Align imaging latents to radiology report semantic embeddings

### Multi-View Generation

| View | Transformation | Simulated Domain Factor |
|------|---------------|------------------------|
| V0 | Identity | Original scan |
| V1 | Window width/level shift (±100 / ±50) | Display protocol |
| V2 | Gaussian noise (σ ∈ [0.005, 0.02]) | Scanner noise |
| V3 | Stripe/ring artifact simulation | Scanner artifacts |
| V4 | Intensity normalization variation | Preprocessing protocol |

## Key Innovations

### 1. Lesion-Aware Masking
Instead of random block masking, use lung anatomy priors + weak detection annotations to **deliberately mask lesion/suspicious regions**, forcing the predictor to "imagine" what was masked from surrounding context.

> **Effect**: Sensitivity to low-contrast GGO (ground-glass opacity) — driving toward **zero missed diagnoses**.

### 2. Multi-View Consistency
Same CT → multiple domain-perturbed views → consistency constraint in latent space.

> **Effect**: Domain-invariant representations — strong generalization to unseen scanners and hospitals **without** domain labels.

### 3. Grounded-JEPA
Align JEPA latent representations with radiology report semantics using CT-RATE paired reports, RadGenome sentence-region pairs, and ReXGroundingCT text-to-3D segmentation.

> **Effect**: Semantically meaningful representations — zero-shot generalization + clinical explainability.

## Data

### Tier-1 (In Hand / In Process) — ~60K CT Volumes

| Dataset | Volumes | Description |
|---------|---------|-------------|
| Private Multi-Center | 21,283 | 13 centers, 2008–2022, 1.0mm thin-slice, 4-task annotations |
| PN9 | 8,798 | Lung nodule detection (40,439 nodule annotations) |
| CT-RATE | 25,692 | 18 abnormality labels + paired radiology reports |
| Tuberculosis | ~4,000 | TB screening cohort |

### Tier-2 (Planned) — ~32K CT Volumes

| Dataset | Volumes | Notes |
|---------|---------|-------|
| NLST | ~26,254 | Lung cancer screening LDCT (application required) |
| STOIC | ~10,735 | COVID severity (2,000 public) |
| COPDGene | ~9,650 | Inspiratory/expiratory dual-phase |
| DeepLesion (chest) | ~10,594 | Lesion studies |

## Project Structure

```
DeepGGO/
├── README.md                         # This file
├── .gitignore
├── docs/
│   └── superpowers/
│       └── specs/
│           └── 2026-07-05-mv-jepa-design.md   # Full design specification
├── mv_jepa/                          # Multi-View JEPA module
│   ├── models/
│   │   ├── encoder.py                # ViT encoder (3D patches)
│   │   ├── predictor.py              # JEPA predictor
│   │   ├── consistency_head.py       # Consistency head
│   │   └── multi_view.py             # View generator
│   ├── data/
│   │   ├── ct_dataset.py             # CT dataloader
│   │   └── view_transforms.py        # Domain-perturbation transforms
│   ├── losses/
│   │   ├── jepa_loss.py              # JEPA prediction loss
│   │   └── consistency_loss.py       # Multi-view consistency loss
│   ├── train.py                      # Main training script
│   ├── eval.py                       # Evaluation script
│   ├── utils.py                      # Utilities
│   └── configs/                      # YAML config files
│       ├── mv_jepa_vitb.yaml         # ViT-B configuration
│       ├── mv_jepa_vits.yaml         # ViT-S configuration
│       └── baseline_vanilla.yaml     # Vanilla V-JEPA baseline
└── ggo_inf/                          # Legacy inference module
    ├── models/                       # Model implementations
    │   ├── ViT.py                    # ViT backbone
    │   ├── resnet.py                 # 3D ResNet variants
    │   ├── DenseNet.py               # 3D DenseNet
    │   └── ...
    ├── layers.py                     # Custom layer definitions
    ├── DataIter.py                   # Data iterator
    ├── model.py                      # Model factory
    └── opts.py                       # Argument parser
```

## Baseline & Evaluation Design

### Comparison Groups

| Group | Model | Data | Multi-View | Purpose |
|-------|-------|------|------------|---------|
| **B1** | ViT-S | 30K | ✗ | Traditional method (small) |
| **B2** | ViT-B | 30K | ✗ | Traditional method (limited data) |
| **B3** | ViT-B | 60K | ✗ | Traditional method (full data) |
| **O1** | ViT-S | 30K | ✓ | **Model-scale efficiency** |
| **O2** | ViT-B | 30K | ✓ | **Data efficiency** |
| **O3** | ViT-B | 60K | ✓ | **Full method** |

### Evaluation Dimensions

| Dimension | Metric | Comparison |
|-----------|--------|------------|
| **Model Scale** | Performance parity | O1 vs B2: ViT-S+MV at ViT-B level |
| **Data Efficiency** | Equal performance | O2 vs B3: 30K+MV matching 60K vanilla |
| **Training Efficiency** | Convergence speed | O1 vs B1: same setup, MV accelerates |
| **Cross-Domain** | Center-wise AUC | All groups tested on held-out centers |

## Getting Started

### Prerequisites

- Python 3.10+
- PyTorch 2.0+ with CUDA 11.8+
- 4× NVIDIA RTX 4090 (24GB each) recommended
- 64GB+ system RAM
- ~2TB storage for CT data

### Installation

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/DeepGGO.git
cd DeepGGO

# Install dependencies
pip install -r requirements.txt

# (Optional) Install NVIDIA Apex for mixed-precision training
git clone https://github.com/NVIDIA/apex
cd apex && pip install -v --disable-pip-version-check --no-cache-dir ./
```

### Training

```bash
# Vanilla V-JEPA baseline
python mv_jepa/train.py --config configs/baseline_vanilla.yaml

# Multi-View Consistency V-JEPA (ViT-B)
python mv_jepa/train.py --config configs/mv_jepa_vitb.yaml

# Multi-View Consistency V-JEPA (ViT-S, for baseline comparison)
python mv_jepa/train.py --config configs/mv_jepa_vits.yaml

# Distributed training
torchrun --nproc_per_node=4 mv_jepa/train.py --config configs/mv_jepa_vitb.yaml --distributed
```

### Evaluation

```bash
# Evaluate on downstream tasks
python mv_jepa/eval.py \
    --checkpoint path/to/checkpoint.ckpt \
    --task nodule_detection \
    --data_dir /path/to/test/data
```

## Current Status

| Stage | Status | Notes |
|-------|--------|-------|
| PN9 + Private V-JEPA pretraining | ✅ Done | 4×RTX4090, 300 epochs, loss 0.196, no collapse |
| ViT-B backbone | ✅ Done | 12 layers, 768 dim |
| Multi-View Consistency | 🔨 In Design | See [design doc](docs/superpowers/specs/2026-07-05-mv-jepa-design.md) |
| Grounded-JEPA | 🔨 Planned | CT-RATE alignment module |
| ViT-L scaling | 📋 Planned | After MV validation |
| Tier-2 data integration | 📋 Planned | Application in progress |

## References

### Methodology
- **V-JEPA**: [Revisiting Feature Prediction for Learning Visual Representations from Video](https://arxiv.org/abs/2404.08471) (Meta, 2024)
- **I-JEPA**: [Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture](https://arxiv.org/abs/2301.08243) (Meta, 2023)
- **Merlin**: [A Vision-Language Foundation Model for 3D Medical Image Analysis](https://arxiv.org/abs/2405.02136) (2024)

### Datasets
- **PN9**: SANet (TPAMI 2021) — Lung nodule detection
- **CT-RATE**: Nature Biomedical Engineering (2026) — Chest CT with reports
- **RadGenome**: Region-level grounding on chest CT
- **ReXGroundingCT**: Text-to-3D segmentation (CT-RATE subset, Nat. BME 2026)

### Scaling Laws
- Kaplan et al., "Scaling Laws for Neural Language Models" (2020)
- Zhai et al., "Scaling Vision Transformers" (CVPR 2022)
- Cherti et al., "Reproducible scaling laws for contrastive language-image learning" (CVPR 2023)

## License

MIT License — see [LICENSE](LICENSE) file for details.

---

*DeepGGO Research Group · Chest CT World Model · 2026*
