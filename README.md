# Self-Boosting Vision-Language Models with Noisy Student On-Policy Self-Distillation

[![Paper](https://img.shields.io/badge/arXiv-2607.23125-b31b1b.svg)](https://arxiv.org/abs/2607.23125)
[![OpenReview](https://img.shields.io/badge/OpenReview-ICLR%202027-blue)](https://openreview.net/forum?id=6N8dYXmsNk)

This repository contains the official implementation of our ICLR 2027 paper, **Self-Boosting Vision-Language Models with Noisy Student On-Policy Self-Distillation**.

## Installation

Our implementation is built upon [KDFlow](https://github.com/songmzhang/KDFlow). We provide two options for setting up the environment: installing from source or using a pre-built Docker image.

### Option 1: Install from Source

Clone the repository and install KDFlow in editable mode:

```bash
git clone https://github.com/SakurajimaMaiii/nopd.git
cd nopd/KDFlow
pip install -e .
```

After installing PyTorch, install FlashAttention:

```bash
pip install flash_attn==2.8.3 --no-build-isolation
```

### Option 2: Docker

Alternatively, you can use the pre-built Docker image provided by KDFlow:

```bash
docker pull songmzhang/kdflow:sgl0512-torch211-cu129
```

> [!IMPORTANT]
> Please ensure that `sglang>=0.5.10` is installed to avoid potential compatibility issues.

## Training

We provide a training script, `run_nopd.sh`, for Noisy Student On-Policy Self-Distillation (NOPD).

From the root directory of this repository, launch training with:

```bash
bash run_nopd.sh
```

## Evaluation

We use the following evaluation frameworks to obtain the results reported in our paper:

- **Table 1:** Our internal evaluation code, see `eval/`.
- **Table 4:** [lmms-eval](https://github.com/evolvinglmms-lab/lmms-eval).

## Acknowledgements

Our implementation is built upon [KDFlow](https://github.com/songmzhang/KDFlow), and part of our evaluation is conducted using [lmms-eval](https://github.com/evolvinglmms-lab/lmms-eval).

We sincerely thank the authors and contributors of these projects for their valuable contributions to the open-source community.


