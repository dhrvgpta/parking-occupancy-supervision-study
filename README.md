# Parking Occupancy Supervision Study

**How much labeled data do you actually need to deploy a parking occupancy system at a never-before-seen lot?**

A systematic empirical study spanning CLIP zero-shot inference through ResNet-18 few-shot fine-tuning to full supervision — trained and evaluated on 493,000+ parking space crops, with a dataset annotation error discovery as a side contribution.

---

## The Question

Every parking occupancy paper assumes you have thousands of labeled images of the specific lot you're deploying on. In practice, every new lot looks different — different camera angles, lighting conditions, car types, space markings. Labels don't transfer. Someone has to annotate manually before deployment.

Nobody had quantified how much annotation effort is actually required.

This project draws a **supervision curve** from zero labels to full supervision and measures exactly where performance saturates.

---

## Key Results

| Model | Training Examples | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| CLIP (zero-shot) | 0 | 66.8% | 60.5% | 95.4% | 74.1% |
| ResNet-18 | 10/class | 75.5% ± 8.4% | 72.0% | 92.0% | 79.5% |
| ResNet-18 | 50/class | 80.8% ± 6.8% | 73.0% | 99.4% | 84.0% |
| ResNet-18 | 100/class | **92.7% ± 1.1%** | 88.2% | 98.6% | 93.1% |
| ResNet-18 | 500/class | 96.9% ± 0.08% | 95.2% | 98.9% | 97.0% |
| ResNet-18 | Full dataset | **99.75%** | 99.8% | 99.7% | 99.75% |

*Trained on 432,168 crops. Evaluated on 61,486 held-out test crops. 3 random seeds per few-shot setting.*

**The practical answer: ~100 labeled examples per class crosses the published 90% accuracy target on a completely held-out test set.**

---

## Three Findings Worth Reading About

### 1. The Precision-Recall Flip

CLIP and ResNet-10 fail in exactly opposite directions:

- **CLIP** (zero-shot): 95.4% recall, 60.5% precision — *overcalls occupancy*. It has seen millions of cars on the internet and labels almost everything as occupied.
- **ResNet-10** (10-shot): 92.0% recall, 72.0% precision — *but* with ±8.4% variance across seeds. Ten examples is not enough to learn a stable decision boundary.

The failure mode depends entirely on which end of the supervision spectrum you're on. This has direct implications for deployment: overcalling occupancy sends drivers to full spaces; undercalling leaves drivers circling empty ones. Which failure you can tolerate depends on your application.

### 2. Error Bars as the Story

The standard deviation across seeds collapses as supervision increases:

```
ResNet-10:   ±8.4%   — highly unstable
ResNet-100:  ±1.1%   — stabilizing
ResNet-500:  ±0.08%  — essentially deterministic
```

Few-shot learning at small sample sizes is not just lower accuracy — it's fundamentally unreliable. The error bars are not noise; they're signal about deployment readiness.

### 3. Dataset Annotation Errors Discovered

After mining the full 860,804-row predictions CSV for the most confidently wrong predictions, we found something unexpected: several cases where the model predicted "Occupied" at 100% confidence on images labeled "Empty" in the dataset — and on visual inspection, the model was correct. The images clearly contain vehicles.

This means:
- **Our reported accuracy numbers are pessimistic** — some "wrong" predictions are actually correct
- **The true accuracy ceiling of full supervision likely exceeds 99.75%**
- PKLot's 695,899 labels were manually annotated; at that scale, labeling errors are statistically inevitable

The model identified annotation errors in a decade-old benchmark dataset. That's a contribution beyond the supervision curve study itself.

---

## Architecture

```
Input: parking lot image (full lot or pre-cropped space)
         │
         ▼
┌─────────────────────────────────────┐
│         Supervision Spectrum        │
│                                     │
│  CLIP ViT-B/32 (zero-shot)          │  ← OpenAI pretrained, no fine-tuning
│       ↓                             │
│  ResNet-18 (N-shot fine-tuned)      │  ← N ∈ {10, 50, 100, 500, full}
│       ↓                             │
│  Binary classifier: Occupied/Empty  │
└─────────────────────────────────────┘
         │
         ▼
Output: per-space occupancy label + confidence score
```

The dataset pipeline converts raw PKLot COCO annotations (full lot images + bounding boxes) into individual space crops using parallelized extraction across 16 CPU cores.

---

## Infrastructure

| Component | Details |
|---|---|
| Training hardware | NVIDIA A100 SXM4-40GB (IU Big Red 200) |
| Training framework | PyTorch 2.5.1 + CUDA 12.1 |
| Job scheduler | SLURM with fail-fast shell, CUDA wheel pinning, weight caching |
| CLIP | `open_clip` ViT-B/32 with OpenAI pretrained weights |
| ResNet | `torchvision` ResNet-18 with ImageNet pretrained weights, binary head |
| Evaluation | 860,804-row predictions CSV with per-sample confidence scores |

---

## Repository Structure

```
parking-occupancy-supervision-study/
├── dataset.py                  # PKLot dataset class with split/filter support
├── clip_baseline.py            # CLIP zero-shot evaluation
├── train_classifier.py         # ResNet-18 training + evaluation with metadata
├── run_experiments.py          # Full supervision curve experiment runner
├── convert_coco_to_crops.py    # Parallelized COCO → crop converter (16-worker)
├── cache_weights.py            # Pre-cache pretrained weights before HPC job
├── analyze_failures.py         # Failure case extraction and grid visualization
├── run_bigred200.slurm         # Production SLURM script for A100 job
├── results/
│   ├── results.json            # Per-experiment mean ± std metrics
│   ├── weather_results.json    # Per-weather condition breakdowns
│   ├── predictions.csv         # 860,804 rows: experiment/seed/path/label/confidence
│   └── supervision_curve.png  # Main result plot
└── checkpoints/                # Saved model weights per experiment and seed
```

---

## Results Deep Dive

### Supervision Curve

The supervision curve shows accuracy and F1 as a function of training set size, with error bars from 3 random seeds per few-shot setting and the 90% published benchmark target marked.

Key observations from the curve shape:
- The curve does not plateau early — on this harder, more realistic dataset it continues rising through 500 samples
- Error bars are wide at 10 and 50 samples, narrow sharply by 500
- Full supervision at 99.75% is separated from the 500-shot result (96.9%) by a meaningful gap — the long tail of data still matters

### Why CLIP Underperforms

CLIP's accuracy drops from 80% (on the original PKLot segmented crops) to 66.8% (on COCO bounding box crops from full lot images). The bounding boxes produce tighter, context-free crops. CLIP's zero-shot signal relies on scene context — car shape relative to space markings, lot background, pavement texture. Strip that context and CLIP approaches random performance.

This is a useful negative result: zero-shot vision-language models are not a free lunch for deployment at new lots if your annotation pipeline produces tight crops.

---

## Running the Code

### Environment

```bash
# Python 3.11 recommended
python -m venv parking_env
source parking_env/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install open_clip_torch scikit-learn matplotlib tqdm numpy pandas Pillow
```

### Data Preparation

Download the PKLot dataset from Kaggle (`ammarnassanalhajali/pklot-dataset`) and place the `train/`, `valid/`, and `test/` folders in the project root.

Convert full lot images + COCO annotations to individual space crops:

```bash
python convert_coco_to_crops.py
# Outputs: PKLotSegmented/train/, PKLotSegmented/test/
# ~432k occupied + empty crops extracted using 14 parallel workers
```

### Run All Experiments

```bash
python cache_weights.py      # Pre-download CLIP + ResNet weights
python run_experiments.py    # Runs full supervision curve (2-4 hours on GPU)
```

Outputs: `results.json`, `predictions.csv`, `supervision_curve.png`

### On HPC (SLURM)

```bash
sbatch run_bigred200.slurm
# - Fail-fast shell with set -euo pipefail
# - CUDA 12.1 PyTorch wheel
# - Automated data structure verification
# - Weight cache sentinel to avoid re-downloading on resubmit
```

### Mine Failure Cases

```python
import pandas as pd

df = pd.read_csv("results/predictions.csv")

# Most confidently wrong predictions
failures = df[
    (df["trueLabel"] != df["predictedLabel"]) &
    (df["confidence"] > 0.85)
].sort_values("confidence", ascending=False)

print(failures[["experiment", "imagePath", "trueLabel", "predictedLabel", "confidence"]].head(20))
```

---

## Engineering Notes

A few design decisions worth calling out for anyone reading the code:

**Parallelized crop extraction** — the COCO-to-crops converter uses `ProcessPoolExecutor` with `cpu_count - 2` workers. On a 16-core machine this reduces extraction time from 20+ minutes (sequential, single-process) to under 3 minutes.

**Sentinel-based caching** — both the package install step and the weight download step in the SLURM script use sentinel files (`parking_env/.packages_ready`, `parking_env/.weights_ready`). Resubmitting a failed job skips both expensive steps automatically.

**One-pass metadata extraction** — every evaluation pass collects predictions with full metadata (lot, weather, confidence) in a single forward pass. No second evaluation pass needed for per-condition breakdowns.

**Multi-seed mean ± std** — few-shot experiments run 3 seeds and report mean ± std. For ResNet-10, seed variance is ±8.4% — larger than the gap between several adjacent points on the supervision curve. Single-seed few-shot results are not scientifically meaningful.

---

## Dataset

**PKLot** (De Almeida et al., 2015) — 695,899 individually labeled parking space images across three facilities (UFPR04, UFPR05, PUC) under three weather conditions (sunny, overcast, rainy).

This project uses the Kaggle distribution (`ammarnassanalhajali/pklot-dataset`) which packages full lot images with COCO bounding box annotations. The crop extraction pipeline in this repo converts those annotations to individual space images.

---

## References

- De Almeida et al. (2015). *PKLot: A Robust Dataset for Parking Lot Classification.* Expert Systems with Applications.
- Amato et al. (2017). *Deep Learning for Decentralized Parking Lot Occupancy Detection.* Expert Systems with Applications.
- Radford et al. (2021). *Learning Transferable Visual Models From Natural Language Supervision (CLIP).* ICML.
- He et al. (2016). *Deep Residual Learning for Image Recognition.* CVPR.

---

## Authors

**Dhruv Gupta** — guptdhru@iu.edu  
**Yadnesh Dalvi** — yadalvi@iu.edu  

Indiana University, CSCI-B 657 Computer Vision, Spring 2026
