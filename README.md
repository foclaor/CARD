# CFDNet — Cross-Domain Few-Shot Recognition of TCM Decoction Pieces

Reference implementation of the paper's core method for **TCM decoction-piece
processing-degree recognition** (4 ordinal states: raw / under-processed /
properly processed / over-processed) and for its **cross-domain generalization**
evaluation on PACS and Office-Home.

The core contribution is a lightweight module stack built on a frozen CLIP
ViT-B/32 backbone:

| Module | Full name | Role |
|---|---|---|
| **CAMFN** | Class-Adaptive Modal Fusion Network | Three-way gated fusion of visual, textual and interaction features |
| **FIDM** | Feature Invariance Decoupling Module | Adversarial (GRL) decoupling that removes herb/species information and keeps processing-state information |
| **DTCM** | Dual-Task Classification Module | Joint processing-state + auxiliary-task classification heads |

`CFDNet = CAMFN + FIDM + DTCM` on top of CLIP, used as "Ours" in all comparisons.

---

## Repository structure

```
.
├── new_method/
│   ├── _cgcam_modules.py          # CAMFN / FIDM / DTCM implementations (core)
│   └── train_hybrid_improved.py   # TCM training script: LOSO + 1-shot few-shot
├── models/
│   └── clip_core.py               # Frozen CLIP backbone + CGGM fusion + dual heads
├── datasets/
│   └── multimodal_dataset.py      # TCM multimodal dataset (image + text metadata)
├── pacs_models.py                 # CFDNet + 7 baselines (PACS / Office-Home)
├── pacs_dataset.py                # PACS dataset loader (LODO, 1-shot)
├── officehome_dataset.py          # Office-Home dataset loader (LODO, 1-shot)
├── train_pacs.py                  # PACS training / evaluation
├── train_officehome.py            # Office-Home training / evaluation
├── run_oh_sweep.py                # Batch driver: 8 methods × 4 domains × 5 seeds
├── summarize_oh.py                # Result table + paired t-test
├── pacs_text_prompts.json         # Class-name text prompts for PACS
├── requirements.txt
└── README.md
```

No datasets, checkpoints, logs or result files are included in this repository.

---

## Installation

```bash
conda create -n cfdnet python=3.10 -y
conda activate cfdnet

# PyTorch (pick the build matching your CUDA version)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

pip install -r requirements.txt
# CLIP backbone (OpenAI)
pip install git+https://github.com/openai/CLIP.git
```

The CLIP ViT-B/32 weights are downloaded automatically on first use.

---

## Data preparation

### 1. TCM decoction pieces (main task)

The dataset is not redistributed. Expected layout:

```
multimodal_dataset/
├── images/                  # *.JPG
└── metadata.json            # list of records
```

Each `metadata.json` record uses the following fields:

```json
{
  "id": "蒲黄_不及_001",
  "image_path": "images/ph_bj_IMG_6516.JPG",
  "herb_name": "蒲黄",
  "processing_level": "不及",     // 生品 / 不及 / 适中 / 太过
  "class_id": 1,
  "appearance_text": "...",
  "processing_text": "...",
  "effect_text": "...",
  "property_text": "..."
}
```

The protocol is **leave-one-species-out (LOSO)**: 13 herb species, one held out
for testing, the remaining 12 used for training; **1-shot** support set
(1 image per species per class). Texts are de-identified (all four processing
states of a species share the same description), so the model must rely on
visual cues only.

### 2. PACS

Download from the official source and arrange as:

```
datasets/pacs_raw/PACS/{photo,art_painting,cartoon,sketch}/<class>/*.jpg
```

### 3. Office-Home

```
datasets/office_home/OfficeHomeDataset_10072016/{Art,Clipart,Product,Real World}/<class>/*.jpg
```

---

## Usage

### TCM: LOSO + 1-shot

```bash
python new_method/train_hybrid_improved.py \
  --data_root ./multimodal_dataset \
  --target_species 蒲黄 \
  --epochs 100 --lr 5e-5 --k_shot 1 \
  --species_lambda 0.1 \
  --output_dir ./outputs/improved_hybrid
```

### PACS: leave-one-domain-out

```bash
python train_pacs.py --data-dir ./datasets/pacs_raw/PACS \
  --model ours --neutral_text --lodo \
  --seeds 42,123,456,789,2024 --results-dir results_pacs
```

### Office-Home: leave-one-domain-out

```bash
# all 8 methods (7 baselines + Ours)
python run_oh_sweep.py --results-dir results_oh_general --parallel 1

# tuned Ours
python run_oh_sweep.py --models ours --results-dir results_oh_ours_opt \
  --extra "--tta --text-freeze --ema --lambda-grl 0.01 --ensemble 3" --parallel 1

# summary table + paired t-test
python summarize_oh.py --results-dir results_oh_ours_opt --ours ours
```

> On an 8 GB GPU, run one heavy job at a time (`--parallel 1`). Running two
> full-model jobs simultaneously triggers memory thrashing on Windows (WDDM).

---

## Results

### PACS (1-shot, leave-one-domain-out, mean over 5 seeds)

| Method | art_painting | cartoon | photo | sketch | Avg |
|---|---|---|---|---|---|
| Simple Fusion | 0.8505 | 0.8969 | 0.8791 | 0.7367 | 0.8408 |
| DANN | 0.8684 | 0.9111 | 0.9582 | 0.7436 | 0.8703 |
| MP-DistillFormer | 0.8388 | 0.9112 | 0.9059 | 0.7400 | 0.8490 |
| LDC-CLIP | 0.7939 | 0.8887 | 0.9635 | 0.7589 | 0.8513 |
| CLIP Fine-tuning | 0.2048 | 0.2336 | 0.2170 | 0.2335 | 0.2222 |
| MMA | 0.8428 | 0.8727 | 0.9379 | 0.7400 | 0.8483 |
| MHFN | 0.8882 | 0.8738 | 0.9000 | 0.7511 | 0.8533 |
| **Ours (CFDNet)** | **0.9087** | **0.9189** | 0.9436 | 0.7289 | **0.8750** |

### Office-Home (1-shot, leave-one-domain-out, mean over 5 seeds)

| Domain | SimpleFn | DANN | MPF | LDC | CLIP-FT | MMA | MHFN | **Ours** |
|---|---|---|---|---|---|---|---|---|
| Art | 0.6255 | 0.6209 | 0.5783 | 0.6251 | 0.0253 | 0.4432 | 0.6058 | **0.6395** |
| Clipart | 0.5282 | 0.5344 | 0.5071 | 0.5479 | 0.0196 | 0.3941 | 0.5014 | **0.5551** |
| Product | 0.6233 | 0.6232 | 0.5856 | **0.6594** | 0.0183 | 0.4742 | 0.6072 | 0.6549 |
| RealWorld | 0.6693 | 0.6790 | 0.6333 | **0.7023** | 0.0169 | 0.5005 | 0.6500 | 0.6942 |
| **Avg** | 0.6116 | 0.6144 | 0.5761 | 0.6337 | 0.0200 | 0.4530 | 0.5911 | **0.6359** |

Paired t-test over 20 (domain × seed) pairs shows Ours significantly better than
6 of 7 baselines (p < 0.01); the margin over the strongest baseline (LDC-CLIP)
is +0.0022 with p = 0.68, i.e. comparable-but-not-significant.

---

## Notes on the evaluation protocol

- Backbone: CLIP ViT-B/32, first 8 layers frozen, top 4 layers fine-tuned
  (except CLIP Fine-tuning, which trains the full model).
- Optimization: AdamW, lr = 1e-4, weight decay = 1e-4, batch size 8,
  15 epochs, cosine schedule with 2 warm-up epochs, GRL weight lambda = 0.05.
- Text protocol: `--neutral_text` degrades the image-paired text to a neutral
  prompt ("a photo") for all methods, which keeps the comparison fair for
  generic-object datasets (PACS / Office-Home).
- Tuning recipe for Ours on Office-Home: `--tta --text-freeze --ema
  --lambda-grl 0.01 --ensemble 3` (improves the mean from 0.5906 to 0.6359).

---

## License

Released for academic and research use. Third-party components (CLIP,
torchvision) keep their original licenses.
