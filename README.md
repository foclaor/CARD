# CARD — Cross-Modal Adaptive Recognition of TCM Decoction Pieces

Reference implementation of the paper's method: **CLIP + CGGM + GRL**, i.e. a
frozen CLIP ViT-B/32 backbone with

| Component | Full name | Role |
|---|---|---|
| **CGGM** | Cross-modal Gated Modulation | Learns a per-sample gate `g = σ(W₂·ReLU(W₁·[v; u] + b₁) + b₂)` and fuses visual `v` and textual `u` features as `g·v + (1−g)·u` |
| **GRL** | Gradient Reversal Layer | Adversarial branch that removes herb-species information from the fused embedding, keeping only processing-degree information |
| **Dual heads** | — | One head predicts the processing degree (4 classes), the other (behind GRL) predicts the herb species |

The model is implemented as `SimpleML_CLIP_VG` in
[`models/clip_vg.py`](models/clip_vg.py); the training / ablation entry point is
[`train_ablation_studies.py`](train_ablation_studies.py)

---

## Repository structure

```
.
├── train_ablation_studies.py   # training script (full model + ablations)
├── models/
│   ├── clip_vg.py              # CLIP encoders, CGGM, GRL, SimpleML_CLIP_VG
│   ├── vl_transformer.py       # vision-language transformer block
│   ├── modality_modulation.py  # modality modulation module
│   └── clip/                   # package placeholder used by relative imports
├── datasets/
│   └── multimodal_dataset.py   # TCM image + text dataset / LOSO splits
├── utils/
│   └── misc.py                 # MetricLogger, SmoothedValue, NestedTensor helpers
├── requirements.txt
└── README.md
```

No datasets, checkpoints, logs or result files are included.

---

## Installation

```bash
conda create -n card python=3.10 -y
conda activate card

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt

# CLIP (OpenAI)
pip install git+https://github.com/openai/CLIP.git
```

CLIP ViT-B/32 weights are downloaded automatically on first run.

---

## Data

### TCM decoction pieces (main task)

```
multimodal_dataset/
├── images/            # *.JPG
└── metadata.json      # list of records
```

Each record carries the image path, the herb name, the processing level, and the
four text fields used as modality input:

```json
{
  "id": "蒲黄_不及_001",
  "image_path": "images/ph_bj_IMG_6516.JPG",
  "herb_name": "蒲黄",
  "processing_level": "不及",
  "class_id": 1,
  "appearance_text": "...",
  "processing_text": "...",
  "effect_text": "...",
  "property_text": "..."
}
```

Processing levels are the four ordinal states `生品 / 不及 / 适中 / 太过`
(raw / under-processed / properly processed / over-processed).

Cross-species splits (leave-one-species-out) are read from `--split_root`
(`./data/tcm` by default). They are generated from `metadata.json`; the split
files are not redistributed here.

### Protocol

- **LOSO**: 13 herb species; one species is held out for testing, the remaining
  12 are used for training.
- **1-shot**: one support image per species and per class (12 × 4 = 48 images).
- Evaluation metrics: accuracy, macro-F1, precision, recall.
- Texts are de-identified: all four processing states of a species share the
  same description, so the model must rely mainly on visual evidence.

---

## Training

Full model (CGGM + GRL), holding out one herb:

```bash
python train_ablation_studies.py \
  --data_root ./multimodal_dataset \
  --split_root ./data/tcm \
  --target_species 山楂 \
  --ablation_type full \
  --epochs 15 --batch_size 8 --lr 1e-4 \
  --k_shot 1 --species_lambda 0.05 \
  --model ViT-B/32 --num_classes 4 --num_species 13 \
  --output_dir ./outputs/ablation_studies
```

Available `--ablation_type` values (see `models/clip_vg.py` for the switches):

| Value | Configuration |
|---|---|
| `full` | CGGM fusion + GRL adversarial branch (the proposed model) |
| `no_cggm_no_grl` | baseline: average fusion, no GRL |
| `no_cggm_with_grl` | GRL only |
| `with_cggm_no_grl` | CGGM only |
| `mhfn` | multi-head fusion comparison |
| `cdan` | conditional domain adversarial comparison |

Default hyper-parameters: AdamW-style optimizer with lr = 1e-4, batch size 8,
15 epochs, 1-shot support set, GRL weight λ = 0.05.

---

## Ablation results (TCM, 4-class processing degree)

CGGM ablation:

| Configuration | Accuracy (%) | Macro-F1 |
|---|---|---|
| Full model (CGGM + GRL) | **96.3** | **0.955** |
| Average fusion, no CGGM | — | — |
| Fixed 0.5:0.5 fusion | — | — |

GRL strength (λ) ablation:

| λ | Accuracy (%) | Macro-F1 |
|---|---|---|
| 0.00 (no GRL) | 90.7 | 0.895 |
| 0.01 | 95.5 | 0.945 |
| **0.05** | **96.3** | **0.955** |
| 0.10 | 83.9 | 0.820 |

The results show that both parts matter: removing GRL costs 5.6 accuracy points,
and too strong an adversarial weight (λ = 0.10) collapses the accuracy to 83.9%.

---

## Notes

- The frozen CLIP encoder is shared by the visual and textual branches; only
  the projection layers, CGGM gate, and the two classification heads are trained.
- Images are resized to 224 × 224 (ViT-B/32) and normalized with the CLIP
  statistics.
- On an 8 GB GPU, run a single job at a time.

---

## License

Released for academic and research use. Third-party components (CLIP,
torchvision) keep their original licenses.
