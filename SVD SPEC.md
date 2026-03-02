# Linear Probe Convergence Experiment — Implementation Spec
## Research goal
Test whether neural network representations converge toward a common encoding of
known ground-truth factors of variation, and whether that convergence increases
with model scale. This is a direct test of Gap A in the Platonic Representation
Hypothesis: models converging *toward reality*, not just toward each other.

## What success looks like
Two concrete findings, either of which is publishable:
1. **Probe accuracy convergence**: larger/better models encode the same ground-truth
   factors with the same accuracy profile → supports PRH
2. **Weight vector alignment (Procrustes)**: larger/better models not only encode
   the same factors but represent them in geometrically aligned directions →
   strongly supports PRH

A negative result on either (accuracy converges but geometry doesn't, or neither
converges) is equally valuable — it precisely bounds what "representational
convergence" actually means.

---

## Dataset: 3D Shapes

**Source**: `gs://3d-shapes/3dshapes.h5` (Google Cloud, public)
**Size**: 480,000 images, 64×64 RGB
**Format**: HDF5 with keys `images` (uint8) and `labels` (float32)

### Ground-truth factors (the "reality" of this world)

| Factor | Key index | Type | N values | Range |
|--------|-----------|------|----------|-------|
| Floor hue | 0 | continuous | 10 | [0, 1] |
| Wall hue | 1 | continuous | 10 | [0, 1] |
| Object hue | 2 | continuous | 10 | [0, 1] |
| Object scale | 3 | continuous | 8 | [0.75, 1.25] |
| Object shape | 4 | categorical | 4 | {0,1,2,3} |
| Object orientation | 5 | continuous | 15 | [-30, 30] degrees |

All 480,000 images are the Cartesian product of these values (10×10×10×8×4×15 = 480,000).

### Download instructions
```bash
pip install gcsfs
python -c "
import gcsfs
fs = gcsfs.GCSFileSystem(token='anon')
fs.get('gs://3d-shapes/3dshapes.h5', 'data/3dshapes.h5')
"
```
Or with gsutil: `gsutil cp gs://3d-shapes/3dshapes.h5 data/`

---

## Models to evaluate

Select models spanning a range of scales and training objectives.
All models should be evaluated with frozen weights (no fine-tuning).

### Tier 1 — Vision models (primary)
These can be evaluated directly on 3D Shapes images.

| Model ID | Architecture | Params | Training objective | Source |
|----------|-------------|--------|-------------------|--------|
| `resnet18_imagenet` | ResNet-18 | 11M | Supervised classification | torchvision |
| `resnet50_imagenet` | ResNet-50 | 25M | Supervised classification | torchvision |
| `vit_small_imagenet` | ViT-S/16 | 22M | Supervised classification | timm |
| `vit_base_imagenet` | ViT-B/16 | 86M | Supervised classification | timm |
| `dino_vits8` | ViT-S/8 | 22M | Self-supervised (DINO) | torch hub |
| `dino_vitb8` | ViT-B/8 | 86M | Self-supervised (DINO) | torch hub |
| `clip_vit_b32` | ViT-B/32 | 86M | Contrastive (CLIP) | openai/clip |
| `clip_vit_l14` | ViT-L/14 | 307M | Contrastive (CLIP) | openai/clip |

### Tier 2 — Language models on captions (optional, cross-modal test)
3D Shapes has no captions natively. Generate template captions:
`"A [shape] with [object_hue] color on a [floor_hue] floor and [wall_hue] wall, scale [scale], oriented at [orientation] degrees."`

| Model ID | Architecture | Params | Training objective | Source |
|----------|-------------|--------|-------------------|--------|
| `bert_base` | BERT-base | 110M | MLM | huggingface |
| `bert_large` | BERT-large | 340M | MLM | huggingface |
| `roberta_large` | RoBERTa-large | 355M | MLM | huggingface |

---

## Repo structure

```
linear_probe_experiment/
├── data/
│   └── 3dshapes.h5                  # downloaded separately
├── configs/
│   └── experiment.yaml              # all hyperparameters
├── src/
│   ├── dataset.py                   # 3D Shapes dataset class + caption generator
│   ├── models.py                    # model loading + representation extraction
│   ├── probes.py                    # linear probe training and evaluation
│   ├── alignment.py                 # Procrustes analysis + convergence metrics
│   └── visualize.py                 # all plots
├── scripts/
│   ├── 01_extract_representations.py
│   ├── 02_train_probes.py
│   ├── 03_compute_alignment.py
│   └── 04_make_plots.py
├── outputs/
│   ├── representations/             # saved .npy files per model
│   ├── probes/                      # saved probe weights + accuracy scores
│   └── figures/                     # output plots
├── requirements.txt
└── README.md
```

---

## Stage 1: Dataset and representations
**Runs on**: GPU (fast) or Mac M1 (slow but works for small subsets)
**Output**: `outputs/representations/{model_id}_reps.npy` and `outputs/representations/{model_id}_labels.npy`

### 1.1 Dataset class (`src/dataset.py`)
Implement `ThreeDShapesDataset(torch.utils.data.Dataset)`:
- Load HDF5 file using `h5py` (lazy loading — do NOT load all 480K images into memory at once)
- Accept a `subsample` argument (int or None). If provided, select a stratified subsample maintaining balance across shape categories
- `__getitem__` returns `(image_tensor, label_vector)` where:
  - `image_tensor`: float32 tensor of shape (3, 64, 64), normalized to ImageNet mean/std
  - `label_vector`: float32 tensor of shape (6,) with raw factor values
- Implement `get_caption(label_vector) -> str` for Tier 2 models using the template above

### 1.2 Model loader (`src/models.py`)
Implement `load_model(model_id: str) -> (model, preprocess_fn)`:
- Load each model from its source with pretrained weights
- Return the model in eval mode with `requires_grad=False` on all parameters
- For each model, define `extract_representation(model, batch) -> torch.Tensor`:
  - ResNets: use output of `layer4` average pooling (before final FC layer)
  - ViTs: use the [CLS] token output from the final transformer block
  - CLIP: use `model.encode_image(batch)`
  - BERT/RoBERTa: use the [CLS] token from the final layer

Implement `extract_all_representations(model_id, dataset, device, batch_size=256) -> (reps_array, labels_array)`:
- Run model over full dataset in batches
- Concatenate and return as numpy arrays of shape (N, D) and (N, 6)
- Save to `outputs/representations/` with model_id as filename stem
- Log progress with tqdm

### 1.3 Extraction script (`scripts/01_extract_representations.py`)
- Accept `--models` (list of model IDs, default: all Tier 1)
- Accept `--subsample` (default: 50000 — enough for stable probes, fast to extract)
- Accept `--device` (default: 'cuda' if available, else 'mps', else 'cpu')
- Skip models where output file already exists (allow `--force` to override)

### Verification checklist Stage 1
- [ ] `outputs/representations/resnet18_imagenet_reps.npy` exists, shape (50000, 512)
- [ ] `outputs/representations/resnet18_imagenet_labels.npy` exists, shape (50000, 6)
- [ ] Quick sanity: `np.unique(labels[:, 4])` returns `[0, 1, 2, 3]` (4 shapes)
- [ ] Representations are not all zeros or NaN
- [ ] At least 4 models extracted before proceeding

---

## Stage 2: Linear probe training
**Runs on**: CPU or Mac M1 (sklearn, not GPU-bound)
**Output**: `outputs/probes/{model_id}_probe_results.json` and `outputs/probes/{model_id}_probe_weights.npy`

### 2.1 Probe trainer (`src/probes.py`)

Implement `train_probe(X: np.ndarray, y: np.ndarray, factor_name: str, factor_type: str) -> ProbeResult`:

**For categorical factors** (`factor_type='categorical'`, applies to: object shape):
- Use `sklearn.linear_model.LogisticRegression(max_iter=1000, C=1.0)`
- Evaluate with balanced accuracy (handles class imbalance)
- Weight vector W has shape (n_classes, D) — one direction per class

**For continuous factors** (`factor_type='continuous'`, applies to: all hue factors, scale, orientation):
- Use `sklearn.linear_model.Ridge(alpha=1.0)`
- Evaluate with R² score
- Weight vector W has shape (D,) — one direction

**Always**:
- Standardize X before fitting: `sklearn.preprocessing.StandardScaler`
- Use 80/20 train/test split, stratified by shape category
- Return a `ProbeResult` dataclass containing:
  - `factor_name`: str
  - `factor_type`: str  
  - `score`: float (balanced accuracy or R²)
  - `weight_vector`: np.ndarray (the learned W, un-normalized, in original D-dim space)
  - `scaler_mean`: np.ndarray (for reproducibility)
  - `scaler_std`: np.ndarray

Implement `train_all_probes(model_id: str) -> dict`:
- Load representations and labels from `outputs/representations/`
- Train one probe per factor (6 probes total)
- Save results to `outputs/probes/{model_id}_probe_results.json`
- Save weight matrix (6 × D) to `outputs/probes/{model_id}_probe_weights.npy`
  - For categorical factors, save the mean of class weight vectors (centroid direction)
  - This gives one vector per factor regardless of factor type

### 2.2 Probe training script (`scripts/02_train_probes.py`)
- Accept `--models` (list of model IDs)
- For each model, call `train_all_probes`
- Print a summary table: rows are models, columns are factors, cells are scores
- Skip models where probe files already exist

### Verification checklist Stage 2
- [ ] `outputs/probes/resnet18_imagenet_probe_results.json` exists
- [ ] Object shape score > 0.6 for at least one model (it's the easiest factor)
- [ ] All 6 factors have a score entry
- [ ] `outputs/probes/resnet18_imagenet_probe_weights.npy` has shape (6, D) where D=512 for ResNet18
- [ ] Hue probes score higher than orientation for most models (hue is visually obvious)

---

## Stage 3: Convergence metrics and Procrustes alignment
**Runs on**: CPU or Mac M1
**Output**: `outputs/alignment_results.json`

### 3.1 Accuracy convergence (`src/alignment.py`)

Implement `compute_accuracy_convergence(probe_results: dict) -> pd.DataFrame`:
- Input: dict mapping model_id → probe_results dict
- Output: DataFrame with models as rows, factors as columns, scores as values
- Compute pairwise Spearman correlation between accuracy vectors across models
- Compute variance of each factor's score across models (low variance = convergence)
- Return both the score matrix and the pairwise correlation matrix

### 3.2 Procrustes alignment of weight vectors

This is the core of the experiment. Implement in `src/alignment.py`:

```
compute_procrustes_alignment(weight_matrices: dict, n_components: int = 6) -> dict
```

**Input**: dict mapping model_id → weight matrix of shape (6, D_model)

**Step-by-step**:

1. **Reduce each weight matrix to a common dimensionality** using PCA:
   - For each model, run `sklearn.decomposition.PCA(n_components=n_components)`
   - Fit PCA on the weight matrix (6 × D), transform to get (6 × n_components)
   - This gives you a 6×6 matrix (6 factors, 6 principal directions) for each model
   - Normalize each row to unit length (we care about direction, not magnitude)

2. **For each pair of models, run Procrustes**:
   - Use `scipy.spatial.procrustes(A, B)` which returns (standardized_A, standardized_B, disparity)
   - Disparity is the Procrustes distance — smaller means more geometrically aligned
   - Store all pairwise distances in a symmetric matrix

3. **Return**:
   - Pairwise Procrustes distance matrix (N_models × N_models)
   - Per-model mean Procrustes distance to all others (a single "alignment score" per model)

**Important note on PCA sign ambiguity**: PCA components can flip sign arbitrarily.
Before running Procrustes, align signs by making the largest-magnitude element of
each component positive. This is a standard fix for comparing PCA subspaces.

### 3.3 Alignment script (`scripts/03_compute_alignment.py`)
- Load all probe results and weight matrices
- Run `compute_accuracy_convergence`
- Run `compute_procrustes_alignment`
- Save everything to `outputs/alignment_results.json`
- Print pairwise Procrustes distance matrix to terminal

### Verification checklist Stage 3
- [ ] Procrustes distance matrix is symmetric
- [ ] Diagonal entries are 0 (model aligned with itself)
- [ ] Distances are in [0, 1] range (Procrustes distance is normalized by scipy)
- [ ] CLIP and DINO models should have smaller distances to each other than to ResNets (sanity check)

---

## Stage 4: Plots
**Runs on**: CPU or Mac M1
**Output**: `outputs/figures/*.png`

All figures should use matplotlib with a clean style. Each figure saved at 300 DPI.

### Figure 1: Probe accuracy heatmap
- Rows: models (ordered by parameter count)
- Columns: 6 ground-truth factors
- Color: probe score (balanced accuracy or R²)
- This shows which models encode which factors

### Figure 2: Accuracy convergence across model scale
- X-axis: model size (parameter count, log scale)
- Y-axis: probe score
- One line per ground-truth factor
- Shows whether accuracy on each factor converges as models scale

### Figure 3: Pairwise Procrustes distance matrix
- N_models × N_models heatmap
- Lower diagonal values = more geometrically aligned
- Annotate diagonal with model names

### Figure 4: Procrustes distance vs model scale
- X-axis: model size (parameter count, log scale)
- Y-axis: mean Procrustes distance to all other models
- Shows whether geometric alignment increases with scale
- This is the key plot for the PRH claim

### Figure 5: Per-factor weight vector alignment
- For each factor: how aligned are the "direction of this factor" vectors across models?
- Computed as mean pairwise cosine similarity of projected weight vectors
- Bar chart: one bar per factor, height = mean alignment
- Shows which factors are represented similarly across models and which aren't

---

## Experiment config (`configs/experiment.yaml`)

```yaml
data:
  path: data/3dshapes.h5
  subsample: 50000
  seed: 42

models:
  tier1:
    - resnet18_imagenet
    - resnet50_imagenet
    - vit_small_imagenet
    - vit_base_imagenet
    - dino_vits8
    - dino_vitb8
    - clip_vit_b32
    - clip_vit_l14
  tier2: []  # set to bert_base etc. to enable cross-modal

probes:
  train_frac: 0.8
  ridge_alpha: 1.0
  logistic_C: 1.0
  max_iter: 1000
  random_state: 42

alignment:
  n_pca_components: 6
  procrustes_n_components: 6

extraction:
  batch_size: 256
  num_workers: 0  # 0 for MPS compatibility
```

---

## Requirements

```
torch>=2.0.0
torchvision>=0.15.0
timm>=0.9.0
transformers>=4.35.0
open-clip-torch>=2.20.0
h5py>=3.9.0
gcsfs>=2023.6.0
numpy>=1.24.0
scipy>=1.11.0
scikit-learn>=1.3.0
pandas>=2.0.0
matplotlib>=3.7.0
seaborn>=0.12.0
tqdm>=4.65.0
pyyaml>=6.0
```

---

## Implementation order for Claude Code

Work through stages sequentially. Do not proceed past a stage until all verification
checklist items pass.

**Stage 1** (start here):
1. Write `src/dataset.py` — test with a quick `__main__` block that loads 5 samples and prints shapes
2. Write `src/models.py` — test by loading ResNet18 and extracting representations for a batch of 4 images
3. Write `scripts/01_extract_representations.py` — run for ResNet18 only first, check output shapes
4. Run for all Tier 1 models

**Stage 2**:
1. Write `src/probes.py` — test on ResNet18 representations
2. Write `scripts/02_train_probes.py` — run for all models
3. Inspect summary table — sanity check scores before proceeding

**Stage 3**:
1. Write `src/alignment.py` — test `compute_procrustes_alignment` on two models first
2. Write `scripts/03_compute_alignment.py`

**Stage 4**:
1. Write `src/visualize.py`
2. Write `scripts/04_make_plots.py`
3. Check all 5 figures render correctly

---

## Key design decisions and their rationale

**Why 50,000 subsample?** Full 480K is overkill for probe training — logistic/ridge regression converges well before that. 50K gives stable estimates and extracts in ~10 minutes per model on GPU.

**Why standardize representations before probing?** Probe weights are only comparable across models if the input scale is normalized. Without this, a model with large-magnitude activations would produce large-magnitude weights even if the direction is the same.

**Why PCA to 6 dimensions before Procrustes?** Each model has a different D. You can't compare a (6 × 512) matrix to a (6 × 768) matrix directly. PCA projects both into the same 6D space (6 = number of factors). The choice of 6 is principled: we're asking whether the 6-dimensional subspace spanned by the factor directions is the same across models.

**Why Procrustes on weight vectors (not representations)?** Weight vectors directly encode "the direction of each ground-truth factor" in the representation space. Comparing them tells you about the geometric organization of *meaningful structure*, not just the overall point cloud geometry. It's a sharper test of whether models have discovered the same internal coordinate system for reality's factors.

**Why balanced accuracy for shape?** The shape factor has 4 values, each with equal representation in the dataset. Standard accuracy works fine here, but balanced accuracy is more robust if subsample stratification isn't perfect. Consistent to use it throughout for categorical factors.