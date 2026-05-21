# Model Size vs Runtime Scaling: 3D Object Detection on Argoverse-1

**Course:** MSML 605  
**Authors:** Sreya Nagulapati, Swetha Rathinavelu Saravanakumar  

---

## Project Overview

This project conducts a systematic empirical study of ResNet backbone scaling in a 3D object detection pipeline evaluated on the Argoverse-1 dataset. Twelve model configurations spanning four depths (ResNet-18, 34, 50, 101) and three width multipliers (0.5×, 1.0×, 2.0×) are benchmarked on an NVIDIA T4 GPU. Metrics collected include inference latency, theoretical FLOP counts, parameter counts, GPU memory consumption, roofline analysis, and mean average precision (mAP).

---

## Repository Structure

```
msml605_project/
│
├── GBU_from_Scratch_mAP.ipynb   # Main notebook: full pipeline (training, profiling, evaluation)
│
├── results/                      # Pre-generated CSV outputs from runtime
│   ├── flop_counts.csv           # GFLOPs, parameter counts, peak memory per config
│   ├── timing_results.csv        # Mean and std inference latency per config
│   ├── roofline_analysis.csv     # Arithmetic intensity, TFLOPS, compute/memory bound labels
│   ├── map_results.csv           # mAP per configuration
│   ├── nvidia_smi_memory.csv     # System-level GPU memory from nvidia-smi
│   └── profiler_results.csv      # Operator-level CUDA profiling (ResNet-18/50/101 at 1.0×)
│
└── README.md                     # This file
```

---

## Environment Requirements

| Component | Requirement |
|-----------|-------------|
| Platform | Google Colab Pro (recommended) or local machine with NVIDIA GPU |
| GPU | NVIDIA T4 (to reproduce exact results); any CUDA-capable GPU for general runs |
| Python | 3.9 or higher |
| CUDA | 11.7 or higher |

> **Important:** Results in the paper were produced on Google Colab Pro with a T4 GPU. Running on different hardware will produce different latency and memory measurements.

---

## Environment Setup

### Option A: Google Colab (Recommended)

1. Go to [https://colab.research.google.com](https://colab.research.google.com)
2. Upload `GBU_from_Scratch_mAP.ipynb` via **File → Upload notebook**
3. Set the runtime to GPU:  
   **Runtime → Change runtime type → Hardware accelerator → GPU (T4)**
4. Mount Google Drive when prompted (the notebook saves checkpoints and results to Drive)
5. Proceed to the **Dependency Installation** section below

### Option B: Local Machine

Ensure you have:
- An NVIDIA GPU with CUDA support
- Anaconda or Miniconda installed

```bash
# Create and activate a virtual environment
conda create -n msml605 python=3.10 -y
conda activate msml605

# Install PyTorch with CUDA (adjust cu118 to match your CUDA version)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

---

## Dependency Installation

All dependencies can be installed by running the first two cells of the notebook, or manually via:

```bash
pip install open3d
pip install fvcore
pip install timm
pip install opencv-python
pip install matplotlib seaborn scipy pandas tqdm scikit-learn Pillow
```

### Full dependency list

| Package | Purpose |
|---------|---------|
| `torch`, `torchvision` | Deep learning framework |
| `timm` | Pretrained ResNet backbone variants |
| `open3d` | Reading `.ply` LiDAR point cloud files |
| `fvcore` | Theoretical FLOP and parameter counting |
| `opencv-python` | Image loading and preprocessing |
| `matplotlib`, `seaborn` | Plotting and visualization |
| `scipy` | Linear regression for scaling analysis |
| `pandas` | Data management and CSV export |
| `tqdm` | Progress bars during training |
| `scikit-learn` | AP computation utilities |
| `Pillow` | Image I/O |

---

## Dataset Setup

This project uses the **Argoverse-1 3D Tracking dataset**.

1. Download the dataset from the official source:  
   [https://www.argoverse.org/av1.html#download-link](https://www.argoverse.org/av1.html#download-link)  
   Download the **3D Tracking** split (specifically `argoverse-tracking_train1.zip` or equivalent).

2. Upload the zip file to your **Google Drive** (for Colab) or place it in a local directory.

3. In the notebook, update the path in the data loading cell to point to your zip file:
   ```python
   zip_path = "/content/drive/MyDrive/argoverse-tracking_train1.zip"
   extract_path = "/content/argoverse_data"
   ```

4. The notebook will automatically extract the dataset and discover sequences.

**Expected dataset structure after extraction:**
```
argoverse_data/
├── <uuid-sequence-1>/
│   ├── lidar/                          # .ply LiDAR sweep files
│   ├── per_sweep_annotations_amodal/   # .json 3D bounding box annotations
│   ├── ring_front_center/              # .jpg camera images
│   └── ...                            # other camera directories
├── <uuid-sequence-2>/
└── ...
```

---

## Running the Notebook

Open `GBU_from_Scratch_mAP.ipynb` and run cells sequentially. The notebook is organized into the following sections:

### Section 1 — Install Dependencies
Installs `open3d` and `fvcore`. Run once per Colab session.

### Section 2 — Imports and Setup
Imports all libraries and defines helper functions for timestamp synchronization, annotation loading, and image preprocessing.

### Section 3 — Dataset Loading
Mounts Google Drive, extracts the dataset zip, discovers sequences, and applies a 70/30 train/val split (random seed 42). Creates `ArgoverseDataset` objects and `DataLoader` instances with batch size 4.

### Section 4 — Model Architecture
Defines the three-component detection pipeline:
- `Detector3D`: ResNet backbone (via timm) + FPN neck + 3D detection head
- Supports all 12 depth × width configurations via the `BACKBONE_CONFIG` dictionary

### Section 5 — Training
Trains all 12 configurations for 8 epochs using AdamW (lr=1e-4, weight decay=1e-4) with BCEWithLogitsLoss (positive weight=10.0). Checkpoints are saved to Google Drive at:
```
/content/drive/MyDrive/msml605_checkpoints/resnet{depth}_w{width_mult}.pth
```
If a checkpoint already exists for a configuration, training is skipped automatically.

> **Note:** Training all 12 configurations sequentially is time-intensive. On a T4 GPU, each configuration takes approximately 20–40 minutes for 8 epochs depending on depth. Start with a single configuration (e.g., depth=50, width=1.0) to verify the pipeline before running the full grid.

### Section 6 — FLOP and Parameter Counting
Uses `fvcore.nn.FlopCountAnalysis` to measure GFLOPs and parameter counts for all 12 configurations. Results saved to `flop_counts.csv`.

### Section 7 — Inference Timing
Measures wall-clock latency using CUDA Events over 200 forward passes (50 warmup). Results merged with FLOP counts and saved to `timing_results.csv` and `full_results.csv`.

### Section 8 — GPU Memory Profiling
Records PyTorch peak-allocated memory (`torch.cuda.max_memory_allocated`) and system-level usage via `nvidia-smi`. Results saved to `nvidia_smi_memory.csv`.

### Section 9 — Roofline Analysis
Computes arithmetic intensity and achieved TFLOPS for each configuration relative to T4 hardware ceilings (8.1 TFLOPS FP32, 300 GB/s bandwidth). Generates and saves `roofline_plot.png` and `roofline_analysis.csv`.

### Section 10 — Scaling Plots
Generates a 3-panel figure (FLOPs vs. runtime, depth vs. runtime, memory vs. depth) saved as `scaling_plots.png`.

### Section 11 — mAP Evaluation
Evaluates mAP on the validation split (up to 100 frames per configuration) using 11-point interpolated AP with a 0.3 confidence threshold. Results saved to `map_results.csv`.

### Section 12 — Save All Results
Copies all CSVs and plots to `/content/drive/MyDrive/msml605_results/` for persistent storage.

---

## Using Pre-Generated Results

If you do not wish to re-run training and profiling, the `results/` folder contains all CSV outputs generated during the original experiment run. You can load these directly in Python:

```python
import pandas as pd

df_flops   = pd.read_csv("results/flop_counts.csv")
df_timing  = pd.read_csv("results/timing_results.csv")
df_map     = pd.read_csv("results/map_results.csv")
df_roof    = pd.read_csv("results/roofline_analysis.csv")
df_smi     = pd.read_csv("results/nvidia_smi_memory.csv")
df_prof    = pd.read_csv("results/profiler_results.csv")

print(df_timing)
```

---

## Expected Outputs

After a full run, the following files will be present in your Drive results folder:

| File | Description |
|------|-------------|
| `flop_counts.csv` | GFLOPs, params, peak memory per config |
| `timing_results.csv` | Mean and std latency per config |
| `full_results.csv` | Merged FLOP + timing table |
| `roofline_analysis.csv` | Arithmetic intensity, TFLOPS, bound classification |
| `map_results.csv` | mAP per configuration |
| `nvidia_smi_memory.csv` | System GPU memory per config |
| `profiler_results.csv` | Operator-level profiling data |
| `roofline_plot.png` | Log-log roofline chart |
| `scaling_plots.png` | 3-panel scaling analysis figure |

---

## Troubleshooting

**CUDA out of memory:** Reduce batch size from 4 to 2 in the DataLoader, or run larger configurations (ResNet-101 2.0×) in isolation after clearing the cache with `torch.cuda.empty_cache()`.

**Drive not mounted:** Re-run the `drive.mount('/content/drive')` cell and follow the authentication prompt.

**Dataset path not found:** Verify the `zip_path` variable points to the correct location of the downloaded Argoverse zip file in your Drive.

**open3d install fails:** Run `!pip install open3d --quiet` in a fresh cell and restart the Colab runtime before proceeding.

**Checkpoint not loading:** Ensure the checkpoint directory path (`CKPT_DIR`) matches between training and evaluation cells. The default is `/content/drive/MyDrive/msml605_checkpoints/`.

---

## Hardware and Software Reference

| Component | Details |
|-----------|---------|
| GPU | NVIDIA T4 (15,360 MB VRAM) |
| Platform | Google Colab Pro |
| Python | 3.10 |
| PyTorch | 2.x with CUDA |
| timm | Latest via pip |
| fvcore | Latest via pip |
| Input resolution | 640 × 640 px |
| Batch size (training) | 4 |
| Batch size (inference) | 1 |
