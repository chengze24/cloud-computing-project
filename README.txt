# ☁️ COSC 6376 Project: Performance Comparison of PyTorch and TensorFlow for CNN Training on CIFAR-10 in a Cloud Environment

## 📝 Project Description

This project presents a comprehensive benchmark comparing PyTorch 2.10 and TensorFlow 2.x for training an identical 5.36M-parameter CNN on CIFAR-10 using an AWS EC2 g4dn.xlarge instance (NVIDIA T4 GPU). We collect **30 per-epoch metrics** across **3 repeated runs** per configuration, spanning data pipeline throughput, GPU/CPU utilization, memory consumption, power draw, and energy usage.

---

## 📁 Project Contents

The submission is organized as follows:

```
COSC_6376_Project_R11_Compare_Tensorflow_and_PyTorch/
├── train_pytorch.py                  ← PyTorch training script
├── train_tensorflow.py               ← TensorFlow training script
├── monitor.sh                        ← System monitoring script
├── plot_comparison.py                ← Analysis & visualization script
|
├── plots/                            ← Generated plot images (38 PNGs)
│   ├── task1_*.png                   ← Time-to-Accuracy plots (6)
│   ├── task2_*.png                   ← Fixed-Time Accuracy plots (6)
│   ├── task3_*.png                   ← Training Convergence plots (4)
│   ├── task4_*.png                   ← Hardware Utilization plots (10)
│   └── task5_*.png                   ← Batch Size Impact plots (12)
|
├── results_pytorch/                  ← PyTorch experiment results
│   ├── metrics_pytorch_bs{64,256}_run{1,2,3}.csv
│   ├── batch_metrics_pytorch_bs{64,256}_run{1,2,3}.csv
│   ├── monitor_pytorch_bs{64,256}_run{1,2,3}.csv
│   └── summary_pytorch_bs{64,256}_run{1,2,3}.txt
│
├── results_tensorflow/               ← TensorFlow experiment results
│   ├── metrics_tensorflow_bs{64,256}_run{1,2,3}.csv
│   ├── batch_metrics_tensorflow_bs{64,256}_run{1,2,3}.csv
│   ├── monitor_tensorflow_bs{64,256}_run{1,2,3}.csv
│   └── summary_tensorflow_bs{64,256}_run{1,2,3}.txt
|
└── README.txt                         ← This documentation file
```

---

## 👥 Authorship & Code Attribution

### Team Members
- **Jinting Zhu** (jzhu39@cougarnet.uh.edu) — PyTorch implementation
- **Chengze Liu** (cliu70@cougarnet.uh.edu) — TensorFlow implementation

### Code Written by Team Members

| File | Author | Description |
|------|--------|-------------|
| `train_pytorch.py` | Jinting Zhu | PyTorch training script: model definition, DataLoader pipeline, training/validation loop, 30-metric per-epoch logging, nvidia-smi/psutil monitoring |
| `train_tensorflow.py` | Chengze Liu | TensorFlow training script: model definition, tf.data pipeline, @tf.function training/validation steps, 30-metric per-epoch logging, nvidia-smi/psutil monitoring |
| `plot_comparison.py` | Jinting Zhu & Chengze Liu | Analysis and visualization: data loading, statistical aggregation (mean/min-max), 38 plot generation across 5 tasks, Welch's t-test |
| `monitor.sh` | Jinting Zhu | Bash script for system-level monitoring during training |

### Code Borrowed from Others

| Component | Source | Usage |
|-----------|--------|-------|
| He-style initialization | PyTorch default (`nn.Conv2d`, `nn.Linear`) and TensorFlow `tf.keras.initializers.HeUniform()` | Used as-is from framework APIs |
| Data augmentation | `torchvision.transforms` (PyTorch) and `tf.image` (TensorFlow) | Used as-is from framework APIs |
| CIFAR-10 dataset | `torchvision.datasets.CIFAR10` (PyTorch) and `tf.keras.datasets.cifar10` (TensorFlow) | Loaded via framework built-in APIs |
| GPU metrics collection | `nvidia-smi` CLI tool | Called via `subprocess.check_output()` |
| System metrics collection | `psutil` Python library | Used as-is from library API |

No code was copied from external repositories, tutorials beyond standard library API usage.

---

## 🛠️ Requirements

The project was developed and tested on **AWS EC2 g4dn.xlarge** (Amazon Linux 2023, NVIDIA T4 GPU).

| Package | Tested Version |
|---------|---------------|
| `python` | 3.11+ |
| `pytorch` | 2.10 |
| `torchvision` | 0.20 |
| `tensorflow` | 2.x (with GPU support) |
| `numpy` | 1.24+ |
| `pandas` | 2.0+ |
| `matplotlib` | 3.7+ |
| `scipy` | 1.10+ |
| `psutil` | 5.9+ |
| `nvidia-smi` | (included with NVIDIA driver) |

### CUDA Configuration

PyTorch was pre-installed in the AWS Deep Learning AMI. TensorFlow required manual CUDA path configuration:

```bash
export CUDA_HOME=/usr/local/cuda
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH

# Link cuDNN for TensorFlow
sudo ln -sf /usr/lib/x86_64-linux-gnu/libcudnn* $CUDA_HOME/lib64/

pip install tensorflow
```

Verify GPU detection before running experiments:

```bash
python -c "import torch; print(torch.cuda.is_available())"
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

---

## 🔁 Reproducing Results

### Step 1: Run Training Experiments

Execute the training scripts on a GPU instance. Each script runs all 6 experiments (2 batch sizes × 3 runs) sequentially:

```bash
# PyTorch experiments (~60 min total)
python train_pytorch.py

# TensorFlow experiments (~70 min total)
python train_tensorflow.py
```

This generates per-framework result files in `results_pytorch/` and `results_tensorflow/`. The main per-epoch metrics files (`metrics_*.csv`) contain 100 rows × 30 columns each. Each run additionally produces a fine-grained `batch_metrics_*.csv`, a system-level `monitor_*.csv`, and a `summary_*.txt`.

### Step 2: Generate Plots and Analysis

Once the result CSVs are available, run the analysis script:

```bash
python plot_comparison.py
```

This generates:
- **38 individual PNG plots** in the `plots/` folder
- **Console output** with summary tables for all 5 tasks and the Welch's t-test result

---

## ⚠️ Notes

- **Platform**: Code was developed and tested on AWS EC2 g4dn.xlarge (Amazon Linux 2023). Running on other platforms may produce slightly different absolute numbers due to hardware differences, but the relative rankings and conclusions are expected to be robust.
- **Runtime**: A full run of both training scripts takes approximately 130 minutes on a g4dn.xlarge instance. The plot generation script takes ~5 seconds.
- **Randomness**: Each framework uses its own RNG implementation. We use `numpy.random.default_rng(1)` for the data split to ensure identical train/val/test partitions across frameworks. Three repeated runs per configuration provide statistical validation.
