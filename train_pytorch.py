import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10
import torchvision.transforms as transforms
from torchvision.transforms import ToTensor
import numpy as np
import time
import csv
import subprocess
import os
import psutil

# different experiment settings
# (batch_size, epochs, run_id))
EXPERIMENTS = [
    (64, 100, 1),   # variability run 1
    (64, 100, 2),   # variability run 2
    (64, 100, 3),   # variability run 3
    (256, 100, 1),  # large batch test
    (256, 100, 2),  # large batch test
    (256, 100, 3),  # large batch test
]

LR = 1e-4
SEED = 1
NUM_WORKERS = 3

###################################################################################
# helper function to get GPU metrics
# including: GPU utilization, GPU memory usage, total memory, temperature, and power
def get_gpu_metrics():
    try:
        # call nvidia-smi to get GPU metrics
        out = subprocess.check_output(
            ["nvidia-smi",
             "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
             "--format=csv,noheader,nounits"], text=True).strip()
        
        parts = [x.strip() for x in out.split(",")]

        return {"gpu_util": float(parts[0]), 
                "mem_used": float(parts[1]),
                "mem_total": float(parts[2]), 
                "temperature": float(parts[3]),
                "power": float(parts[4])}
    
    except Exception:
        return None

# helper function to get CPU and RAM metrics with psutil library
# including: CPU utilization, CPU max core utilization, CPU avg core utilization, 
# CPU freq, average load per minute, system memory, cpu utilization of the current process, 
# process RSS memory, number of children processes
def get_system_metrics():
    # cpu metrics
    process = psutil.Process(os.getpid())
    cpu_pct = psutil.cpu_percent(interval=None)
    per_core = psutil.cpu_percent(interval=None, percpu=True)
    freq = psutil.cpu_freq()

    try:
        load_1, _, _ = os.getloadavg()
    except OSError:
        load_1 = 0

    # ram metrics
    ram = psutil.virtual_memory()
    process_cpu = process.cpu_percent(interval=None)
    process_mem = process.memory_info()

    return {
        "cpu_pct": cpu_pct,
        "cpu_max_core": max(per_core) if per_core else 0,
        "cpu_avg_core": sum(per_core) / len(per_core) if per_core else 0,
        "cpu_freq_mhz": freq.current if freq else 0,
        "load_1": load_1,
        "ram_used_mb": ram.used / 1024 / 1024,
        "ram_total_mb": ram.total / 1024 / 1024,
        "ram_percent": ram.percent,
        "proc_cpu_pct": process_cpu,
        "proc_rss_mb": process_mem.rss / 1024 / 1024,
        "num_child_procs": len(process.children(recursive=True)),
    }

# define the CNN model
class CNN(nn.Module):
    def __init__(self):
        super().__init__()

        # 3 converlutional blogs
        # each with converlutional layer, batch normalization, relu activation, and max pooling
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
        )

        # fully connection layers
        # each with relu activation and dropout
        self.classifier = nn.Sequential(
            nn.Linear(128 * 2 * 2, 2048), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(2048, 2048), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(2048, 10),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x.reshape(x.size(0), -1))



####################################################################################################
# function for running the experiment with given experiment settings
def run_experiment(batch_size, epochs, run_id):
    # configure output paths and file names
    tag = f"bs{batch_size}_run{run_id}"
    out_dir = f"results_pytorch"
    os.makedirs(out_dir, exist_ok=True)
    log_file = f"{out_dir}/metrics_pytorch_{tag}.csv"
    batch_log = f"{out_dir}/batch_metrics_pytorch_{tag}.csv"
    monitor_log = f"{out_dir}/monitor_pytorch_{tag}.csv"
    summary_file = f"{out_dir}/summary_pytorch_{tag}.txt"

    # log the starting of the experiment
    print(f"\n{'='*60}")
    print(f"PyTorch | batch_size={batch_size}, epochs={epochs}, run={run_id}")
    print(f"{'='*60}")

    # set device to GPU if available, otherwise use CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Start monitor script
    monitor_proc = subprocess.Popen(["bash", "monitor.sh", monitor_log], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # set random seed for reproducibility
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    # data augmentation function set up
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ])

    # load CIFAR-10 dataset
    # 45000 for training, 5000 for validation, 10000 for testing
    # data augmentation for training set only
    train_dataset = CIFAR10(root='./data', train=True, transform=transform_train, download=True)
    val_dataset = CIFAR10(root='./data', train=True, transform=ToTensor(), download=True)
    test_dataset = CIFAR10(root='./data', train=False, transform=ToTensor(), download=True)

    # 10% of training data as validation set
    num_samples = len(train_dataset)
    train_size = int(0.9 * num_samples)
    rng = np.random.default_rng(SEED)
    indices = rng.permutation(num_samples)
    train_idx, val_idx = indices[:train_size], indices[train_size:]
    train_dataset.data = train_dataset.data[train_idx]
    train_dataset.targets = [train_dataset.targets[i] for i in train_idx]
    val_dataset.data = val_dataset.data[val_idx]
    val_dataset.targets = [val_dataset.targets[i] for i in val_idx]

    # create data loaders for training, validation and testing
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    num_train = len(train_dataset)

    # set up model to GPU, loss function and optimizer
    model = CNN().to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # initialize psutil CPU percent to get accurate readings later
    psutil.cpu_percent(interval=None)
    psutil.cpu_percent(interval=None, percpu=True)
    psutil.Process(os.getpid()).cpu_percent(interval=None)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # set up the metrics that need to log in to csv
    csv_f = open(log_file, "w", newline="")
    w = csv.writer(csv_f)
    w.writerow(["epoch",
                "train_loss",
                "train_acc",
                "val_loss",
                "val_acc",
                "epoch_time_s",
                "data_load_time_s",
                "compute_time_s",
                "data_load_ratio",
                "throughput_samples_per_sec",
                "gpu_util_pct",
                "gpu_mem_used_mb",
                "gpu_mem_total_mb",
                "peak_gpu_mem_mb",
                "gpu_temp_c",
                "gpu_power_w",
                "cumulative_energy_wh",
                "cpu_percent",
                "cpu_max_core_pct",
                "cpu_avg_core_pct",
                "cpu_freq_mhz",
                "load_avg_1min",
                "ram_used_mb",
                "ram_total_mb",
                "ram_percent",
                "proc_cpu_pct",
                "proc_rss_mb",
                "num_child_procs",
                "overfit_gap",
                "val_acc_gain"])

    # set up batch-level metrics that need to log into csv
    bf = open(batch_log, "w", newline="")
    bw = csv.writer(bf)
    bw.writerow(["epoch","batch","batch_time_s","data_load_time_s","compute_time_s","loss"])

    # start the timer for total training time
    total_start = time.time()
    cum_energy = 0.0
    prev_val_acc = 0.0

    # training loop
    for epoch in range(1, epochs + 1):
        # training phase
        model.train()
        t_loss, correct, total, batches = 0.0, 0, 0, 0
        ep_data, ep_compute = 0.0, 0.0
        start = time.time()

        ds = time.time()
        for x, y in train_loader:
            dl = time.time() - ds
            cs = time.time()

            x, y = x.to(device), y.to(device)
            logits = model(x)

            loss = loss_fn(logits, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if device.type == "cuda": torch.cuda.synchronize()

            ct = time.time() - cs

            ep_data += dl
            ep_compute += ct
            t_loss += loss.item()
            correct += (logits.argmax(1) == y).sum().item()
            total += y.size(0)
            batches += 1
            bw.writerow([epoch, batches, f"{dl+ct:.4f}", f"{dl:.4f}", f"{ct:.4f}", f"{loss.item():.4f}"])
            ds = time.time()

        train_loss, train_acc = t_loss / batches, correct / total

        # validation phase
        model.eval()
        vl, vc, vt, vb = 0.0, 0, 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)

                vl += loss_fn(logits, y).item()

                vc += (logits.argmax(1) == y).sum().item()
                vt += y.size(0)
                vb += 1

        val_loss, val_acc = vl / vb, vc / vt
        elapsed = time.time() - start

        tput = num_train / elapsed
        dlr = ep_data / elapsed if elapsed > 0 else 0
        gap = train_acc - val_acc
        gain = val_acc - prev_val_acc
        prev_val_acc = val_acc
        peak = torch.cuda.max_memory_allocated() / 1024 / 1024 if device.type == "cuda" else 0
        gpu = get_gpu_metrics()
        if gpu: cum_energy += gpu["power"] * elapsed / 3600
        s = get_system_metrics()

        w.writerow([epoch, 
                    f"{train_loss:.4f}", 
                    f"{train_acc:.4f}",
                    f"{val_loss:.4f}", 
                    f"{val_acc:.4f}",
                    f"{elapsed:.2f}", 
                    f"{ep_data:.2f}", 
                    f"{ep_compute:.2f}", 
                    f"{dlr:.4f}",
                    f"{tput:.1f}",
                    gpu["gpu_util"] if gpu else "", gpu["mem_used"] if gpu else "",
                    gpu["mem_total"] if gpu else "", f"{peak:.0f}",
                    gpu["temperature"] if gpu else "", gpu["power"] if gpu else "",
                    f"{cum_energy:.4f}",
                    f"{s['cpu_pct']:.1f}", 
                    f"{s['cpu_max_core']:.1f}", 
                    f"{s['cpu_avg_core']:.1f}",
                    f"{s['cpu_freq_mhz']:.0f}", 
                    f"{s['load_1']:.2f}",
                    f"{s['ram_used_mb']:.0f}", 
                    f"{s['ram_total_mb']:.0f}", 
                    f"{s['ram_percent']:.1f}",
                    f"{s['proc_cpu_pct']:.1f}", 
                    f"{s['proc_rss_mb']:.0f}", 
                    s["num_child_procs"],
                    f"{gap:.4f}", 
                    f"{gain:.4f}"])
        csv_f.flush()
        bf.flush()

        print(f"  ep {epoch}, acc: {train_acc:.4f}, val: {val_acc:.4f}, "
              f"time: {elapsed:.2f}s, tput: {tput:.0f} s/s")

    csv_f.close() 
    bf.close()
    total_time = time.time() - total_start

    # finish training
    # perform testing
    model.eval()
    correct, total = 0, 0
    if device.type == "cuda":
        with torch.no_grad():
            for x, y in test_loader: _ = model(x.to(device)); break
        torch.cuda.synchronize()

    t0 = time.time()
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            correct += (model(x).argmax(1) == y).sum().item()
            total += y.size(0)

    if device.type == "cuda": torch.cuda.synchronize()
    inf_time = time.time() - t0
    test_acc = correct / total

    # save the summary of the experiment to a summary text file
    with open(summary_file, "w") as f:
        f.write(f"framework: PyTorch\nbatch_size: {batch_size}\nrun_id: {run_id}\n")
        f.write(f"epochs: {epochs}\ntotal_params: {total_params}\n")
        f.write(f"trainable_params: {trainable_params}\n")
        f.write(f"total_train_time_s: {total_time:.2f}\ntest_accuracy: {test_acc:.4f}\n")
        f.write(f"inference_time_s: {inf_time:.2f}\n")
        f.write(f"inference_throughput: {total / inf_time:.0f}\n")
        f.write(f"peak_gpu_mem_mb: {peak:.0f}\ntotal_energy_wh: {cum_energy:.4f}\n")

    print(f"  Test: {test_acc:.4f} | Time: {total_time:.0f}s | Saved: {log_file}")

    monitor_proc.terminate()
    monitor_proc.wait()

    # Clear GPU memory between runs
    del model, optimizer, loss_fn
    if device.type == "cuda":
        torch.cuda.empty_cache()
    time.sleep(5)


#######################################################################################
# Run all the experiments
print("=" * 60)
print(f"  PyTorch Experiment Suite: {len(EXPERIMENTS)} runs")
print("=" * 60)

for batch_size, epochs, run_id in EXPERIMENTS:
    run_experiment(batch_size, epochs, run_id)

print("\n All PyTorch experiments complete.")