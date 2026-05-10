import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import os
from scipy import stats

# set up style for all plots
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 13,
    'axes.titlesize': 15,
    'axes.titleweight': 'bold',
    'axes.labelsize': 13,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 12,
    'figure.dpi': 200,
    'savefig.dpi': 200,
    'axes.spines.top':  False,
    'axes.spines.right':False,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'grid.linestyle': '--',
})

# color for each framework
PT_COLOR = "#2563eb"
TF_COLOR = "#dc2626"

# unit price of the g4dn instance
COST_PER_HOUR = 0.526

# directories and constants
PT_DIR = "results_pytorch"
TF_DIR = "results_tensorflow"
OUT_DIR = "plots"
RUNS = [1, 2, 3]
THRESHOLDS = [0.60, 0.65, 0.70, 0.75, 0.80, 0.85]
LABEL_SIZE = 10

os.makedirs(OUT_DIR, exist_ok=True)


###################################################################################################
# helper function for loading the data from CSVs
def load_metrics(directory, framework, batch_size, run):
    path = os.path.join(directory, f"metrics_{framework}_bs{batch_size}_run{run}.csv")

    if os.path.exists(path):
        df = pd.read_csv(path)
        df['cumtime'] = df.epoch_time_s.cumsum()
        return df
    
    return None


# average all 3 run metrics per epoch
def avg_runs(directory, framework, batch_size):
    dfs = [load_metrics(directory, framework, batch_size, r) for r in RUNS]
    dfs = [x for x in dfs if x is not None]

    if not dfs:
        return None
    
    combined = pd.concat(dfs).groupby('epoch').mean(numeric_only=True).reset_index()
    combined['cumtime'] = combined.epoch_time_s.cumsum()

    return combined


# min of all 3 run metrics per epoch
def min_runs(directory, framework, batch_size):
    dfs = [load_metrics(directory, framework, batch_size, r) for r in RUNS]
    dfs = [x for x in dfs if x is not None]

    if not dfs:
        return None
    
    return pd.concat(dfs).groupby('epoch').min(numeric_only=True).reset_index()


# max of all 3 run metrics per epoch
def max_runs(directory, framework, batch_size):
    dfs = [load_metrics(directory, framework, batch_size, r) for r in RUNS]
    dfs = [x for x in dfs if x is not None]

    if not dfs:
        return None
    
    return pd.concat(dfs).groupby('epoch').max(numeric_only=True).reset_index()


# Load and get all avg, min, max data
pt64 = avg_runs(PT_DIR, "pytorch", 64)
tf64 = avg_runs(TF_DIR, "tensorflow", 64)
pt64_min = min_runs(PT_DIR, "pytorch", 64)
pt64_max = max_runs(PT_DIR, "pytorch", 64)
tf64_min = min_runs(TF_DIR, "tensorflow", 64)
tf64_max = max_runs(TF_DIR, "tensorflow", 64)
pt256 = avg_runs(PT_DIR, "pytorch", 256)
tf256 = avg_runs(TF_DIR, "tensorflow", 256)


##############################################################################################
# Find the epoch where val_acc reaches the threshold
def time_to_acc(df, threshold):
    mask = df.val_acc >= threshold

    if mask.any():
        idx = mask.idxmax()
        return {"epoch": int(df.loc[idx, "epoch"]), "time_s": df.loc[idx, "cumtime"]}
    
    return None


# mean, min, max of time to reach a accuracy threshold
def time_to_acc_all_runs(directory, framework, batch_size, threshold):
    vals = []

    for r in RUNS:
        df = load_metrics(directory, framework, batch_size, r)

        if df is not None:
            res = time_to_acc(df, threshold)
            if res:
                vals.append(res["time_s"])

    if vals:
        return (np.mean(vals), np.min(vals), np.max(vals))
    
    return (None, None, None)


# mean, min, max of epoch to reach a accuracy threshold
def epoch_to_acc_all_runs(directory, framework, batch_size, threshold):
    vals = []

    for r in RUNS:
        df = load_metrics(directory, framework, batch_size, r)

        if df is not None:
            res = time_to_acc(df, threshold)
            if res:
                vals.append(res["epoch"])

    if vals:
        return (np.mean(vals), np.min(vals), np.max(vals))
    
    return (None, None, None)


# mean, min, max of a metric up to a given epoch
def avg_up_to_all_runs(directory, framework, batch_size, col, epoch):
    vals = []

    for r in RUNS:
        df = load_metrics(directory, framework, batch_size, r)

        if df is not None:
            subset = df[df.epoch <= epoch]
            if len(subset):
                vals.append(subset[col].mean())

    if vals:
        return (np.mean(vals), np.min(vals), np.max(vals))
    
    return (0, 0, 0)


# mean, min, max of cumulative energy up to a given epoch
def energy_to_epoch_all_runs(directory, framework, batch_size, epoch):
    vals = []

    for r in RUNS:
        df = load_metrics(directory, framework, batch_size, r)

        if df is not None:
            subset = df[df.epoch <= epoch]
            if len(subset):
                vals.append(subset.cumulative_energy_wh.iloc[-1])

    if vals:
        return (np.mean(vals), np.min(vals), np.max(vals))
    
    return (0, 0, 0)


# mean, min, max of total samples processed up to a given epoch
def samples_to_epoch_all_runs(directory, framework, batch_size, epoch):
    vals = []

    for r in RUNS:
        df = load_metrics(directory, framework, batch_size, r)

        if df is not None:
            subset = df[df.epoch <= epoch]
            if len(subset):
                vals.append(subset.throughput_samples_per_sec.mean() * subset.epoch_time_s.sum())

    if vals:
        return (np.mean(vals), np.min(vals), np.max(vals))
    
    return (0, 0, 0)


# multiple metrics at a fixed amount of time
def metrics_at_time_all_runs(directory, framework, batch_size, time_limit):
    accs, losses, eps, energies, samples = [], [], [], [], []

    for r in RUNS:
        df = load_metrics(directory, framework, batch_size, r)
        if df is None:
            continue

        mask = df.cumtime <= time_limit

        if not mask.any():
            continue

        idx = mask[mask].index[-1]
        ep = int(df.loc[idx, "epoch"])
        subset = df[df.epoch <= ep]
        accs.append(df.loc[idx, "val_acc"])
        losses.append(df.loc[idx, "val_loss"])
        eps.append(ep)
        energies.append(subset.cumulative_energy_wh.iloc[-1])
        samples.append(subset.throughput_samples_per_sec.mean() * subset.epoch_time_s.sum())

    def mean_min_max(v):
        return (np.mean(v), np.min(v), np.max(v)) if v else (0, 0, 0)

    return {
        "acc": mean_min_max(accs),
        "loss": mean_min_max(losses),
        "epoch": mean_min_max(eps),
        "energy": mean_min_max(energies),
        "samples": mean_min_max(samples),
    }


#####################################################################
# helper function for saving plots
def save_plot(fig, filename):
    fig.savefig(os.path.join(OUT_DIR, filename), bbox_inches='tight', facecolor='white')
    plt.close(fig)


# Line plot with data labels and min-max range band
def plot_line_task(ax, xvals, pt_vals, tf_vals, ylabel, title, fmt=None, xlabel="Accuracy", pt_lo=None, pt_hi=None, tf_lo=None, tf_hi=None, xlabels=None):
    ax.plot(xvals, pt_vals, 'o-', color=PT_COLOR, lw=2, markersize=6, label="PyTorch", zorder=3)
    ax.plot(xvals, tf_vals, 's-', color=TF_COLOR, lw=2, markersize=6, label="TensorFlow", zorder=3)

    if pt_lo and pt_hi:
        ax.fill_between(xvals, pt_lo, pt_hi, alpha=0.15, color=PT_COLOR)
    if tf_lo and tf_hi:
        ax.fill_between(xvals, tf_lo, tf_hi, alpha=0.15, color=TF_COLOR)

    if xlabels:
        ax.set_xticks(xvals)
        ax.set_xticklabels(xlabels)

    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.legend(framealpha=0.9, edgecolor='none')

    # Data labels above the max of the band
    for i, v in enumerate(pt_vals):
        y_top = pt_hi[i] if pt_hi else v
        ax.annotate((fmt or "{:.1f}").format(v), (xvals[i], y_top), textcoords="offset points", xytext=(0, 8), ha='center', fontsize=LABEL_SIZE, color=PT_COLOR, fontweight='bold')
    for i, v in enumerate(tf_vals):
        y_top = tf_hi[i] if tf_hi else v
        ax.annotate((fmt or "{:.1f}").format(v), (xvals[i], y_top), textcoords="offset points", xytext=(0, 8), ha='center', fontsize=LABEL_SIZE, color=TF_COLOR, fontweight='bold')


# Line plot with mean line and min-max range band
def plot_line_cv(ax, col, title, ylabel, scale=1):
    yp = pt64[col].values * scale
    yt = tf64[col].values * scale
    ax.plot(pt64.epoch, yp, color=PT_COLOR, lw=2, label="PyTorch", zorder=3)
    ax.plot(tf64.epoch, yt, color=TF_COLOR, lw=2, label="TensorFlow", zorder=3)

    if col in pt64_min.columns:
        ax.fill_between(pt64.epoch, pt64_min[col].values * scale, pt64_max[col].values * scale, alpha=0.12, color=PT_COLOR)
        ax.fill_between(tf64.epoch, tf64_min[col].values * scale, tf64_max[col].values * scale, alpha=0.12, color=TF_COLOR)

    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(framealpha=0.9, edgecolor='none')


# two line plot for train + val with min-max band. train and val
def plot_line_cv_dual(ax, col_train, col_val, title, ylabel):
    ax.plot(pt64.epoch, pt64[col_train], color=PT_COLOR, lw=2, ls='--', label="PyTorch train")
    ax.plot(pt64.epoch, pt64[col_val], color=PT_COLOR, lw=2, label="PyTorch val")
    ax.plot(tf64.epoch, tf64[col_train], color=TF_COLOR, lw=2, ls='--', label="TensorFlow train")
    ax.plot(tf64.epoch, tf64[col_val], color=TF_COLOR, lw=2, label="TensorFlow val")

    if col_val in pt64_min.columns:
        ax.fill_between(pt64.epoch, pt64_min[col_val].values, pt64_max[col_val].values, alpha=0.12, color=PT_COLOR)
        ax.fill_between(tf64.epoch, tf64_min[col_val].values, tf64_max[col_val].values, alpha=0.12, color=TF_COLOR)

    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(framealpha=0.9, edgecolor='none')


# Paired line plot for two related metrics on same axes. allocated and actual GPU memory
def plot_line_cv_pair(ax, col1, col2, label1, label2, title, ylabel):
    ax.plot(pt64.epoch, pt64[col1], color=PT_COLOR, lw=2, ls='--', label=f"PT {label1}")
    ax.plot(pt64.epoch, pt64[col2], color=PT_COLOR, lw=2, label=f"PT {label2}")
    ax.plot(tf64.epoch, tf64[col1], color=TF_COLOR, lw=2, ls='--', label=f"TF {label1}")
    ax.plot(tf64.epoch, tf64[col2], color=TF_COLOR, lw=2, label=f"TF {label2}")

    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(framealpha=0.9, edgecolor='none', fontsize=10)


# Bar chart
def plot_bar_bs(ax, title, pt_64, pt_256, tf_64, tf_256):
    x = np.arange(2)
    w = 0.35

    ax.bar(x - w/2, [pt_64, pt_256], w, label="PyTorch", color=PT_COLOR, edgecolor='white', lw=0.5, zorder=3)
    ax.bar(x + w/2, [tf_64, tf_256], w, label="TensorFlow", color=TF_COLOR, edgecolor='white', lw=0.5, zorder=3)

    ax.set_xticks(x)
    ax.set_xticklabels(["bs=64", "bs=256"], fontweight='bold')
    ax.set_title(title)
    ax.legend(framealpha=0.9, edgecolor='none')

    fmt = '.4f' if 'Accuracy' in title else '.1f'
    for xi, (va, vb) in enumerate(zip([pt_64, pt_256], [tf_64, tf_256])):
        ax.text(xi - w/2, va, f'{va:{fmt}}', ha='center', va='bottom', fontsize=LABEL_SIZE, color=PT_COLOR, fontweight='bold')
        ax.text(xi + w/2, vb, f'{vb:{fmt}}', ha='center', va='bottom', fontsize=LABEL_SIZE, color=TF_COLOR, fontweight='bold')


###########################################################################################
# task 1: Given a accuracy threshold
print("=" * 90)
print("TASK 1: TIME-TO-ACCURACY")
print("=" * 90)

pt_tta = {t: time_to_acc(pt64, t) for t in THRESHOLDS}
tf_tta = {t: time_to_acc(tf64, t) for t in THRESHOLDS}
reached = [t for t in THRESHOLDS if pt_tta[t] and tf_tta[t]]
labels_acc = [f"{t:.0%}" for t in reached]

# get the mean, min, max of different metrics up to the given accuracy threshold
pt_time = [time_to_acc_all_runs(PT_DIR, "pytorch", 64, t) for t in reached]
tf_time = [time_to_acc_all_runs(TF_DIR, "tensorflow", 64, t) for t in reached]
pt_ep = [epoch_to_acc_all_runs(PT_DIR, "pytorch", 64, t) for t in reached]
tf_ep = [epoch_to_acc_all_runs(TF_DIR, "tensorflow", 64, t) for t in reached]

pt_cost = [(v[0]/3600*COST_PER_HOUR, v[1]/3600*COST_PER_HOUR, v[2]/3600*COST_PER_HOUR) for v in pt_time]
tf_cost = [(v[0]/3600*COST_PER_HOUR, v[1]/3600*COST_PER_HOUR, v[2]/3600*COST_PER_HOUR) for v in tf_time]

pt_energy = [energy_to_epoch_all_runs(PT_DIR, "pytorch", 64, pt_tta[t]["epoch"]) for t in reached]
tf_energy = [energy_to_epoch_all_runs(TF_DIR, "tensorflow", 64, tf_tta[t]["epoch"]) for t in reached]

pt_samp = [samples_to_epoch_all_runs(PT_DIR, "pytorch", 64, pt_tta[t]["epoch"]) for t in reached]
tf_samp = [samples_to_epoch_all_runs(TF_DIR, "tensorflow", 64, tf_tta[t]["epoch"]) for t in reached]

pt_of = [avg_up_to_all_runs(PT_DIR, "pytorch", 64, "overfit_gap", pt_tta[t]["epoch"]) for t in reached]
tf_of = [avg_up_to_all_runs(TF_DIR, "tensorflow", 64, "overfit_gap", tf_tta[t]["epoch"]) for t in reached]

# print the summary table for time-to-accuracy
for i, t in enumerate(reached):
    print(f"  {t:.0%}  PT: {pt_time[i][0]:.0f}s [{pt_time[i][1]:.0f}-{pt_time[i][2]:.0f}], {pt_ep[i][0]:.0f}ep  |  "
          f"TF: {tf_time[i][0]:.0f}s [{tf_time[i][1]:.0f}-{tf_time[i][2]:.0f}], {tf_ep[i][0]:.0f}ep")

x1 = list(range(len(reached)))

# plot each metric
t1_plots = [
    ("Time to Reach Accuracy", "Seconds", "{:.0f}", 
     [v[0] for v in pt_time], 
     [v[0] for v in tf_time],
     [v[1] for v in pt_time],   
     [v[2] for v in pt_time],
     [v[1] for v in tf_time],   
     [v[2] for v in tf_time]),

    ("Epochs to Reach Accuracy", "Epochs", "{:.0f}",
     [v[0] for v in pt_ep],     
     [v[0] for v in tf_ep],
     [v[1] for v in pt_ep],     
     [v[2] for v in pt_ep],
     [v[1] for v in tf_ep],     
     [v[2] for v in tf_ep]),

    ("AWS Cost (g4dn.xlarge)", "USD", "${:.4f}",
     [v[0] for v in pt_cost],   
     [v[0] for v in tf_cost],
     [v[1] for v in pt_cost],   
     [v[2] for v in pt_cost],
     [v[1] for v in tf_cost],   
     [v[2] for v in tf_cost]),

    ("Energy Consumed", "Wh", None,
     [v[0] for v in pt_energy], 
     [v[0] for v in tf_energy],
     [v[1] for v in pt_energy], 
     [v[2] for v in pt_energy],
     [v[1] for v in tf_energy], 
     [v[2] for v in tf_energy]),

    ("Total Samples Processed", "Million Samples", "{:.1f}",
     [v[0]/1e6 for v in pt_samp], 
     [v[0]/1e6 for v in tf_samp],
     [v[1]/1e6 for v in pt_samp], 
     [v[2]/1e6 for v in pt_samp],
     [v[1]/1e6 for v in tf_samp], 
     [v[2]/1e6 for v in tf_samp]),

    ("Overfitting Gap (|train-val|)", "|gap|", None,
     [abs(v[0]) for v in pt_of], 
     [abs(v[0]) for v in tf_of],
     [abs(v[1]) for v in pt_of], 
     [abs(v[2]) for v in pt_of],
     [abs(v[1]) for v in tf_of], 
     [abs(v[2]) for v in tf_of]),
]

for idx, (title, yl, fmt, pv, tv, p_lo, p_hi, t_lo, t_hi) in enumerate(t1_plots):
    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor('white')
    plot_line_task(ax, x1, pv, tv, yl, title, fmt, "Accuracy", pt_lo=p_lo, pt_hi=p_hi, tf_lo=t_lo, tf_hi=t_hi, xlabels=labels_acc)
    plt.tight_layout()
    name = title.split('(')[0].strip().replace(' ', '_').lower()
    save_plot(fig, f"task1_{idx+1}_{name}.png")

print("Saved task1 individual plots")


##############################################################
# task 2: Given a fixed amount of time
print("\n" + "=" * 90)
print("TASK 2: FIXED-TIME ACCURACY")
print("=" * 90)

max_time = min(pt64.cumtime.iloc[-1], tf64.cumtime.iloc[-1])
time_points = [t for t in [60, 120, 300, 600, max_time] if t <= max_time]
labels_time = [f"{t:.0f}s" for t in time_points]

# compute the mean, min, max of different metrics up to the given time
pt_t2 = {t: metrics_at_time_all_runs(PT_DIR, "pytorch", 64, t) for t in time_points}
tf_t2 = {t: metrics_at_time_all_runs(TF_DIR, "tensorflow", 64, t) for t in time_points}

pt_le = [pt_t2[t]["acc"][0] / t * 100 for t in time_points]
tf_le = [tf_t2[t]["acc"][0] / t * 100 for t in time_points]
pt_le_lo = [pt_t2[t]["acc"][1] / t * 100 for t in time_points]
pt_le_hi = [pt_t2[t]["acc"][2] / t * 100 for t in time_points]
tf_le_lo = [tf_t2[t]["acc"][1] / t * 100 for t in time_points]
tf_le_hi = [tf_t2[t]["acc"][2] / t * 100 for t in time_points]

# print the summary table for fixed-time accuracy
for t in time_points:
    pa, ta = pt_t2[t]["acc"], tf_t2[t]["acc"]
    winner = "PyTorch" if pa[0] > ta[0] else "TensorFlow"
    print(f"  {t:.0f}s  PT: {pa[0]:.4f} [{pa[1]:.4f}-{pa[2]:.4f}]  "
          f"TF: {ta[0]:.4f} [{ta[1]:.4f}-{ta[2]:.4f}]  → {winner}")

x2 = list(range(len(time_points)))

# plot each metric
t2_plots = [
    ("Validation Accuracy", "Val Accuracy", "{:.3f}",
     [pt_t2[t]["acc"][0] for t in time_points],     
     [tf_t2[t]["acc"][0] for t in time_points],
     [pt_t2[t]["acc"][1] for t in time_points],     
     [pt_t2[t]["acc"][2] for t in time_points],
     [tf_t2[t]["acc"][1] for t in time_points],     
     [tf_t2[t]["acc"][2] for t in time_points]),

    ("Validation Loss", "Loss", "{:.2f}",
     [pt_t2[t]["loss"][0] for t in time_points],    
     [tf_t2[t]["loss"][0] for t in time_points],
     [pt_t2[t]["loss"][1] for t in time_points],    
     [pt_t2[t]["loss"][2] for t in time_points],
     [tf_t2[t]["loss"][1] for t in time_points],    
     [tf_t2[t]["loss"][2] for t in time_points]),

    ("Epochs Completed", "Epochs", "{:.0f}",
     [pt_t2[t]["epoch"][0] for t in time_points],   
     [tf_t2[t]["epoch"][0] for t in time_points],
     [pt_t2[t]["epoch"][1] for t in time_points],   
     [pt_t2[t]["epoch"][2] for t in time_points],
     [tf_t2[t]["epoch"][1] for t in time_points],   
     [tf_t2[t]["epoch"][2] for t in time_points]),

    ("Accuracy Gain per Second", "Acc% / Second", "{:.2f}",
     pt_le, tf_le, pt_le_lo, pt_le_hi, tf_le_lo, tf_le_hi),

    ("Cumulative Energy", "Wh", None,
     [pt_t2[t]["energy"][0] for t in time_points],  
     [tf_t2[t]["energy"][0] for t in time_points],
     [pt_t2[t]["energy"][1] for t in time_points],  
     [pt_t2[t]["energy"][2] for t in time_points],
     [tf_t2[t]["energy"][1] for t in time_points],  
     [tf_t2[t]["energy"][2] for t in time_points]),

    ("Total Samples Processed", "Million Samples", "{:.1f}",
     [pt_t2[t]["samples"][0]/1e6 for t in time_points], 
     [tf_t2[t]["samples"][0]/1e6 for t in time_points],
     [pt_t2[t]["samples"][1]/1e6 for t in time_points], 
     [pt_t2[t]["samples"][2]/1e6 for t in time_points],
     [tf_t2[t]["samples"][1]/1e6 for t in time_points], 
     [tf_t2[t]["samples"][2]/1e6 for t in time_points]),
]

for idx, (title, yl, fmt, pv, tv, p_lo, p_hi, t_lo, t_hi) in enumerate(t2_plots):
    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor('white')
    plot_line_task(ax, x2, pv, tv, yl, title, fmt, "Wall-Clock Time", pt_lo=p_lo, pt_hi=p_hi, tf_lo=t_lo, tf_hi=t_hi, xlabels=labels_time)
    plt.tight_layout()
    name = title.split('(')[0].strip().replace(' ', '_').lower()
    save_plot(fig, f"task2_{idx+1}_{name}.png")

print("Saved task2 individual plots")


###############################################################################
# task 3: Overall performance across the whole training process
print("\n" + "=" * 90)
print("TASK 3: TRAINING PERFORMANCE")
print("=" * 90)

# plot train vs val for different metrics
fig, ax = plt.subplots(figsize=(8, 5)); fig.patch.set_facecolor('white')
plot_line_cv_dual(ax, "train_acc", "val_acc", "Training & Validation Accuracy", "Accuracy")
plt.tight_layout(); save_plot(fig, "task3_1_accuracy.png")

fig, ax = plt.subplots(figsize=(8, 5)); fig.patch.set_facecolor('white')
plot_line_cv_dual(ax, "train_loss", "val_loss", "Training & Validation Loss", "Loss")
plt.tight_layout(); save_plot(fig, "task3_2_loss.png")

fig, ax = plt.subplots(figsize=(8, 5)); fig.patch.set_facecolor('white')
plot_line_cv(ax, "throughput_samples_per_sec", "Training Throughput", "Samples/sec")
plt.tight_layout(); save_plot(fig, "task3_3_throughput.png")

fig, ax = plt.subplots(figsize=(8, 5)); fig.patch.set_facecolor('white')
plot_line_cv(ax, "epoch_time_s", "Epoch Time", "Seconds")
plt.tight_layout(); save_plot(fig, "task3_4_epoch_time.png")

print("Saved task3 individual plots")


############################################################################
# task 4: Difference on hardware level
print("\n" + "=" * 90)
print("TASK 4: HARDWARE & RESOURCE UTILIZATION")
print("=" * 90)

# print the summary table for hardware metrics
def print_metric(label, pt_val, tf_val, fmt=".2f"):
    print(f"  {label:<35}{pt_val:<20{fmt}}{tf_val:<20{fmt}}")

print(f"\n  {'Metric':<35}{'PyTorch':<20}{'TensorFlow':<20}")
print("  " + "-" * 75)
print_metric("Avg epoch time (s)", pt64.epoch_time_s.mean(), tf64.epoch_time_s.mean())
print_metric("Avg GPU util %", pt64.gpu_util_pct.mean(), tf64.gpu_util_pct.mean(), ".1f")
print_metric("Peak GPU mem (MB)", pt64.peak_gpu_mem_mb.max(), tf64.peak_gpu_mem_mb.max(), ".0f")
print_metric("Avg GPU power (W)", pt64.gpu_power_w.mean(), tf64.gpu_power_w.mean(), ".1f")
print_metric("Total energy (Wh)", pt64.cumulative_energy_wh.iloc[-1], tf64.cumulative_energy_wh.iloc[-1])
print_metric("Avg CPU %", pt64.cpu_percent.mean(), tf64.cpu_percent.mean(), ".1f")
print_metric("Data load ratio", pt64.data_load_ratio.mean(), tf64.data_load_ratio.mean(), ".4f")
print_metric("Avg data load time (s)", pt64.data_load_time_s.mean(), tf64.data_load_time_s.mean())
print_metric("Avg compute time (s)", pt64.compute_time_s.mean(), tf64.compute_time_s.mean())
print_metric("Avg proc RSS (MB)", pt64.proc_rss_mb.mean(), tf64.proc_rss_mb.mean(), ".0f")

# plot each metric
t4_plots = [
    ("data_load_time_s", "Data Load Time per Epoch", "Seconds", 1, "line"),
    ("data_load_ratio", "Data Loading Ratio", "%", 100, "line"),
    ("cpu_percent", "CPU Utilization", "%", 1, "line"),
    ("compute_time_s", "Compute Time per Epoch", "Seconds", 1, "line"),
    ("gpu_util_pct", "GPU Utilization", "%", 1, "line"),
    ("gpu_power_w", "GPU Power Draw", "Watts", 1, "line"),
    ("gpu_temp_c", "GPU Temperature", "°C", 1, "line"),
    ("gpu_mem", "GPU Memory (Allocated vs Actual)", "MB", 1, "pair_gpu"),
    ("ram", "Memory (System vs Process)", "MB", 1, "pair_ram"),
    ("cumulative_energy_wh", "Cumulative Energy", "Wh", 1, "line"),
]

for idx, (col, title, yl, sc, plot_type) in enumerate(t4_plots):
    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor('white')

    if plot_type == "line":
        plot_line_cv(ax, col, title, yl, sc)
    elif plot_type == "pair_gpu":
        plot_line_cv_pair(ax, "gpu_mem_used_mb", "peak_gpu_mem_mb", "allocated", "actual peak", title, yl)
    elif plot_type == "pair_ram":
        plot_line_cv_pair(ax, "ram_used_mb", "proc_rss_mb", "system RAM", "process RSS", title, yl)

    plt.tight_layout()
    name = title.split('(')[0].strip().replace(' ', '_').lower()
    save_plot(fig, f"task4_{idx+1}_{name}.png")

print("Saved task4 individual plots")


########################################################################
# task 5: Impact of different batch sizes
print("\n" + "=" * 90)
print("TASK 5: BATCH SIZE IMPACT")
print("=" * 90)

# print the summary table for batch size comparison
def print_bs(label, a, b, c, d, fmt=".2f"):
    print(f"{label:<30}{a:<12{fmt}}{b:<12{fmt}}{c:<12{fmt}}{d:<12{fmt}}")

print(f"\n{'Metric':<30}{'PT bs64':<12}{'PT bs256':<12}{'TF bs64':<12}{'TF bs256':<12}")
print("-" * 78)
print_bs("Avg epoch time", pt64.epoch_time_s.mean(), pt256.epoch_time_s.mean(), tf64.epoch_time_s.mean(), tf256.epoch_time_s.mean())
print_bs("Best val_acc", pt64.val_acc.max(), pt256.val_acc.max(), tf64.val_acc.max(), tf256.val_acc.max(), ".4f")
print_bs("Avg throughput", pt64.throughput_samples_per_sec.mean(), pt256.throughput_samples_per_sec.mean(), tf64.throughput_samples_per_sec.mean(), tf256.throughput_samples_per_sec.mean(), ".0f")
print_bs("Avg GPU util %", pt64.gpu_util_pct.mean(), pt256.gpu_util_pct.mean(), tf64.gpu_util_pct.mean(), tf256.gpu_util_pct.mean(), ".1f")
print_bs("Peak GPU mem", pt64.peak_gpu_mem_mb.max(), pt256.peak_gpu_mem_mb.max(), tf64.peak_gpu_mem_mb.max(), tf256.peak_gpu_mem_mb.max(), ".0f")
print_bs("Avg GPU power", pt64.gpu_power_w.mean(), pt256.gpu_power_w.mean(), tf64.gpu_power_w.mean(), tf256.gpu_power_w.mean(), ".1f")
print_bs("Total energy", pt64.cumulative_energy_wh.iloc[-1], pt256.cumulative_energy_wh.iloc[-1], tf64.cumulative_energy_wh.iloc[-1], tf256.cumulative_energy_wh.iloc[-1])
print_bs("Avg CPU %", pt64.cpu_percent.mean(), pt256.cpu_percent.mean(), tf64.cpu_percent.mean(), tf256.cpu_percent.mean(), ".1f")
print_bs("Data load ratio", pt64.data_load_ratio.mean(), pt256.data_load_ratio.mean(), tf64.data_load_ratio.mean(), tf256.data_load_ratio.mean(), ".4f")

# plot each metric
bs_plots = [
    ("Data Load Time (s)", pt64.data_load_time_s.mean(), pt256.data_load_time_s.mean(), tf64.data_load_time_s.mean(), tf256.data_load_time_s.mean()),
    ("Data Load Ratio (%)", pt64.data_load_ratio.mean()*100, pt256.data_load_ratio.mean()*100, tf64.data_load_ratio.mean()*100, tf256.data_load_ratio.mean()*100),
    ("CPU Utilization (%)", pt64.cpu_percent.mean(), pt256.cpu_percent.mean(), tf64.cpu_percent.mean(), tf256.cpu_percent.mean()),
    ("Compute Time (s)", pt64.compute_time_s.mean(), pt256.compute_time_s.mean(), tf64.compute_time_s.mean(), tf256.compute_time_s.mean()),
    ("GPU Utilization (%)", pt64.gpu_util_pct.mean(), pt256.gpu_util_pct.mean(), tf64.gpu_util_pct.mean(), tf256.gpu_util_pct.mean()),
    ("GPU Power (W)", pt64.gpu_power_w.mean(), pt256.gpu_power_w.mean(), tf64.gpu_power_w.mean(), tf256.gpu_power_w.mean()),
    ("Epoch Time (s)", pt64.epoch_time_s.mean(), pt256.epoch_time_s.mean(), tf64.epoch_time_s.mean(), tf256.epoch_time_s.mean()),
    ("Throughput (samples/s)",  pt64.throughput_samples_per_sec.mean(), pt256.throughput_samples_per_sec.mean(), tf64.throughput_samples_per_sec.mean(), tf256.throughput_samples_per_sec.mean()),
    ("Best Val Accuracy", pt64.val_acc.max(), pt256.val_acc.max(), tf64.val_acc.max(), tf256.val_acc.max()),
    ("Peak GPU Memory (MB)", pt64.peak_gpu_mem_mb.max(), pt256.peak_gpu_mem_mb.max(), tf64.peak_gpu_mem_mb.max(), tf256.peak_gpu_mem_mb.max()),
    ("Process RSS Memory (MB)", pt64.proc_rss_mb.mean(), pt256.proc_rss_mb.mean(), tf64.proc_rss_mb.mean(), tf256.proc_rss_mb.mean()),
    ("Total Energy (Wh)", pt64.cumulative_energy_wh.iloc[-1], pt256.cumulative_energy_wh.iloc[-1], tf64.cumulative_energy_wh.iloc[-1], tf256.cumulative_energy_wh.iloc[-1]),
]

for i, (title, p64, p256, t64_val, t256_val) in enumerate(bs_plots):
    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor('white')
    plot_bar_bs(ax, title, p64, p256, t64_val, t256_val)
    plt.tight_layout()
    name = title.split('(')[0].strip().replace(' ', '_').lower()
    save_plot(fig, f"task5_{i+1}_{name}.png")

print("Saved task5 individual plots")


#########################################################
# perform statistical test to verify the difference in training time
print("\n" + "=" * 90)
print("STATISTICAL TEST")
print("=" * 90)

pt_times = [time_to_acc(load_metrics(PT_DIR, "pytorch", 64, r), 0.80)["time_s"] for r in RUNS]
tf_times = [time_to_acc(load_metrics(TF_DIR, "tensorflow", 64, r), 0.80)["time_s"] for r in RUNS]
t_stat, p_val = stats.ttest_ind(pt_times, tf_times, equal_var=False)

print(f"  Welch's t-test: t={t_stat:.2f}, p={p_val:.6f}")
print(f"  PT runs: {[f'{v:.1f}s' for v in pt_times]}")
print(f"  TF runs: {[f'{v:.1f}s' for v in tf_times]}")

print(f"\nDone. All plots saved")