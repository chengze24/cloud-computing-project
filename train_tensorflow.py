import tensorflow as tf
from tensorflow.keras import layers, models, initializers
import numpy as np
import random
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

##############################################################################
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

# helper funnction to get peak GPU memory usage
def get_tf_peak_memory():
    try:
        info = tf.config.experimental.get_memory_info('GPU:0')
        return info.get('peak', 0) / 1024 / 1024
    except Exception:
        return 0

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

# explicitly set up HeUnifrom initializtion for TensorFlow
init = initializers.HeUniform()

# define the CNN model
def build_model():
    inputs = layers.Input(shape=(32,32,3))
    x = inputs
    
    # first convolutional block
    x = layers.Conv2D(32, 3, padding="valid", kernel_initializer=init)(x)
    x = layers.BatchNormalization(momentum=0.9, epsilon=1e-5)(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D(2)(x)

    # second convolutional block
    x = layers.Conv2D(64, 3, padding="valid", kernel_initializer=init)(x)
    x = layers.BatchNormalization(momentum=0.9, epsilon=1e-5)(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D(2)(x)

    # third convolutional block
    x = layers.Conv2D(128, 3, padding="valid", kernel_initializer=init)(x)
    x = layers.BatchNormalization(momentum=0.9, epsilon=1e-5)(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D(2)(x)

    # flatten and fully connection layers
    x = layers.Flatten()(x)
    x = layers.Dense(2048, kernel_initializer=init)(x)
    x = layers.ReLU()(x)
    x = layers.Dropout(0.5)(x)

    x = layers.Dense(2048, kernel_initializer=init)(x)
    x = layers.ReLU()(x)
    x = layers.Dropout(0.5)(x)

    # output layer
    outputs = layers.Dense(10, kernel_initializer=init)(x)

    return models.Model(inputs, outputs)

# data gumentation function
def augment(x, y):
    x = tf.pad(x, [[4,4],[4,4],[0,0]])
    x = tf.image.random_crop(x, [32,32,3])
    x = tf.image.random_flip_left_right(x)
    return x, y

######################################################################################
# function for running the experiment with given experiment settings
def run_experiment(batch_size, epochs, run_id):
    # configure output paths and file names
    tag = f"bs{batch_size}_run{run_id}"
    out_dir = f"results_tensorflow"
    os.makedirs(out_dir, exist_ok=True)
    log_file = f"{out_dir}/metrics_tensorflow_{tag}.csv"
    batch_log = f"{out_dir}/batch_metrics_tensorflow_{tag}.csv"
    monitor_log = f"{out_dir}/monitor_tensorflow_{tag}.csv"
    summary_file = f"{out_dir}/summary_tensorflow_{tag}.txt"

    # log the starting of the experiment
    print(f"\n{'='*60}")
    print(f"TensorFlow | batch_size={batch_size}, epochs={epochs}, run={run_id}")
    print(f"{'='*60}")

    # Start monitor script
    monitor_proc = subprocess.Popen(["bash", "monitor.sh", monitor_log], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # set random seed for reproducibility
    tf.random.set_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)

    # load CIFAR-10 dataset
    # 45000 for training, 5000 for validation, 10000 for testing
    # data augmentation for training set only
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    y_train = y_train.reshape(-1).astype("int32")
    y_test = y_test.reshape(-1).astype("int32")

    # 10% of training data as validation set
    num_samples = x_train.shape[0]
    train_size = int(0.9 * num_samples)
    rng = np.random.default_rng(SEED)
    indices = rng.permutation(num_samples)
    train_idx, val_idx = indices[:train_size], indices[train_size:]
    x_tr, y_tr = x_train[train_idx], y_train[train_idx]
    x_val, y_val = x_train[val_idx], y_train[val_idx]
    num_train = len(x_tr)

    # use tf.data to create data pipelines
    # data augmentation for training set only
    train_ds = (tf.data.Dataset.from_tensor_slices((x_tr, y_tr)).shuffle(train_size, reshuffle_each_iteration=True).map(augment, num_parallel_calls=tf.data.AUTOTUNE).batch(batch_size).prefetch(tf.data.AUTOTUNE))
    val_ds = (tf.data.Dataset.from_tensor_slices((x_val, y_val)).batch(batch_size).prefetch(tf.data.AUTOTUNE))
    test_ds = (tf.data.Dataset.from_tensor_slices((x_test, y_test)).batch(batch_size).prefetch(tf.data.AUTOTUNE))

    # set up model to GPU, loss function and optimizer
    model = build_model()
    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    optimizer = tf.keras.optimizers.Adam(learning_rate=LR)
    total_params = model.count_params()
    trainable_params = sum(tf.keras.backend.count_params(w) for w in model.trainable_weights)

    # define training, validation, and testing steps with tf.function graph compilation for better performance
    @tf.function
    def train_step(bx, by):
        with tf.GradientTape() as tape:
            logits = model(bx, training=True)
            loss = loss_fn(by, logits)

        grads = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        preds = tf.argmax(logits, axis=1, output_type=tf.int32)
        return loss, tf.reduce_sum(tf.cast(preds == by, tf.int32))

    @tf.function
    def val_step(bx, by):
        logits = model(bx, training=False)
        loss = loss_fn(by, logits)
        preds = tf.argmax(logits, axis=1, output_type=tf.int32)
        return loss, tf.reduce_sum(tf.cast(preds == by, tf.int32))

    @tf.function
    def test_step(bx, by):
        logits = model(bx, training=False)
        preds = tf.argmax(logits, axis=1, output_type=tf.int32)
        return tf.reduce_sum(tf.cast(preds == by, tf.int32))

    # initialize psutil
    psutil.cpu_percent(interval=None)
    psutil.cpu_percent(interval=None, percpu=True)
    psutil.Process(os.getpid()).cpu_percent(interval=None)

    # set up the metrics that need to log in to csv
    csv_f = open(log_file, "w", newline="")
    w = csv.writer(csv_f)
    w.writerow(["epoch","train_loss",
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
        t_loss, t_correct, t_samples, batches = 0, 0, 0, 0
        ep_data, ep_compute = 0.0, 0.0
        start = time.time()

        ds = time.time()
        for bx, by in train_ds:
            dl = time.time() - ds
            cs = time.time()
            loss, correct = train_step(bx, by)
            ct = time.time() - cs

            ep_data += dl
            ep_compute += ct
            t_loss += float(loss)
            t_correct += int(correct)
            t_samples += by.shape[0]
            batches += 1
            bw.writerow([epoch, batches, f"{dl+ct:.4f}", f"{dl:.4f}", f"{ct:.4f}", f"{float(loss):.4f}"])
            ds = time.time()

        train_loss, train_acc = t_loss / batches, t_correct / t_samples

        vl, vc, vs, vb = 0, 0, 0, 0
        for bx, by in val_ds:
            loss, correct = val_step(bx, by)
            vl += float(loss)
            vc += int(correct)
            vs += by.shape[0]
            vb += 1
        val_loss, val_acc = vl / vb, vc / vs
        elapsed = time.time() - start

        tput = num_train / elapsed
        dlr = ep_data / elapsed if elapsed > 0 else 0
        gap = train_acc - val_acc
        gain = val_acc - prev_val_acc
        prev_val_acc = val_acc
        peak = get_tf_peak_memory()
        gpu = get_gpu_metrics()
        if gpu: cum_energy += gpu["power"] * elapsed / 3600
        s = get_system_metrics()

        w.writerow([epoch, f"{train_loss:.4f}", f"{train_acc:.4f}",
                    f"{val_loss:.4f}", f"{val_acc:.4f}",
                    f"{elapsed:.2f}", f"{ep_data:.2f}", f"{ep_compute:.2f}", f"{dlr:.4f}",
                    f"{tput:.1f}",
                    gpu["gpu_util"] if gpu else "", gpu["mem_used"] if gpu else "",
                    gpu["mem_total"] if gpu else "", f"{peak:.0f}",
                    gpu["temperature"] if gpu else "", gpu["power"] if gpu else "",
                    f"{cum_energy:.4f}",
                    f"{s['cpu_pct']:.1f}", f"{s['cpu_max_core']:.1f}", f"{s['cpu_avg_core']:.1f}",
                    f"{s['cpu_freq_mhz']:.0f}", f"{s['load_1']:.2f}",
                    f"{s['ram_used_mb']:.0f}", f"{s['ram_total_mb']:.0f}", f"{s['ram_percent']:.1f}",
                    f"{s['proc_cpu_pct']:.1f}", f"{s['proc_rss_mb']:.0f}", s["num_child_procs"],
                    f"{gap:.4f}", f"{gain:.4f}"])
        csv_f.flush()
        bf.flush()

        print(f"  ep {epoch}, acc: {train_acc:.4f}, val: {val_acc:.4f}, "
              f"time: {elapsed:.2f}s, tput: {tput:.0f} s/s")

    csv_f.close()
    bf.close()
    total_time = time.time() - total_start


    # finish training, perform testing
    for bx, by in test_ds: _ = model(bx, training=False); break
    t0 = time.time()
    correct, total = 0, 0

    for bx, by in test_ds:
        correct += int(test_step(bx, by))
        total += by.shape[0]

    inf_time = time.time() - t0
    test_acc = correct / total

    with open(summary_file, "w") as f:
        f.write(f"framework: TensorFlow\nbatch_size: {batch_size}\nrun_id: {run_id}\n")
        f.write(f"epochs: {epochs}\ntotal_params: {total_params}\n")
        f.write(f"trainable_params: {trainable_params}\n")
        f.write(f"total_train_time_s: {total_time:.2f}\ntest_accuracy: {test_acc:.4f}\n")
        f.write(f"inference_time_s: {inf_time:.2f}\n")
        f.write(f"inference_throughput: {total / inf_time:.0f}\n")
        f.write(f"peak_gpu_mem_mb: {peak:.0f}\ntotal_energy_wh: {cum_energy:.4f}\n")

    print(f"  Test: {test_acc:.4f} | Time: {total_time:.0f}s | Saved: {log_file}")

    monitor_proc.terminate()
    monitor_proc.wait()

    # Clear
    del model, optimizer, loss_fn
    tf.keras.backend.clear_session()
    time.sleep(5)

####################################################################
# Run all the experiments
print("=" * 60)
print(f"  TensorFlow Experiment Suite: {len(EXPERIMENTS)} runs")
print("=" * 60)

gpus = tf.config.list_physical_devices('GPU')
print(f"GPUs: {gpus}")

for batch_size, epochs, run_id in EXPERIMENTS:
    run_experiment(batch_size, epochs, run_id)

print("\n All TensorFlow experiments complete.")