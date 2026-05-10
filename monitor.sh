LOG="${1:-monitor.csv}"

echo "timestamp,gpu_util_pct,gpu_mem_used_mb,gpu_mem_total_mb,gpu_temp_c,gpu_power_w,cpu_percent,ram_used_mb,ram_total_mb,disk_read_kb,disk_write_kb" > "$LOG"

# Get initial disk stats
prev_read=$(cat /proc/diskstats 2>/dev/null | awk '{sum+=$6} END{print sum}' || echo 0)
prev_write=$(cat /proc/diskstats 2>/dev/null | awk '{sum+=$10} END{print sum}' || echo 0)

while true; do
    # GPU metrics
    gpu_line=$(nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw \
        --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')

    # CPU percent
    cpu=$(top -bn1 2>/dev/null | grep "Cpu(s)" | awk '{print 100 - $8}' || echo 0)

    # RAM
    ram_used=$(free -m 2>/dev/null | awk '/Mem:/{print $3}' || echo 0)
    ram_total=$(free -m 2>/dev/null | awk '/Mem:/{print $2}' || echo 0)

    # Disk I/O
    curr_read=$(cat /proc/diskstats 2>/dev/null | awk '{sum+=$6} END{print sum}' || echo 0)
    curr_write=$(cat /proc/diskstats 2>/dev/null | awk '{sum+=$10} END{print sum}' || echo 0)
    disk_read_kb=$(( (curr_read - prev_read) / 2 ))
    disk_write_kb=$(( (curr_write - prev_write) / 2 ))
    prev_read=$curr_read
    prev_write=$curr_write

    ts=$(date +%Y-%m-%dT%H:%M:%S)
    echo "${ts},${gpu_line},${cpu},${ram_used},${ram_total},${disk_read_kb},${disk_write_kb}" >> "$LOG"

    sleep 1
done