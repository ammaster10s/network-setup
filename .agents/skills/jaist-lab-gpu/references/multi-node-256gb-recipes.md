# Running 256 GB Multi-Node Workloads on `dgx-01 + dgx-02`

`dgx-01` (Head) and `dgx-02` (Worker) are two 128 GB NVIDIA DGX Spark systems linked back-to-back via a **200GbE ConnectX-7 QSFP112 passive DAC cable** (configured via NVIDIA Sync Cluster Assistant or `netplan`).

Together they provide **`112 GB + 112 GB = 224 GB` of safe user-allocatable Unified Memory** (out of 256 GB total; 16 GB per node is reserved by `systemd` for Ubuntu OS, SSH, and NFS).

---

## 1. Mandatory Multi-Node Pre-Checks (Run on `dgx-01`)

Before launching any 2-node job, verify three things from `dgx-01`:

1. **Identify the 200GbE QSFP Interface & Peer IP:**
   ```bash
   # Find the ConnectX-7 QSFP interface (typically enp1s0f0np0 or similar with MTU 9000)
   ip -br addr | grep -E "192\.168\.100\.|np0"
   ```
   - Never run NCCL / Ray / MPI over the `150.65.x.x` (or `192.168.0.x`) **1GbE Buffalo switch** interface — tensor sync over 1GbE will be **200× slower**!
   - Always export the high-speed QSFP interface name (`<QSFP_IFACE>`) and IPs (`<HEAD_QSFP_IP>`, `<WORKER_QSFP_IP>`, e.g. `192.168.100.1` and `192.168.100.2`):
     ```bash
     export NCCL_SOCKET_IFNAME="<QSFP_IFACE>"
     export GLOO_SOCKET_IFNAME="<QSFP_IFACE>"
     export UCX_NET_DEVICES="<QSFP_IFACE>"
     ```
2. **Verify Passwordless SSH to `dgx-02` over QSFP:**
   ```bash
   ssh -o BatchMode=yes "${WORKER_QSFP_IP}" hostname
   ```
   *(Auto-configured via `/etc/profile.d/15-auto-cluster-ssh.sh` because `/home/$USER/.ssh` is shared on QNAP NAS.)*
3. **Verify Booking Ownership on BOTH `dgx-01` and `dgx-02`:**
   - Ensure `DGX-256GB` is booked on `http://serebii.jaist.ac.jp/book` so nobody is running jobs on `dgx-02`.

---

## 2. Recipe A — Multi-Node `vLLM` Inference (`TP=2` via Ray, up to ~220–240 GB Models)

1. **Start Ray Head on `dgx-01` (bound to the 200GbE QSFP IP):**
   ```bash
   ray start --head --node-ip-address="${HEAD_QSFP_IP}" --port=6379 --num-gpus=1
   ```
2. **Start Ray Worker on `dgx-02` (from `dgx-01` via SSH):**
   ```bash
   ssh "${WORKER_QSFP_IP}" \
     "NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME} GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME} \
      HF_HUB_CACHE=/nas/models/huggingface/hub \
      ray start --address='${HEAD_QSFP_IP}:6379' --node-ip-address='${WORKER_QSFP_IP}' --num-gpus=1"
   ```
3. **Launch `vLLM` with `--tensor-parallel-size 2` (or `--pipeline-parallel-size 2`):**
   - Keep `--gpu-memory-utilization 0.84` (`~107 GB` per node) so neither node hits the `112 GB` `systemd` hard cgroup ceiling:
   ```bash
   vllm serve <org/model-name> \
     --distributed-executor-backend ray \
     --tensor-parallel-size 2 \
     --gpu-memory-utilization 0.84 \
     --download-dir /nas/models/huggingface/hub \
     --host 127.0.0.1 --port 8000
   ```
4. **Clean Up Ray When Finished (Critical — Do Not Leave Zombie Workers!):**
   ```bash
   ssh "${WORKER_QSFP_IP}" "ray stop --force" && ray stop --force
   ```

---

## 3. Recipe B — PyTorch Distributed Training / Fine-Tuning (`torchrun --nnodes=2`)

Because `/home/$USER` and `/nas` are shared across `dgx-01` and `dgx-02` via QNAP NFS, **both nodes already see the exact same script, virtualenv, and `/nas` paths** without copying files:

```bash
# On dgx-01 (Rank 0) + launch Rank 1 on dgx-02 simultaneously:
MASTER_ADDR="${HEAD_QSFP_IP}"
MASTER_PORT=29500

ssh "${WORKER_QSFP_IP}" "cd '$PWD' && \
  NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME} GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME} \
  HF_HUB_CACHE=/nas/models/huggingface/hub \
  torchrun --nnodes=2 --nproc_per_node=1 --node_rank=1 \
    --master_addr=${MASTER_ADDR} --master_port=${MASTER_PORT} train.py" &

NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME}" GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME}" \
torchrun --nnodes=2 --nproc_per_node=1 --node_rank=0 \
  --master_addr="${MASTER_ADDR}" --master_port="${MASTER_PORT}" train.py
```

---

## 4. Recipe C — TensorRT-LLM / OpenMPI (`mpirun -np 2`)

```bash
mpirun -np 2 \
  -H "${HEAD_QSFP_IP}:1,${WORKER_QSFP_IP}:1" \
  --mca btl_tcp_if_include "${NCCL_SOCKET_IFNAME}" \
  -x NCCL_SOCKET_IFNAME \
  -x HF_HUB_CACHE=/nas/models/huggingface/hub \
  trtllm-llmapi-launch python3 run_infer.py
```
