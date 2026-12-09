---
name: jaist-lab-gpu
description: >-
  Use this skill whenever running, debugging, deploying, or configuring AI/ML workloads,
  Python/PyTorch/vLLM/TensorRT-LLM/Ollama jobs, Hugging Face downloads, datasets, SSH connections,
  or storage paths on the JAIST Lab GPU cluster (dgx-01, dgx-02, dgx-03, rtx-01, rtx-02),
  QNAP TS-673A NAS (/home, /nas), or Mac mini booking portal (serebii). Enforces mandatory
  pre-flight booking checks, NAS-only storage rules, single-copy Hugging Face caching,
  DGX 112GB unified memory guardrails, and 2-node 256GB coupled DGX execution.
---

# JAIST Lab GPU & QNAP NAS Agent Skill

Follow these lab-specific procedures whenever assisting a lab member with code execution, model loading, dataset storage, or distributed jobs on the JAIST Lab infrastructure.

---

## 1. Lab Topology & Server Targets

All machines run on the **JAIST Campus LAN** (`*.jaist.ac.jp`) and share **one QNAP NAS LDAP account** + **shared NFSv4 directories** (`/home/<user>` and `/nas`):

| Target | Hostname(s) | Hardware & Memory Limit | When to Use |
| :--- | :--- | :--- | :--- |
| **Coupled 2-DGX (256 GB Pool)** | **`dgx-01`** *(SSH here)* + `dgx-02` *(worker)* | 2× NVIDIA DGX Spark linked via **200GbE QSFP** (`112 GB + 112 GB` safe user RAM cap) | Multi-node jobs & large models (>105 GB up to ~256 GB) via `vLLM (TP=2)`, `TRT-LLM`, `Ray`, or `torchrun --nnodes=2`. **Never SSH directly into `dgx-02` to start standalone jobs.** |
| **Standalone DGX (128 GB)** | **`dgx-03`** | 1× NVIDIA DGX Spark (`112 GB` hard `systemd` RAM cap; 16 GB reserved for OS) | Single-node Grace Blackwell ARM64 training, fine-tuning, and ≤105 GB inference. |
| **RTX GPU Servers** | **`rtx-01`**, **`rtx-02`** | x86_64 Linux discrete NVIDIA RTX GPUs (`88%` host RAM cap) | Standard x86 CUDA training, prototyping, and single-server experiments. |
| **Account & Primary Storage** | **QNAP `TS-673A` NAS** | RAID 5 shared pool (`1GbE` LAN phase-1 link + local `cachefilesd` NVMe read cache on servers) | Holds **all** permanent code (`~`), shared models (`/nas/models`), datasets (`/nas/datasets`), and experiment outputs (`/nas/experiments/<user>`). |
| **Booking & Side Monitor** | **`serebii`** *(Mac mini)* | Hosts Lab Booking Website (`http://serebii.jaist.ac.jp/book`) | Out-of-band reservation portal & status sync. Never route bulk files through `serebii`. |

---

## 2. Mandatory Pre-Flight Check (Run BEFORE Starting Any GPU / Heavy CPU Job)

Before launching `python`, `torchrun`, `vllm`, `ollama`, `pytest` with CUDA, or any memory-heavy command on a lab server, **always run the pre-flight check script first**:

```bash
bash "$(dirname "$0")/scripts/check-server-status.sh"   # or run ./scripts/check-server-status.sh from this skill directory
```
*(If running remotely via SSH where the skill lives at `~/.agents/skills/jaist-lab-gpu`, run: `bash ~/.agents/skills/jaist-lab-gpu/scripts/check-server-status.sh`)*

### How to Act on Pre-Flight Output
1. **If `BOOKING_CONFLICT=1` (another user booked this server):**
   - **STOP IMMEDIATELY.** Do **not** launch any GPU process, model load, or heavy CPU build.
   - Report who holds the active booking, their time window, and the booking URL (`http://serebii.jaist.ac.jp/book`). Light file editing in `/home/$USER` or `/nas/experiments/$USER` is allowed.
2. **If `NO_ACTIVE_BOOKING=1`:**
   - Remind the user to reserve the server on `http://serebii.jaist.ac.jp/book` before starting long or full-memory GPU runs.
3. **Verify Free Memory:**
   - On `dgx-01`, `dgx-02`, `dgx-03`: CPU RAM and GPU VRAM are **the same 128 GB Unified Memory pool**, capped at **`112 GB`** by `systemd` (`user-.slice`). Keep total model + KV cache + host buffers **≤ 104–108 GB per node** or the kernel cgroup OOM killer will terminate the process.

---

## 3. Strict File, Model & Checkpoint Rules (Keep Local Disk at 0 GB)

Never store datasets, virtual environments, model weights, or checkpoints on the server's local root disk (`/`).

1. **Where Everything Must Live:**
   - **Project source code:** `/home/$USER/<project>` (NFS-mounted from QNAP NAS; accessible from all 5 servers and laptop SMB).
   - **Hugging Face base models & datasets (Shared Single Copy):**
     - Never override `HF_HUB_CACHE` or `HF_DATASETS_CACHE` to a private home directory!
     - Confirm `HF_HUB_CACHE=/nas/models/huggingface/hub` and `HF_DATASETS_CACHE=/nas/datasets/huggingface` so models are downloaded **once** for all 50+ lab members.
     - Keep `HF_HOME=$HOME/.cache/huggingface` so the user's personal `hf auth login` token (`~/.cache/huggingface/token`) stays private (`chmod 600`).
   - **Experiment outputs, logs & fine-tuned LoRAs/checkpoints:** `/nas/experiments/$USER/<project>/`.
   - **Conda / Python virtualenvs (Separate ARM64 vs. x86_64!):** Because `/home/$USER` is shared across **ARM64 DGX Spark (`aarch64`)** and **x86_64 RTX servers**, **never share one `.venv` across both!** Always use `.venv-dgx` (or `/nas/envs/$USER/<env>-dgx`) on `dgx-01..03` and `.venv-rtx` (or `/nas/envs/$USER/<env>-rtx`) on `rtx-01..02`.
   - **Temporary pip/uv caches & intermediate step checkpoints:** `/tmp/$USER-...` (auto-purged; copy final checkpoints to `/nas/experiments/$USER/` before finishing!).
2. **1GbE Switch Checkpoint Rule (Avoid 20-Minute Training Pauses):**
   - Saving **LoRA / QLoRA adapters** (~100–300 MB) directly to `/nas/experiments/$USER/` is fast (~2 sec) — save directly to `/nas`.
   - Saving **full-weight 70B+ checkpoints** (100+ GB) every few hundred steps over 1GbE takes ~15–20 min per save. Write intermediate step checkpoints to `/tmp/$USER-ckpt` (keep only `save_total_limit=1` or `2` so local disk stays clean!), and move only the **final** checkpoint to `/nas/experiments/$USER/` at the end of training, then delete `/tmp/$USER-ckpt`.

For detailed storage troubleshooting and memory tuning, read [storage-and-memory-rules.md](./references/storage-and-memory-rules.md).

---

## 4. Running 256 GB Multi-Node Models on `dgx-01 + dgx-02`

When a model exceeds single-node capacity (>105 GB, e.g. 70B FP16 with huge context, 120B–235B, or 405B AWQ/FP4):

1. Ensure the user booked **`DGX-256GB` (`dgx-01 + dgx-02`)** and is logged into **`dgx-01`** (never `dgx-03` or `rtx-*`).
2. Always verify the **200GbE ConnectX-7 QSFP link** is used for inter-node tensor traffic (never the 1GbE LAN switch!).
3. Read [multi-node-256gb-recipes.md](./references/multi-node-256gb-recipes.md) for the exact validated launch commands (`vLLM TP=2`, `TensorRT-LLM mpirun`, `PyTorch torchrun`, and `Ray`).
