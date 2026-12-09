# Storage Paths, Hugging Face Sharing & Unified Memory Rules

## 1. Directory Map Across All 5 Servers (`dgx-01..03`, `rtx-01..02`)

| Path | Backing Storage | Purpose & Agent Rules |
| :--- | :--- | :--- |
| `/home/$USER` | **QNAP NAS (`NFSv4`)** | User source code, git repos, scripts, SSH keys, and private `~/.cache/huggingface/token`. Shared identically across all 5 servers and laptop SMB (`smb://<NAS_IP>/home`). |
| `/nas/models/huggingface/hub` | **QNAP NAS (`NFSv4` + `cachefilesd`)** | **Shared `HF_HUB_CACHE` (`chmod 3775`)**. Every Hugging Face model is downloaded **once** here and reused by all 50+ users. Never delete models here or point `HF_HUB_CACHE` elsewhere. |
| `/nas/datasets/huggingface` | **QNAP NAS (`NFSv4` + `cachefilesd`)** | **Shared `HF_DATASETS_CACHE`**. Common Hugging Face datasets shared across lab members. |
| `/nas/datasets/<name>` | **QNAP NAS (`NFSv4` + `cachefilesd`)** | Custom lab datasets (read directly over NFS; `cachefilesd` automatically caches hot blocks on each server's local NVMe SSD). |
| `/nas/experiments/$USER/<proj>` | **QNAP NAS (`NFSv4`)** | All final checkpoints, LoRA weights, TensorBoard/W&B offline logs, and evaluation outputs. |
| `/nas/envs/$USER` | **QNAP NAS (`NFSv4`)** | Conda environments & large shared toolchains (keep architecture-specific envs separate: `aarch64` for DGX Spark vs `x86_64` for RTX servers!). |
| `/tmp/$USER-*` | **Local Server Disk** | Ephemeral `pip`/`uv` caches and temporary full-weight step checkpoints (`save_total_limit=1`). Auto-purged after 3 days; never leave permanent data here. |

---

## 2. Architecture Warning: ARM64 (`dgx-01..03`) vs. x86_64 (`rtx-01..02`)

Because `/home/$USER` and `/nas/envs/$USER` are shared across **both** DGX Spark (`aarch64` Grace ARM CPU + Blackwell `sm_121` GPU) and RTX servers (`x86_64` Intel/AMD CPU + RTX GPU):

- **NEVER reuse the same `.venv` or Conda environment across a DGX Spark and an RTX server!** Compiled Python wheels (`torch`, `triton`, `bitsandbytes`, `vllm`) are CPU/GPU-architecture specific.
- Always name virtual environments with the architecture suffix:
  - On `dgx-01..03` (`aarch64`): `.venv-dgx` or `/nas/envs/$USER/py312-dgx`
  - On `rtx-01..02` (`x86_64`): `.venv-rtx` or `/nas/envs/$USER/py312-rtx`

---

## 3. DGX Spark 128 GB Unified Memory Rules (`MemoryMax=112G`)

Unlike discrete RTX servers (which have separate System RAM and PCIe GPU VRAM), **NVIDIA DGX Spark shares one single 128 GB LPDDR5x pool between Linux CPU processes and CUDA GPU allocations**:

1. **`systemd` Hard Limit (`112 GB`):**
   - `user-.slice` throttles above `104 GB` and hard-kills user processes at **`112 GB`** so `16 GB` stays guaranteed for Ubuntu OS, SSH, and NFS.
2. **Watch `DataLoader(num_workers=...)` + `pin_memory`:**
   - Every PyTorch `DataLoader` CPU worker consumes Unified Memory from **the exact same 112 GB budget** as your GPU model and KV cache!
   - When loading a large model (>80 GB) on DGX Spark:
     - Set `num_workers=2` (not `16`!) and avoid huge in-RAM dataset preloading (`datasets.load_dataset(..., keep_in_memory=False)` — let memory-mapped Arrow files stream from `/nas`).
     - In `vLLM`, set `--gpu-memory-utilization 0.84` (never `0.95+`) so CPU overhead + CUDA context stay safely below `112 GB`.

---

## 4. Cold vs. Warm Model Load Times on Phase-1 `1GbE` Switch

- **Generation / Training `tokens/s`:** **0% affected** by the 1GbE NAS link once weights are in GPU RAM.
- **First Cold Load of a 70B FP16 (~140 GB) model on a given server:** Takes ~20 minutes over 1GbE while Ubuntu `cachefilesd` populates `/var/cache/fscache` on the local NVMe SSD. Do not kill the script thinking it hung—check `iotop` / `ifstat` or `ls -lh /var/cache/fscache`!
- **Second+ Warm Load on that same server:** Completes in **~25–35 seconds** directly from the local NVMe `fscache` (and Linux auto-evicts oldest cache blocks when free local SSD drops below 15%).
