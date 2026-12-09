# JAIST Lab GPU & NAS — AI Agent Skill (`jaist-lab-gpu`)

Official AI coding agent skill for **JAIST Lab members** using our shared GPU servers (**`dgx-01` + `dgx-02` 256 GB coupled pool**, **`dgx-03` 128 GB standalone**, **`rtx-01`**, **`rtx-02`**) and **QNAP NAS** (`/home` & `/nas`).

Installing this skill teaches your AI coding assistant (**Claude Code, OpenAI Codex, Antigravity, T3 Code, Gemini CLI, Cursor**) how our lab servers work—so it automatically checks active server bookings before running GPU jobs, keeps heavy data on `/nas`, reuses our shared Hugging Face model cache, respects the 112 GB DGX unified memory limit, and launches 256 GB multi-node models properly.

---

## 1. Install the Skill (1 Command)

Run this on your Mac / Linux laptop (or inside WSL on Windows):

```bash
git clone https://github.com/ammaster10s/network-setup.git /tmp/jaist-lab-skill && \
bash /tmp/jaist-lab-skill/.agents/skills/jaist-lab-gpu/scripts/install-skill-everywhere.sh --copy && \
rm -rf /tmp/jaist-lab-skill
```

This installs `jaist-lab-gpu` into:
- `~/.agents/skills/jaist-lab-gpu` *(Antigravity, T3 Code, Cursor, Codex)*
- `~/.claude/skills/jaist-lab-gpu` *(Claude Code)*
- `~/.codex/skills/jaist-lab-gpu` *(OpenAI Codex CLI)*
- `~/.gemini/config/skills/jaist-lab-gpu` *(Gemini CLI / Antigravity global)*

> **Note:** When you SSH directly into `dgx-01..03` or `rtx-01..02`, this skill is **already pre-installed** in your shared `/home/$USER` directory automatically.

---

## 2. How to Use the Lab System (Quick Guide for Members)

### A. Book First → Log In with Your NAS Account
1. **Reserve a server slot** on the lab booking website (`http://serebii.jaist.ac.jp/book`) before starting GPU jobs.
2. **Use one account everywhere** (same username & password on QNAP NAS, `dgx-01..03`, and `rtx-01..02`):
   - **256 GB Coupled Pool (`dgx-01 + dgx-02`):** `ssh <user>@dgx-01` *(for huge >105 GB up to ~256 GB models; never start standalone jobs directly on `dgx-02`)*
   - **128 GB Standalone DGX:** `ssh <user>@dgx-03`
   - **RTX GPU Servers:** `ssh <user>@rtx-01` or `ssh <user>@rtx-02`
3. If a terminal prints **`⚠️ SERVER CURRENTLY IN USE / BOOKED`** on login, another lab member holds the active reservation—edit files only and do not start GPU runs.

### B. Where to Put Your Files (Keep Server Local Disk at 0 GB)
All 5 servers mount the QNAP NAS automatically—**you never need to `scp` or copy datasets onto a DGX/RTX local disk**:

| What You Are Storing | Path to Use | Notes |
| :--- | :--- | :--- |
| **Your code & git repos** | `~/my-project` (`/home/$USER/...`) | Same folder across all 5 servers & laptop SMB (`smb://<NAS_IP>/home`). |
| **Hugging Face base models** | Automatic (`/nas/models/huggingface/hub`) | Pre-configured via `HF_HUB_CACHE` — models download **once** and share across all users. Run `hf auth login` normally; your token stays private in `~/.cache/huggingface/token`. |
| **Shared datasets** | `/nas/datasets/...` | Read directly from `/nas` (servers auto-cache hot blocks on local NVMe). |
| **Your checkpoints & outputs** | `/nas/experiments/$USER/<project>/` | Save LoRAs, logs, plots, and final weights here. |
| **Python virtualenvs (`.venv`)** | `.venv-dgx` *(on DGX)* vs `.venv-rtx` *(on RTX)* | **Important:** DGX Spark is `ARM64` (`aarch64`) while RTX servers are `x86_64` — keep separate virtual environments for each! |

### C. Example Prompts You Can Ask Your AI Agent
Once installed, your AI agent automatically follows the skill when you ask things like:
- *"Check if `dgx-03` is free right now and run my QLoRA fine-tuning script saving outputs to `/nas`."*
- *"Set up a Python environment on `dgx-01` and serve `Qwen/Qwen2.5-72B-Instruct` across both coupled DGX units (`TP=2`) using vLLM."*
- *"Why did my PyTorch job get killed near 112 GB on `dgx-03`? Adjust my DataLoader and batch size to fit the DGX Spark unified memory limit."*

---

## 3. What's Inside This Skill

- [`.agents/skills/jaist-lab-gpu/SKILL.md`](./.agents/skills/jaist-lab-gpu/SKILL.md) — Main instructions & pre-flight rules for AI agents.
- [`.agents/skills/jaist-lab-gpu/scripts/check-server-status.sh`](./.agents/skills/jaist-lab-gpu/scripts/check-server-status.sh) — Pre-flight check (booking status, RAM/GPU usage, NAS mounts, HF cache).
- [`.agents/skills/jaist-lab-gpu/scripts/install-skill-everywhere.sh`](./.agents/skills/jaist-lab-gpu/scripts/install-skill-everywhere.sh) — Cross-agent skill installer.
- [`.agents/skills/jaist-lab-gpu/references/multi-node-256gb-recipes.md`](./.agents/skills/jaist-lab-gpu/references/multi-node-256gb-recipes.md) — 2-node 256 GB recipes (`vLLM TP=2`, `PyTorch torchrun`, `TensorRT-LLM`).
- [`.agents/skills/jaist-lab-gpu/references/storage-and-memory-rules.md`](./.agents/skills/jaist-lab-gpu/references/storage-and-memory-rules.md) — Storage paths, ARM64 vs. x86_64 envs, and 112 GB unified memory tuning.
