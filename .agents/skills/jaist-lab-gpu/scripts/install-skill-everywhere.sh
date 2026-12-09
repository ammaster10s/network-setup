#!/usr/bin/env bash
# install-skill-everywhere.sh
# Installs or symlinks the `jaist-lab-gpu` skill into standard global skill discovery directories
# so Antigravity, T3 Code, Claude Code, OpenAI Codex, Gemini CLI, and Cursor all load it automatically.
#
# Usage (for any lab member on a server OR on their personal Mac/Linux laptop):
#   bash install-skill-everywhere.sh [--copy]

set -euo pipefail

SKILL_NAME="jaist-lab-gpu"
SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="symlink"
[[ "${1:-}" == "--copy" ]] && MODE="copy"

TARGET_PARENTS=(
  "${HOME}/.agents/skills"
  "${HOME}/.gemini/config/skills"
  "${HOME}/.claude/skills"
  "${HOME}/.codex/skills"
)

for parent in "${TARGET_PARENTS[@]}"; do
  mkdir -p "$parent"
  dest="${parent}/${SKILL_NAME}"
  if [[ "$dest" == "$SRC_DIR" ]]; then
    continue
  fi
  rm -rf "$dest"
  if [[ "$MODE" == "copy" ]]; then
    cp -R "$SRC_DIR" "$dest"
    echo "✅ Copied skill -> $dest"
  else
    ln -s "$SRC_DIR" "$dest"
    echo "✅ Linked skill -> $dest -> $SRC_DIR"
  fi
done

echo "Done! '${SKILL_NAME}' is now active across your AI coding agents."
