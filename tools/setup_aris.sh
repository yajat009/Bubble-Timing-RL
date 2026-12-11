#!/bin/bash
# Install ARIS (github.com/wanshuiyin/Auto-claude-code-research-in-sleep) into this repo, project-local.
# The skills are symlinks into an ARIS clone, so they are not committed; run this once per machine.
#   bash tools/setup_aris.sh            # clone ARIS to ~/aris_repo at the pinned commit, link the skills
#   ARIS_DIR=/path bash tools/setup_aris.sh
# Then, once per machine, register the reviewer (needs your own Codex/ChatGPT login: `codex login`):
#   claude mcp add codex -s user -- python3 "$HOME/aris_repo/mcp-servers/codex-exec/server.py"
# Without Codex, use the human-in-the-loop reviewer instead and pass `— reviewer: manual` to the loops:
#   claude mcp add manual-review -s user -- python3 "$HOME/aris_repo/mcp-servers/manual-review/server.py"
set -euo pipefail
ARIS_DIR=${ARIS_DIR:-$HOME/aris_repo}
ARIS_COMMIT=ae2e4ae49d12ed8cce01f4927c43c7ade97271df   # tested Dec 11, 2026
[ -d "$ARIS_DIR/.git" ] || git clone https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep.git "$ARIS_DIR"
git -C "$ARIS_DIR" fetch -q origin && git -C "$ARIS_DIR" checkout -q "$ARIS_COMMIT"
cd "$(dirname "$0")/.."
# Experiment and review skills only: no paper writing, the v4 report is final.
{ yes y || true; } | bash "$ARIS_DIR/tools/install_aris.sh" --no-doc \
  --groups experiments,review-loop --skills research-wiki,experiment-audit,result-to-claim
echo "ARIS skills linked under .claude/skills. Read CLAUDE.md before starting a loop."
