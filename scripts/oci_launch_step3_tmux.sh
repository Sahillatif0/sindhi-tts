#!/usr/bin/env bash
# Launch Step 3 (StyleTTS2 Stage 1 + 2) on existing mounted Colab L4 session inside tmux.
# View live logs anytime with: tmux attach -t sindhi-tts
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
SESSION_NAME="${1:-sindhi-tts-l4}"
TMUX_NAME="sindhi-tts"
LOG_FILE="$HOME/sindhi-tts/step3_styletts2.log"

tmux kill-session -t "${TMUX_NAME}" 2>/dev/null || true
tmux new-session -d -s "${TMUX_NAME}" \
  "export PATH=\$HOME/.local/bin:\$PATH; export PYTHONUNBUFFERED=1; \
   colab exec -s ${SESSION_NAME} --timeout 0 -f \$HOME/sindhi-tts/scripts/colab_step3_train_styletts2.py 2>&1 | tee -a ${LOG_FILE}; \
   echo '=== STEP 3 FINISHED ==='; exec bash"

echo "Launched Step 3 inside tmux session '${TMUX_NAME}' (log: ${LOG_FILE})"
