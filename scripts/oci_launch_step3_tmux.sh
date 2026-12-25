#!/usr/bin/env bash
# Launch Step 3 (StyleTTS2) -> Step 4 (ONNX GPU/CPU Export) -> Eval -> Auto-Stop
# on an existing mounted Colab GPU session inside persistent tmux session `sindhi-tts`.
# View live logs anytime with: tmux attach -t sindhi-tts
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
SESSION_NAME="${1:-sindhi-tts-a100}"
TMUX_NAME="sindhi-tts"
LOG_FILE="$HOME/sindhi-tts/step3_styletts2.log"

tmux kill-session -t "${TMUX_NAME}" 2>/dev/null || true
tmux new-session -d -s "${TMUX_NAME}" \
  "export PATH=\$HOME/.local/bin:\$PATH; export PYTHONUNBUFFERED=1; \
   set -o pipefail; \
   colab exec -s ${SESSION_NAME} --timeout 0 -f \$HOME/sindhi-tts/scripts/colab_step3_train_styletts2.py 2>&1 | tee -a ${LOG_FILE} && \
   echo '=== STEP 3 DONE -> STARTING STEP 4 ONNX EXPORT ===' | tee -a ${LOG_FILE} && \
   colab exec -s ${SESSION_NAME} --timeout 0 -f \$HOME/sindhi-tts/scripts/colab_step4_export_onnx.py 2>&1 | tee -a ${LOG_FILE} && \
   echo '=== STEP 4 DONE -> GENERATING EVAL SAMPLES ===' | tee -a ${LOG_FILE} && \
   colab exec -s ${SESSION_NAME} --timeout 0 -f \$HOME/sindhi-tts/scripts/colab_eval_samples.py 2>&1 | tee -a ${LOG_FILE} && \
   echo '=== STOPPING COLAB SESSION ${SESSION_NAME} TO PROTECT COMPUTE UNITS ===' | tee -a ${LOG_FILE} && \
   colab stop -s ${SESSION_NAME} || \
   echo '=== PIPELINE STOPPED WITH ERROR (SESSION KEPT ALIVE FOR RECOVERY) ===' | tee -a ${LOG_FILE}; \
   exec bash"

echo "Launched Step 3->4->Eval->AutoStop inside tmux session '${TMUX_NAME}' on '${SESSION_NAME}' (log: ${LOG_FILE})"
