#!/usr/bin/env bash
# Orchestrate Sindhi StyleTTS2 training on Google Colab Pro via OCI colab-cli.
# Always stops the Colab session on exit (trap) so zero compute units are wasted.
#
# Usage on OCI instance (colab-cli-instance):
#   ./scripts/oci_run_pipeline.sh prep     # CPU runtime (~0 units): prepare 24 kHz Rasa dataset
#   ./scripts/oci_run_pipeline.sh aligner  # T4/L4 GPU (~5-10 units): fine-tune AuxiliaryASR
#   ./scripts/oci_run_pipeline.sh train    # L4 GPU (~50-80 units): StyleTTS2 Stage 1 + 2
#   ./scripts/oci_run_pipeline.sh export   # CPU runtime (~0 units): ONNX GPU+CPU export

set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
export PYTHONUNBUFFERED=1

STAGE="${1:-prep}"
REPO_DIR="${REPO_DIR:-$HOME/sindhi-tts}"
SESSION="sindhi-tts-${STAGE}"

cleanup() {
    echo "=== Stopping Colab session '${SESSION}' to protect compute units ==="
    colab stop -s "${SESSION}" || true
}
trap cleanup EXIT

sync_repo_to_colab() {
    echo "=== Syncing sindhi-tts repo to Colab session '${SESSION}' ==="
    tar -czf /tmp/sindhi-tts-src.tar.gz -C "$(dirname "$REPO_DIR")" \
        --exclude='.git' --exclude='__pycache__' --exclude='data' \
        "$(basename "$REPO_DIR")"
    colab upload -s "${SESSION}" /tmp/sindhi-tts-src.tar.gz /content/sindhi-tts-src.tar.gz
    colab exec -s "${SESSION}" -c "import subprocess; subprocess.check_call(['tar', '-xzf', '/content/sindhi-tts-src.tar.gz', '-C', '/content'])"
}

case "${STAGE}" in
    prep)
        colab new -s "${SESSION}"
        colab drivemount -s "${SESSION}"
        sync_repo_to_colab
        colab exec -s "${SESSION}" --timeout 0 -f "${REPO_DIR}/scripts/colab_step1_prep_dataset.py"
        ;;
    aligner)
        colab new -s "${SESSION}" --gpu L4
        colab drivemount -s "${SESSION}"
        sync_repo_to_colab
        colab exec -s "${SESSION}" --timeout 0 -f "${REPO_DIR}/scripts/colab_step2_train_aligner.py"
        ;;
    train)
        colab new -s "${SESSION}" --gpu L4
        colab drivemount -s "${SESSION}"
        sync_repo_to_colab
        colab exec -s "${SESSION}" --timeout 0 -f "${REPO_DIR}/scripts/colab_step3_train_styletts2.py"
        ;;
    export)
        colab new -s "${SESSION}"
        colab drivemount -s "${SESSION}"
        sync_repo_to_colab
        colab exec -s "${SESSION}" --timeout 0 -f "${REPO_DIR}/scripts/colab_step4_export_onnx.py"
        ;;
    *)
        echo "Unknown stage '${STAGE}'. Expected: prep | aligner | train | export"
        exit 1
        ;;
esac
