#!/usr/bin/env bash
# [MẶC ĐỊNH, TỐT NHẤT] best.pt -> bỏ box trùng -> ByteTrack -> crop thân áo hybrid (pose cho box >= 200px)
# -> legibility -> PARSeq -> bỏ phiếu theo track. Precision 63.8% / recall 56.5% trên 45 track gán nhãn (video1).
# MINIMAP=1: thêm minimap 2D (PnLCalib MV) + nối định danh cầu thủ; chậm hơn ~2.7 lần.
#   bash scripts/run_best.sh <video> [output_dir] [flag thêm...]
#   MINIMAP=1 MAX_FRAMES=1500 bash scripts/run_best.sh match.mp4 outputs/best_minimap
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
MM=()
[[ "${MINIMAP:-0}" == "1" ]] && MM=(--minimap)
"$PYTHON" run.py --source "$SOURCE" --output "${OUT:-outputs/best}" "${COMMON[@]}" \
  --det-model best.pt --torso-mode hybrid ${MM[@]+"${MM[@]}"} \
  ${EXTRA[@]+"${EXTRA[@]}"}
