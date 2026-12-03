#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
WAN_PYTHON="${WAN_PYTHON:-$PROJECT_DIR/.venv/bin/python}"
PARKOUR_DATA="${PARKOUR_DATA:-$PROJECT_DIR/data/GameCrafter-Parkour-v3}"
PARKOUR_METADATA="${PARKOUR_METADATA:-$PARKOUR_DATA/wancond_parkour_metadata/metadata_all.jsonl}"
PARKOUR_CACHE="${PARKOUR_CACHE:-$PARKOUR_DATA/wancond_parkour_cache}"
PARKOUR_RUN="${PARKOUR_RUN:-$PROJECT_DIR/runs/parkour_stage0}"
PARKOUR_PORT="${PARKOUR_PORT:-29523}"
WAN_CHECKPOINT="${WAN_CHECKPOINT:-$PROJECT_DIR/models/Wan2.2-TI2V-5B}"
export WAN_CHECKPOINT
# Keep multiprocessing sockets and temporary files on the data volume.
export TMPDIR="${PARKOUR_TMPDIR:-$PROJECT_DIR/runs/.tmp}"
export TMP="$TMPDIR" TEMP="$TMPDIR"
mkdir -p "$TMPDIR"
cd "$PROJECT_DIR"
command="${1:-help}"
if (($#)); then shift; fi
case "$command" in
  prepare)
    "$WAN_PYTHON" -m unboundrun.training.prepare_data --data-root "$PARKOUR_DATA" --out "$(dirname -- "$PARKOUR_METADATA")" "$@"
    ;;
  verify)
    "$WAN_PYTHON" -m unboundrun.training.verify_cache --data "$PARKOUR_CACHE" --metadata "$PARKOUR_METADATA" "$@"
    ;;
  text|precompute|train0|train1|train2|train3)
    : "${PARKOUR_GPUS:?Set PARKOUR_GPUS to the GPU indices allocated to this job}"
    IFS=',' read -r -a gpu_list <<< "$PARKOUR_GPUS"
    for gpu in "${gpu_list[@]}"; do
      if [[ ! "$gpu" =~ ^[0-9]+$ ]]; then echo 'PARKOUR_GPUS must contain comma-separated GPU indices' >&2; exit 2; fi
    done
    if [[ "$command" == text ]]; then
      CUDA_VISIBLE_DEVICES="${gpu_list[0]}" "$WAN_PYTHON" -m unboundrun.training.precompute \
        "$PARKOUR_METADATA" "$PARKOUR_CACHE" --text "$@"
    elif [[ "$command" == precompute ]]; then
      pids=()
      trap 'for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done' EXIT INT TERM
      for rank in "${!gpu_list[@]}"; do
        CUDA_VISIBLE_DEVICES="${gpu_list[$rank]}" "$WAN_PYTHON" -m unboundrun.training.precompute \
          "$PARKOUR_METADATA" "$PARKOUR_CACHE" --rank "$rank" --world "${#gpu_list[@]}" "$@" &
        pids+=("$!")
      done
      for pid in "${pids[@]}"; do wait "$pid"; done
      pids=()
    else
      stage="${command#train}"
      fsdp_config=configs/training/accelerate_fsdp4.yaml
      if [[ "$stage" == 2 || "$stage" == 3 ]]; then fsdp_config=configs/training/accelerate_fsdp_dmd.yaml; fi
      if ((${#gpu_list[@]} == 1)); then
        exec env CUDA_VISIBLE_DEVICES="$PARKOUR_GPUS" "$WAN_PYTHON" -m "unboundrun.training.stage${stage}" \
          --data "$PARKOUR_CACHE" --out "$PARKOUR_RUN" "$@"
      else
        exec env CUDA_VISIBLE_DEVICES="$PARKOUR_GPUS" "$WAN_PYTHON" -m accelerate.commands.launch \
          --config_file "$fsdp_config" --num_processes "${#gpu_list[@]}" \
          --main_process_port "$PARKOUR_PORT" --module "unboundrun.training.stage${stage}" \
          --data "$PARKOUR_CACHE" --out "$PARKOUR_RUN" "$@"
      fi
    fi
    ;;
  *)
    echo 'Usage: bash scripts/run_parkour.sh {prepare|text|precompute|verify|train0|train1|train2|train3} [arguments]'
    echo 'Environment: PARKOUR_GPUS, PARKOUR_DATA, PARKOUR_METADATA, PARKOUR_CACHE, PARKOUR_RUN, PARKOUR_PORT, WAN_PYTHON, WAN_CHECKPOINT'
    ;;
esac
