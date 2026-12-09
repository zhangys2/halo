#!/usr/bin/env bash
# Shared by the HF launchers. Use a clean quant/ tree and a private output bucket.
# HF_USER names the namespace; HF_OUTPUT_BUCKET defaults to halo-runs.
# HF_DATA_VOLUME is a local directory or hf:// volume source (without the mount suffix).
# HF_TOKEN is supplied by the operator's environment; never pass its value on the CLI.

readonly halo_image=public.ecr.aws/whitecircle/halo:hopper-1.3.0
quant_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)

parse_job_options() {
    dry_run=false
    dataset_override=
    while (($#)); do
        case "$1" in
            --dry-run) dry_run=true ;;
            --dataset=?*)
                if [[ $allow_dataset != true || -n $dataset_override ]]; then
                    printf 'Unexpected or repeated --dataset override\n' >&2
                    exit 2
                fi
                dataset_override=${1#*=}
                ;;
            *)
                printf 'Usage: bash %s [--dry-run]' "${0##*/}" >&2
                [[ $allow_dataset != true ]] || printf ' [--dataset=SOURCE]' >&2
                printf '\n' >&2
                exit 2
                ;;
        esac
        shift
    done
}

run_hf_job() {
    local name=$1 flavor=$2 timeout=$3
    shift 3
    local -a command=(hf jobs run --detach --name "$name" --flavor "$flavor" --timeout "$timeout"
        --namespace "${HF_USER:?Set HF_USER to your Hugging Face namespace}"
        --secrets HF_TOKEN
        --env TMPDIR=/root/tmp
        --env HF_HOME=/root/tmp/hf
        --env PYTHONPATH=/workspace
        --env PYTHONDONTWRITEBYTECODE=1
        --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
        --volume "$quant_dir:/workspace/quant:ro"
        --volume "hf://buckets/$HF_USER/${HF_OUTPUT_BUCKET:-halo-runs}:/outputs")
    if [[ -n ${HF_DATA_VOLUME:-} ]]; then
        command+=(--volume "$HF_DATA_VOLUME:/data:ro")
    fi
    command+=("$halo_image" -- bash -ec 'mkdir -p -- "$TMPDIR"; exec "$@"' bash "$@")
    if [[ $dry_run == true ]]; then
        printf '%q' "${command[0]}"
        printf ' %q' "${command[@]:1}"
        printf '\n'
    else
        exec "${command[@]}"
    fi
}

require_data_volume() {
    if [[ $1 == /data/* && -z ${HF_DATA_VOLUME:-} ]]; then
        printf 'Set HF_DATA_VOLUME to mount /data, or select a Hub dataset instead.\n' >&2
        exit 2
    fi
}
