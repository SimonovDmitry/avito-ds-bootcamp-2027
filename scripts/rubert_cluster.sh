#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "$0")" && pwd)
if [[ -f "$script_dir/../src/__main__.py" ]]; then
    cd -- "$script_dir/.."
else
    cd -- "${SLURM_SUBMIT_DIR:?Запустите sbatch из корня проекта}"
fi
if [[ ! -f src/__main__.py ]]; then
    printf 'Пакет src не найден в рабочем каталоге %s\n' "$PWD" >&2
    exit 2
fi

stage=${1:-benchmark}
model=${RUBERT_MODEL:-rubert-candidate}
legacy_dir=
case "$model" in
    rubert) model=rubert-candidate ;;
    rubert-d1) model=rubert-max-aware ;;
    rubert-d2) model=rubert-hierarchical ;;
esac
default_batch_size=32
default_max_length=192
case "$model" in
    rubert-candidate) default_dir=artifacts/rubert_candidate; legacy_dir=artifacts/rubert ;;
    rubert-joint) default_dir=artifacts/rubert_joint ;;
    rubert-max-aware) default_dir=artifacts/rubert_max_aware; legacy_dir=artifacts/rubert_d1 ;;
    rubert-hierarchical) default_dir=artifacts/rubert_hierarchical; legacy_dir=artifacts/rubert_d2 ;;
    rubert-span)
        default_dir=artifacts/rubert_span
        default_batch_size=16
        default_max_length=320
        ;;
    rubert-verifier)
        default_dir=artifacts/rubert_verifier
        default_batch_size=8
        default_max_length=512
        ;;
    *) printf 'Неизвестная модель RuBERT: %s\n' "$model" >&2; exit 2 ;;
esac
training_options=(--model "$model")
if [[ "${RUBERT_LEXICAL:-0}" == 1 ]]; then
    default_dir="${default_dir}_lexical"
    legacy_dir=${legacy_dir:+${legacy_dir}_lexical}
    training_options+=(--lexical)
fi
if [[ "$stage" != benchmark && -n "$legacy_dir" && ! -d "$default_dir/train" && -d "$legacy_dir/train" ]]; then
    default_dir=$legacy_dir
fi
run_dir=${RUBERT_RUN_DIR:-$default_dir}
python_bin=${RUBERT_PYTHON:-.venv-rubert/bin/python}
batch_size=${RUBERT_BATCH_SIZE:-$default_batch_size}
max_length=${RUBERT_MAX_LENGTH:-$default_max_length}
device=${RUBERT_DEVICE:-cuda}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-4}}
export RUBERT_STARTUP_TIMEOUT=${RUBERT_STARTUP_TIMEOUT:-600}

if ! command -v "$python_bin" >/dev/null 2>&1; then
    printf 'Интерпретатор Python недоступен: %s (каталог %s)\n' "$python_bin" "$PWD" >&2
    exit 2
fi
printf '[RuBERT] job=%s host=%s stage=%s model=%s device=%s python=%s cwd=%s output=%s\n' \
    "${SLURM_JOB_ID:-local}" "${HOSTNAME:-unknown}" "$stage" "$model" "$device" "$python_bin" "$PWD" "$run_dir" >&2
trap 'status=$?; printf "[RuBERT] Этап %s завершён с кодом %d\n" "$stage" "$status" >&2' EXIT

require_input() {
    if [[ ! -f "$1" || ! -r "$1" ]]; then
        printf 'Входной CSV недоступен: %s\n' "$1" >&2
        exit 2
    fi
}

resolve_backbone() {
    backbone=${RUBERT_BACKBONE:-DeepPavlov/rubert-base-cased-conversational}
    if [[ "$model" != rubert-candidate && -z "${RUBERT_BACKBONE:-}" ]]; then
        backbone="$PWD/artifacts/pretrained-rubert"
        export HF_HUB_OFFLINE=1
    fi
    if [[ "$backbone" == /* || "$backbone" == ./* || "$backbone" == ../* || -d "$backbone" ]]; then
        if [[ ! -r "$backbone/config.json" ]]; then
            printf 'В каталоге базовой модели не найден config.json: %s\n' "$backbone" >&2
            exit 2
        fi
        if [[ ! -r "$backbone/model.safetensors" && ! -r "$backbone/pytorch_model.bin" &&
              ! -r "$backbone/model.safetensors.index.json" && ! -r "$backbone/pytorch_model.bin.index.json" ]]; then
            printf 'В каталоге базовой модели не найдены веса RuBERT: %s\n' "$backbone" >&2
            exit 2
        fi
        export HF_HUB_OFFLINE=1
    fi
    printf '[RuBERT] Базовая модель %s, HF_HUB_OFFLINE=%s\n' "$backbone" "${HF_HUB_OFFLINE:-0}" >&2
}

write_report() (
    name=$1
    shift
    report=$(mktemp "$run_dir/.$name.XXXXXX")
    trap 'rm -f -- "$report"' EXIT
    "$python_bin" -u -X faulthandler -m src "$@" --model "$model" \
        --model-path "$run_dir/train" --input data/val.csv \
        --device "$device" --batch-size "$batch_size" | tee "$report"
    mv -f -- "$report" "$run_dir/$name.txt"
)

case "$stage" in
    check)
        resolve_backbone
        check_options=()
        if [[ "$model" == rubert-span || "$model" == rubert-verifier ]]; then
            check_options+=(--batch-size "$batch_size")
        fi
        "$python_bin" -u -X faulthandler -m src check-rubert "${training_options[@]}" \
            --backbone "$backbone" --max-length "$max_length" --device "$device" "${check_options[@]}"
        ;;
    benchmark)
        require_input data/train.csv
        require_input data/val.csv
        resolve_backbone
        if [[ "$model" == rubert-verifier && -n "${RUBERT_TRAIN_PROPOSALS:-}" ]]; then
            require_input "$RUBERT_TRAIN_PROPOSALS"
            training_options+=(--train-proposals "$RUBERT_TRAIN_PROPOSALS")
        fi
        "$python_bin" -u -X faulthandler -m src train-rubert "${training_options[@]}" \
            --input data/train.csv --output "$run_dir/train" --backbone "$backbone" \
            --folds "${RUBERT_FOLDS:-5}" --epochs "${RUBERT_EPOCHS:-3}" \
            --max-length "$max_length" --device "$device" --batch-size "$batch_size"
        write_report val_metrics evaluate
        ;;
    evaluate)
        require_input data/val.csv
        write_report val_metrics evaluate
        ;;
    compare)
        require_input data/val.csv
        write_report compare_metrics compare-rubert --folds "${RUBERT_FOLDS:-5}"
        ;;
    submission)
        require_input data/train.csv
        require_input data/val.csv
        require_input data/test.csv
        "$python_bin" -u -X faulthandler -m src train-rubert --model "$model" \
            --input data/train.csv --input data/val.csv --warm-start "$run_dir/train" \
            --output "$run_dir/train_val" --epochs 1 --learning-rate 5e-6 \
            --device "$device" --batch-size "$batch_size"
        "$python_bin" -u -X faulthandler -m src predict --model "$model" \
            --model-path "$run_dir/train_val" --input data/test.csv \
            --output "$run_dir/answer.csv" --device "$device" --batch-size "$batch_size"
        ;;
    *)
        printf 'Использование: %s [check|benchmark|evaluate|compare|submission]\n' "$0" >&2
        exit 2
        ;;
esac
