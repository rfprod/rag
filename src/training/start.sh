#!/bin/bash
set -euo pipefail

# Launch LoRA SFT training for the RAG model.
# Expects data in .data/ and writes checkpoints to .models/.

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'
NC_BOLD='\033[1m'

if [[ -z "${VIRTUAL_ENV:-}" ]]; then
  echo -e "${RED}[err]${NC} activate a ${NC_BOLD}Python virtual environment${NC} before running this script." >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$PROJECT_ROOT"

print_help() {
  local SCRIPT_NAME
  SCRIPT_NAME="$(basename "$0")"

  echo -e "\n${NC_BOLD}NAME${NC} \n\
    ${SCRIPT_NAME} - Run LoRA supervised fine-tuning on the RAG dataset. \n"

  echo -e "${NC_BOLD}SYNOPSIS${NC} \n\
    ./${SCRIPT_NAME} [${YELLOW}-h${NC} | ${YELLOW}--help${NC}] [${YELLOW}--trace${NC}] [${YELLOW}ENV_VAR${NC}=<value> ...] \n"

  echo -e "${NC_BOLD}DESCRIPTION${NC} \n\
    Checks the virtual environment, the training dependencies, and the \n\
    dataset files, then runs src/training/low_rank_adaptation.py as a module. \n\
    Checkpoints and the final adapter go to .models/<RUN_NAME>/. \n"

  echo -e "${NC_BOLD}OPTIONS${NC} \n\
    ${YELLOW}-h${NC}, ${YELLOW}--help${NC} \n\
        Show this help message and exit. \n\
    ${YELLOW}--trace${NC} \n\
        Start a local MLflow server at http://127.0.0.1:5000 and log the run to it. \n\
        Without this flag, MLflow uses its default local store. \n"

  echo -e "${NC_BOLD}ENVIRONMENT VARIABLES${NC} \n\
    ${YELLOW}BASE_MODEL${NC} (default: Qwen/Qwen3-1.7B) \n\
        Hugging Face model ID to fine-tune. Use Qwen/Qwen3-0.6B to test the pipeline. \n\
    ${YELLOW}EPOCHS${NC} (default: 2) \n\
    ${YELLOW}LEARNING_RATE${NC} (default: 2e-4) \n\
    ${YELLOW}MAX_LENGTH${NC} (default: 2048) \n\
        Maximum tokens per example. Longer examples are truncated. \n\
    ${YELLOW}RUN_NAME${NC} (default: qwen3-rag-<timestamp>) \n\
        Name for the run and its output folder under .models/. \n\
    ${YELLOW}MLFLOW_EXPERIMENT_NAME${NC} (default: rag-sft) \n\
    ${YELLOW}OMP_NUM_THREADS${NC} (default: number of logical CPUs) \n"

  echo -e "${NC_BOLD}FILES${NC} \n\
    ${YELLOW}.data/final/eval.jsonl${NC}, ${YELLOW}.data/final/test.jsonl${NC}, ${YELLOW}.data/finaltrain.jsonl${NC} \n\
        Training and evaluation datasets. Both must be non-empty. \n\
    .models/<RUN_NAME>/ \n\
        Output directory for checkpoints and logs. \n"

  echo -e "${NC_BOLD}PREREQUISITES${NC} \n\
    - Python virtual environment with requirements-train.txt installed \n\
    - mlflow available on PATH (only if using --trace) \n"

  echo -e "${NC_BOLD}EXAMPLES${NC} \n\
    Train with defaults: \n\
        ./${SCRIPT_NAME} \n\
    Quick pipeline test on the smaller model, logged to MLflow: \n\
        ${YELLOW}BASE_MODEL${NC}=Qwen/Qwen3-0.6B ${YELLOW}EPOCHS${NC}=1 ./${SCRIPT_NAME} --trace \n\
    Named run with a different learning rate: \n\
        ${YELLOW}RUN_NAME${NC}=exp-lr1e4 ${YELLOW}LEARNING_RATE${NC}=1e-4 ./${SCRIPT_NAME} \n"

  echo -e "${NC_BOLD}EXIT STATUS${NC} \n\
    0 on success, 1 on error (missing environment, dependencies, or data). \n"
}

ENABLE_TRACING=0
for arg in "$@"; do
  case "$arg" in
    -h|--help)
      print_help
      exit 0
      ;;
    --trace)
      ENABLE_TRACING=1
      ;;
    *)
      echo -e "${RED}[err]${NC} unknown option: ${NC_BOLD}$arg${NC}" >&2
      echo -e "Run with ${YELLOW}--help${NC} to see the available options." >&2
      exit 1
      ;;
  esac
done

cleanup() {
  echo -e "${YELLOW}[i]${NC} ${NC_BOLD}Cleanup${NC} initiated..."
  if [[ -n "${MLFLOW_PID:-}" ]]; then
    echo -e "${YELLOW}[i]${NC} ${NC_BOLD}MLflow${NC} cleanup..."
    kill "$MLFLOW_PID" 2>/dev/null || true
    wait "$MLFLOW_PID" 2>/dev/null || true
  fi
  echo -e "${GREEN}[ok]${NC} Done."
}
trap cleanup EXIT

prepare_huggingface() {
  local HF_REVISION
  HF_REVISION="${HF_REVISION:-main}" # replace `main` with a commit hash for reproducible runs

  declare HF_MODELS=("Qwen/Qwen3-0.6B")

  if command -v hf >/dev/null 2>&1; then
    echo -e "${GREEN}[ok]${NC} ${NC_BOLD}Hugging Face CLI${NC} is already installed, skipping installation."
  else
    if ! command -v uv >/dev/null 2>&1; then
      echo -e "${RED}[err]${NC} ${NC_BOLD}uv${NC} is not installed. Install it or install the Hugging Face CLI manually." >&2
      exit 1
    fi
    echo -e "${YELLOW}[i]${NC} ${NC_BOLD}Hugging Face CLI${NC} not found. Installing with uv..."
    uv tool install huggingface_hub
    if ! command -v hf >/dev/null 2>&1; then
      echo -e "${RED}[err]${NC} ${NC_BOLD}hf${NC} is not on PATH. Run ${NC_BOLD}uv tool update-shell${NC} and open a new shell." >&2
      exit 1
    fi
  fi

  for MODEL in "${HF_MODELS[@]}"; do
    echo -e "${YELLOW}[i]${NC} Ensuring model ${NC_BOLD}$MODEL${NC} (revision ${HF_REVISION}) is downloaded..."
    hf download "$MODEL" --revision "$HF_REVISION"
  done

  echo -e "${GREEN}[ok]${NC} Hugging Face models are ready."
}

prepare_huggingface


check_dependencies() {
  if ! python3 -c "import torch, transformers, datasets, peft, trl, accelerate" >/dev/null 2>&1; then
    echo -e "${RED}[err]${NC} training dependencies are missing. Run: ${NC_BOLD}pip install -r requirements-train.txt${NC}" >&2
    exit 1
  fi
  echo -e "${GREEN}[ok]${NC} Training dependencies are installed."
}

check_dependencies

check_datasets() {
  for f in .data/final/eval.jsonl .data/final/test.jsonl .data/final/train.jsonl; do
    if [[ ! -s "$f" ]]; then
      echo -e "${RED}[err]${NC} dataset ${NC_BOLD}$f${NC} is missing or empty." >&2
      exit 1
    fi
    echo -e "${GREEN}[ok]${NC} Found ${NC_BOLD}$f${NC} ($(wc -l < "$f" | tr -d ' ') rows)."
  done
}

check_datasets

start_mlflow() {
  local MLFLOW_HOST
  MLFLOW_HOST=127.0.0.1

  local MLFLOW_PORT
  MLFLOW_PORT=5000

  if ! command -v mlflow >/dev/null 2>&1; then
    echo -e "${RED}[err]${NC} ${NC_BOLD}mlflow${NC} is not on PATH." >&2
    exit 1
  fi

  echo -e "${YELLOW}[i]${NC} Starting ${NC_BOLD}MLflow${NC} server..."
  mkdir -p "$HOME/mlflow_artifacts"
  echo "$HOME"
  mlflow server \
    --backend-store-uri sqlite:///"$HOME"/mlflow_artifacts/mlflow.db \
    --default-artifact-root "$HOME"/mlflow_artifacts \
    --host "${MLFLOW_HOST}" \
    --port "${MLFLOW_PORT}" >/dev/null 2>&1 &
  MLFLOW_PID=$!

  local MLFLOW_WAIT
  MLFLOW_WAIT=0

  until curl -s -o /dev/null -w "%{http_code}" "http://${MLFLOW_HOST}:${MLFLOW_PORT}/health" | grep -q "200"; do
    sleep 1
    MLFLOW_WAIT=$((MLFLOW_WAIT + 1))
    if (( MLFLOW_WAIT >= 60 )); then
      echo -e "${RED}[err]${NC} ${NC_BOLD}MLflow${NC} did not start within 60 seconds." >&2
      exit 1
    fi
  done

  export MLFLOW_TRACKING_URI="http://${MLFLOW_HOST}:${MLFLOW_PORT}"
  echo -e "${GREEN}[ok]${NC} ${NC_BOLD}MLflow${NC} is running at ${MLFLOW_TRACKING_URI}"
}

if [[ "$ENABLE_TRACING" == "1" ]]; then
  start_mlflow
fi

export BASE_MODEL="${BASE_MODEL:-Qwen/Qwen3-0.6B}"
export EPOCHS="${EPOCHS:-2}"
export LEARNING_RATE="${LEARNING_RATE:-2e-4}"
export MAX_LENGTH="${MAX_LENGTH:-2048}"
export RUN_NAME="${RUN_NAME:-qwen3-rag-$(date +%Y%m%d-%H%M%S)}"
export MLFLOW_EXPERIMENT_NAME="${MLFLOW_EXPERIMENT_NAME:-rag-sft}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-$(getconf _NPROCESSORS_ONLN)}"
export TOKENIZERS_PARALLELISM=false
export ENABLE_TRACING="$ENABLE_TRACING"

echo -e "${YELLOW}[i]${NC} Training ${NC_BOLD}${BASE_MODEL}${NC} on ${OMP_NUM_THREADS} threads with parameters:\n\
  ${NC_BOLD}EPOCHS=${NC}${EPOCHS} \n\
  ${NC_BOLD}LEARNING_RATE=${NC}${LEARNING_RATE} \n\
  ${NC_BOLD}MAX_LENGTH=${NC}${MAX_LENGTH} \n\
  ${NC_BOLD}MAX_LENGTH=${NC}${MAX_LENGTH} \n\
  ${NC_BOLD}RUN_NAME=${NC}${RUN_NAME} \n\
  ${NC_BOLD}MLFLOW_EXPERIMENT_NAME=${NC}${MLFLOW_EXPERIMENT_NAME} \n\
  ${NC_BOLD}TOKENIZERS_PARALLELISM=${NC}${TOKENIZERS_PARALLELISM} \n"

python3 -m src.training.low_rank_adaptation

python3 -m src.training.merge
