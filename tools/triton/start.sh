#!/usr/bin/env bash

source tools/utils/config.sh

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'
NC_BOLD='\033[1m'

if command -v docker >/dev/null 2>&1; then
  echo -e "${GREEN}[ok]${NC} ${NC_BOLD}Docker${NC} is installed."
else
  echo -e "${RED}[err]${NC} ${NC_BOLD}Docker${NC} is not installed. It is required to start the ${NC_BOLD}Triton${NC} server."
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$PROJECT_ROOT"

MODELS_DIR="${PROJECT_ROOT}/.models"

if [[ ! -d "$MODELS_DIR" ]]; then
  echo -e "${RED}[err]${NC} directory not found: $MODELS_DIR" >&2
  exit 1
fi

# Collect immediate child directories (names only)
shopt -s nullglob
choices=()
for dir in "$MODELS_DIR"/*/; do
  choices+=("$(basename "$dir")")
done
shopt -u nullglob

if (( ${#choices[@]} == 0 )); then
  echo -e "${RED}[err]${NC} No model directories found in $MODELS_DIR" >&2
  exit 1
fi

# Prompt the user to choose one
echo -e "${NC_BOLD}\nAvailable models${NC}:"
PS3="Choose a model number: "
select MODEL in "${choices[@]}"; do
  if [[ -n "$MODEL" ]]; then
    break
  fi
  echo -e "${RED}[err]${NC} Invalid selection, please enter a number from the list."
done

SELECTED_PATH="$MODELS_DIR/$MODEL"
echo -e "${YELLOW}[i]${NC} Selected: ${NC_BOLD}$MODEL${NC} ($SELECTED_PATH)"

docker run --rm -p8000:8000 -p8001:8001 -p8002:8002 \
  -v "$PROJECT_ROOT"/.triton-repo:/models \
  -v "$PROJECT_ROOT"/.models/"$MODEL"/qwen3-skills-0.6b-merged:/weights/qwen3-skills-0.6b-merged:ro \
  rfprod/rag:tritonserver-cpu-development-latest \
  tritonserver --model-repository=/models
