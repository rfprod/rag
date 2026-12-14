#!/bin/bash

source tools/utils/print-utils.sh ''

source tools/utils/colors.sh

source tools/utils/config.sh

##
# Container registry base path.
##
CONTAINER_REGISTRY=rfprod/rag

##
# Supported images.
# Associative array mapping: <app name | docker file name> - <docker image name>
##
declare -A IMAGES=(
  ["api-development"]="$CONTAINER_REGISTRY"":api-development-latest"
  ["api-production"]="$CONTAINER_REGISTRY"":api-production-latest"
)

declare -A PORT_MAPPING=(
  ["default"]="8000:8000"
)

DOCKER_NETWORK_NAME=app-rag-net

##
# Reports usage.
##
print_help() {
  print_info_title "<< ${0} usage >>"
  print_usage_tip "bash tools/shell/run.sh ?" "print help"
  print_usage_tip "bash tools/shell/run.sh APPLICATION" "run APPLICATION docker container"
  print_usage_tip "bash tools/shell/run.sh APPLICATION debug" "run APPLICATION docker container in debug mode"
  print_gap

  print_info_message "Supported applications"
  print_gap

  for SUPPORTED_IMAGE_KEY in "${!IMAGES[@]}"; do
    print_value "${SUPPORTED_IMAGE_KEY}"
  done
  print_gap
}

prepare_qdrant_image() {
  local IMAGE
  IMAGE="${QDRANT_IMAGE:-qdrant/qdrant}"

  local FORCE_PULL
  FORCE_PULL="${FORCE_PULL_QDRANT:-0}"

  if ! command -v docker >/dev/null 2>&1; then
    echo -e "${RED}[err]${NC} docker is not installed or not on ${NC_BOLD}PATH${NC}." >&2
    exit 1
  fi

  if ! docker info >/dev/null 2>&1; then
    echo -e "${RED}[err]${NC} cannot reach the ${NC_BOLD}Docker${NC} daemon. Is it running?" >&2
    exit 1
  fi

  if [[ "$FORCE_PULL" == "1" ]]; then
    echo -e "${YELLOW}[i]${NC} ${NC_BOLD}FORCE_PULL=1${NC} set, pulling '$IMAGE'..."
    docker pull "$IMAGE"
  elif docker image inspect "$IMAGE" >/dev/null 2>&1; then
    echo -e "${GREEN}[ok]${NC} Image '$IMAGE' already exists locally. Skipping pull."
  else
    echo -e "${YELLOW}[i]${NC} Image '$IMAGE' not found locally. Pulling..."
    docker pull "$IMAGE"
  fi
}

run_qdrant() {
  if docker ps | grep -q qdrant; then
    echo -e "${GREEN}[ok]${NC} ${NC_BOLD}Qdrant${NC} is already running. Skipping docker run."
  else
    echo -e "${YELLOW}[i]${NC} Starting ${NC_BOLD}Qdrant${NC} container..."

    if [ -f .env ]; then
      # shellcheck source=/dev/null
      source .env
    else
      echo -e "${YELLOW}[warn]${NC} ${NC_BOLD}.env${NC} file not found."
    fi

    if [ -z "${QDRANT_API_KEY:-}" ]; then
      echo -e "${RED}[err]${NC} ${NC_BOLD}QDRANT_API_KEY${NC} not found in .env and is not set globally."
      exit 1
    fi

    if [ -z "${QDRANT_API_KEY_READ_ONLY:-}" ]; then
      echo -e "${RED}[err]${NC} ${NC_BOLD}QDRANT_API_KEY_READ_ONLY${NC} not found in .env and is not set globally."
      exit 1
    fi

    local DATA_DIR
    DATA_DIR="$HOME/qdrant"
    mkdir -p "$DATA_DIR"

    # Run Qdrant container
    # This starts Qdrant on port 6333 with persistent storage in /var/lib/qdrant/storage
    # API key authentication documentation: https://github.com/hdt12a1/qdrant-tutorial/blob/main/api_key_authentication.md
    echo -e "${YELLOW}[i]${NC} creating docker network: $DOCKER_NETWORK_NAME"
    docker network create "$DOCKER_NETWORK_NAME"

    docker run -d \
      --name qdrant-rag-app \
      --restart always \
      --network app-rag-net \
      -p 6333:6333 \
      -p 6334:6334 \
      -v "$DATA_DIR:/qdrant/storage" \
      -e QDRANT_API_KEY="$QDRANT_API_KEY" \
      -e QDRANT_API_KEY_READ_ONLY="$QDRANT_API_KEY_READ_ONLY" \
      qdrant/qdrant:latest

    echo -e "${YELLOW}[i]${NC} ${NC_BOLD}Qdrant${NC} is running with data dir $DATA_DIR. Waiting for Qdrant..."

    echo -e "${YELLOW}[i]${NC} ${NC_BOLD}Qdrant${NC} dashboard is available on ${NC_BOLD}http://localhost:6333/dashboard${NC}"
  fi
}

##
# Runs a container image.
##
run_container() {
  print_info_title "<< Run Docker container image: $1 >>"
  print_gap

  local APP_NAME
  APP_NAME=$1

  local IMAGE_NAME
  IMAGE_NAME=${IMAGES[$APP_NAME]}

  local PORTS_MAP
  PORTS_MAP=${PORT_MAPPING[$APP_NAME]:-"8000:8000"}

  if [ -z "$IMAGE_NAME" ]; then
    print_error_title "Application is not supported"
    print_name_and_value "application key" "$APP_NAME"
    print_gap

    print_help
    exit 1
  fi

  print_success_title "Application $APP_NAME is supported, proceeding"
  print_gap

  echo -e "${YELLOW}[i]${NC} image name: $IMAGE_NAME"

  QDRANT_URL="http://qdrant-rag-app:6333"

  if [ "$2" = "debug" ]; then
    docker run --rm --network "$DOCKER_NETWORK_NAME" -e QDRANT_URL="${QDRANT_URL}" -e QDRANT_API_KEY="${QDRANT_API_KEY}" -e QDRANT_API_KEY_READ_ONLY="${QDRANT_API_KEY_READ_ONLY}" --name "$APP_NAME" -it -p 127.0.0.1:"$PORTS_MAP" "$IMAGE_NAME" /bin/sh
  else
    docker run --rm --network "$DOCKER_NETWORK_NAME" -e QDRANT_URL="${QDRANT_URL}" -e QDRANT_API_KEY="${QDRANT_API_KEY}" -e QDRANT_API_KEY_READ_ONLY="${QDRANT_API_KEY_READ_ONLY}" --name "$APP_NAME" -it -p 127.0.0.1:"$PORTS_MAP" "$IMAGE_NAME"
  fi
}

cleanup() {
  echo -e "${YELLOW}[i]${NC} ${NC_BOLD}Cleanup${NC} initiated..."

  echo -e "${YELLOW}[i]${NC} ${NC_BOLD}Qdrant${NC} docker container cleanup..."
  docker stop qdrant-rag-app >/dev/null 2>&1 || true
  docker rm qdrant-rag-app >/dev/null 2>&1 || true
  docker network rm "$DOCKER_NETWORK_NAME"

  echo -e "${GREEN}[ok]{$NC} Done."
}
trap cleanup EXIT

if [ "$1" = "?" ]; then
  print_help
elif [ 1 -gt $# ]; then
  print_help
  exit 1
else
  prepare_qdrant_image
  run_qdrant
  run_container "$1" "$2"
fi
