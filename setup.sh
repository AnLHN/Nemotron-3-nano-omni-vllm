#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SERVICE_NAME="${SERVICE_NAME:-vllm-nemotron}"

cd "$SCRIPT_DIR"

DOCKER_CMD=(docker)
if ! docker info >/dev/null 2>&1; then
  if command -v sudo >/dev/null 2>&1 && sudo docker info >/dev/null 2>&1; then
    DOCKER_CMD=(sudo docker)
    echo "Docker needs elevated access for this user; using sudo docker."
  else
    echo "Cannot access the Docker daemon."
    echo "Fix one of these, then run ./setup.sh again:"
    echo "  sudo usermod -aG docker $USER && newgrp docker"
    echo "  or run: sudo ./setup.sh"
    exit 1
  fi
fi

if ! "${DOCKER_CMD[@]}" compose version >/dev/null 2>&1; then
  echo "Docker Compose v2 is not available for: ${DOCKER_CMD[*]} compose"
  exit 1
fi

if [ ! -f .env ]; then
  cp .env.example .env
  echo "Created .env from .env.example"
  echo "Edit .env to set HF_TOKEN and VLLM_API_KEY if needed."
fi

set -a
source .env
set +a

mkdir -p media

echo "Starting $SERVICE_NAME ..."
"${DOCKER_CMD[@]}" compose up -d "$SERVICE_NAME"

echo
echo "OpenClaw OpenAI provider:"
echo "  Base URL: http://localhost:${VLLM_PORT:-8000}/v1"
echo "  API key:  $(grep -E '^VLLM_API_KEY=' .env | cut -d= -f2- || true)"
echo "  Model:    $(grep -E '^SERVED_MODEL_NAME=' .env | cut -d= -f2- || true)"
echo

DOCKER_PREFIX="${DOCKER_CMD[*]}"
LOG_CMD="cd '$SCRIPT_DIR' && $DOCKER_PREFIX compose logs -f '$SERVICE_NAME'; exec bash"

open_log_terminal() {
  if [ -z "${DISPLAY:-}" ] && [ -z "${WAYLAND_DISPLAY:-}" ]; then
    return 1
  fi

  if command -v gnome-terminal >/dev/null 2>&1; then
    if gnome-terminal -- bash -lc "$LOG_CMD" >/dev/null 2>&1; then
      return 0
    fi
  fi

  if command -v konsole >/dev/null 2>&1; then
    if konsole --workdir "$SCRIPT_DIR" -e bash -lc "$LOG_CMD" >/dev/null 2>&1; then
      return 0
    fi
  fi

  if command -v xfce4-terminal >/dev/null 2>&1; then
    if xfce4-terminal --working-directory="$SCRIPT_DIR" --command="bash -lc \"$LOG_CMD\"" >/dev/null 2>&1; then
      return 0
    fi
  fi

  if command -v mate-terminal >/dev/null 2>&1; then
    if mate-terminal --working-directory="$SCRIPT_DIR" -- bash -lc "$LOG_CMD" >/dev/null 2>&1; then
      return 0
    fi
  fi

  if command -v kitty >/dev/null 2>&1; then
    if kitty --directory "$SCRIPT_DIR" bash -lc "$LOG_CMD" >/dev/null 2>&1; then
      return 0
    fi
  fi

  if command -v alacritty >/dev/null 2>&1; then
    if alacritty --working-directory "$SCRIPT_DIR" -e bash -lc "$LOG_CMD" >/dev/null 2>&1; then
      return 0
    fi
  fi

  if command -v xterm >/dev/null 2>&1; then
    if xterm -e bash -lc "$LOG_CMD" >/dev/null 2>&1; then
      return 0
    fi
  fi

  return 1
}

if open_log_terminal; then
  echo "Opened log terminal for $SERVICE_NAME."
else
  echo "Could not find a supported terminal emulator; showing logs here."
  "${DOCKER_CMD[@]}" compose logs -f "$SERVICE_NAME"
fi
