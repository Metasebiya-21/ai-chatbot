#!/bin/bash
# Run the assistant with Gemma on this computer, on the CPU only. Nothing a customer writes leaves it.
#
#   bash run.sh ~/Downloads/gemma-pack.zip    the first time: unpacks the private files, then downloads 2.3 GB
#   bash run.sh                               every time after that
#
# Everything it adds goes into private/ and .venv/ in this folder. Git ignores both.
set -euo pipefail
cd "$(dirname "$0")"
P="$PWD/private"
stop() { echo; echo "Stopped: $1" >&2; exit 1; }

if [ $# -gt 0 ]; then
  if [ -d "$1" ]; then mkdir -p "$P" && cp -R "$1"/. "$P"/   # Safari unpacks a zip by itself
  elif [ -f "$1" ]; then mkdir -p "$P" && unzip -qo "$1" -d "$P"
  else stop "there is no file at $1"; fi
  # Either way the files may sit one folder down.
  if [ ! -f "$P/model.json" ] && [ -f "$P/gemma-pack/model.json" ]; then cp -R "$P/gemma-pack"/. "$P"/; rm -r "$P/gemma-pack"; fi
fi
[ -f "$P/model.json" ] || stop "the private files are missing. Run: bash run.sh ~/Downloads/gemma-pack.zip"

# ---------- is this computer able to run it? ----------
if [ "$(uname -s)" = Darwin ]; then
  version=$(sw_vers -productVersion); major=${version%%.*}; rest=${version#*.}; minor=${rest%%.*}
  if [ "$major" -lt 13 ] || { [ "$major" -eq 13 ] && [ "$minor" -lt 3 ]; }; then stop "this needs macOS 13.3 or newer. This Mac has $version."; fi
  memory=$(( $(sysctl -n hw.memsize) / 1048576 ))
  page=$(sysctl -n hw.pagesize)
  free=$(vm_stat | awk -v p="$page" '/Pages (free|inactive|speculative|purgeable)/ {gsub(/\./, "", $NF); n += $NF} END {printf "%d", n * p / 1048576}')
else
  memory=$(awk '/MemTotal/ {printf "%d", $2 / 1024}' /proc/meminfo); free=$(awk '/MemAvailable/ {printf "%d", $2 / 1024}' /proc/meminfo)
fi
disk=$(df -Pk . | awk 'NR == 2 {printf "%d", $4 / 1024}')
echo "Memory: $((memory / 1024)) GB, about $((free / 1024)) GB free. Disk: $((disk / 1024)) GB free."
[ "$memory" -ge 7500 ] || stop "Gemma needs a computer with at least 8 GB of memory."
if [ "$free" -lt 5000 ]; then echo "Memory is short: Gemma uses about 5.5 GB. Close other apps and browser tabs, or replies will be slow."; fi
if [ ! -f "$P/app/brain/gemma-amharic.gguf" ] && [ "$disk" -lt 4000 ]; then stop "4 GB of free disk space is needed. Free some space and run this again."; fi

# ---------- programs and model ----------
export PATH="$P/bin:$PATH"
if ! command -v uv >/dev/null; then
  echo "Getting uv, which installs Python and the few packages needed"
  curl -LsSf https://github.com/astral-sh/uv/releases/latest/download/uv-installer.sh | env UV_UNMANAGED_INSTALL="$P/bin" sh >/dev/null
fi
[ -d .venv ] || uv venv -q --python 3.12
[ -x .venv/bin/uvicorn ] || uv pip install -q -e .
.venv/bin/python scripts/get_gemma.py "$P"

server=$(find "$P/llama" -name llama-server -type f | head -1)
mkdir -p "$P/bin"
# --device none: CPU only. --cache-ram: by default llama.cpp may keep up to 8 GB of old prompts.
printf '#!/bin/sh\nexport LD_LIBRARY_PATH="%s"\nexec "%s" "$@" --device none --cache-ram 512\n' "$(dirname "$server")" "$server" > "$P/bin/llama-server"
chmod +x "$P/bin/llama-server"
"$P/bin/llama-server" --version >/dev/null 2>&1 || stop "llama.cpp does not start on this computer. Please send the output of: $P/bin/llama-server --version"

# ---------- start ----------
busy() { .venv/bin/python -c "import socket, sys; s = socket.socket(); sys.exit(s.connect_ex(('127.0.0.1', $1)) != 0)"; }
if busy 8766; then stop "Gemma is already running, so the assistant is probably open in another window. Close that one first."; fi
port=8000; while busy "$port"; do port=$((port + 1)); done
export ASSISTANT_GEMMA_DIR="$P/app" ASSISTANT_ADVICE_FILE="$P/advice.py" ASSISTANT_DOCUMENTS="$P/documents.json"
echo "Starting Gemma. This can take a minute."
(
  for _ in $(seq 300); do
    if curl -s --noproxy '*' -o /dev/null "http://localhost:$port/api/demo"; then
      echo; echo "Ready: http://localhost:$port    To stop it, press Control and C in this window."
      echo "The first question is slow, because Gemma first reads the list of answers."
      if [ "$(uname -s)" = Darwin ]; then open "http://localhost:$port"; fi
      break
    fi
    sleep 1
  done
) &
exec .venv/bin/uvicorn bank_assistant.api.app:app --port "$port" --log-level warning
