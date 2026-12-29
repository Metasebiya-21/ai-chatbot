#!/bin/bash
# Run the assistant with Gemma on this computer, on the CPU only. Nothing a customer writes leaves it.
#
#   bash run.sh                 the first time it finds gemma-pack.zip in Downloads, then downloads 2.3 GB
#   bash run.sh path/to/zip     when the pack is somewhere else, or to put in a newer one
#
# Everything it adds goes into private/ and .venv/ in this folder. Git ignores both.
set -euo pipefail
given="${1:-}"; case "$given" in ""|/*) ;; *) given="$PWD/$given" ;; esac
cd "$(dirname "$0")"
P="$PWD/private"
stop() { echo; echo "Stopped: $1" >&2; exit 1; }

# ---------- the private files, wherever the download put them ----------
complete() { [ -f "$1/model.json" ] && [ -f "$1/model-start.bin" ] && [ -f "$1/advice.py" ] && [ -f "$1/documents.json" ] && [ -f "$1/app/brain/checkpoint-1000.gguf" ]; }
pack_in() {  # prints the folder inside $1 that holds the whole pack
  find "$1" -name model.json -not -path '*/__MACOSX/*' 2>/dev/null | while IFS= read -r f; do
    if complete "$(dirname "$f")"; then dirname "$f"; break; fi
  done || true
}
take() {  # copies the pack from a zip or a folder into private/, also when it is a zip in a zip
  local in="$P/incoming" from="$1" found inner n
  rm -rf "$in"; mkdir -p "$in"
  if [ -f "$from" ]; then
    unzip -qo "$from" -d "$in/0" || stop "$from could not be unpacked. It is $(wc -c < "$from" | tr -d ' ') bytes and should be about 126 million. Download it again, or allow Terminal to open the Downloads folder if macOS asks."
    from="$in/0"
  fi
  for n in 1 2 3; do
    found=$(pack_in "$from"); [ -z "$found" ] || break
    inner=$(find "$from" -type f -name '*gemma-pack*.zip' -not -path '*/__MACOSX/*' -not -name '._*' 2>/dev/null | head -1 || true)
    [ -n "$inner" ] || break
    unzip -qo "$inner" -d "$in/$n" || stop "$inner could not be unpacked. Download gemma-pack.zip again."
    from="$in/$n"
  done
  if [ -z "$found" ]; then
    echo; echo "What is in $1:"; (cd "$from" && find . -maxdepth 4 -not -path '*/__MACOSX*' | head -30) || true
    rm -rf "$in"; stop "$1 does not hold all the files of the pack. The list above is what it does hold. Please send it to us."
  fi
  cp -R "$found"/. "$P"/; rm -rf "$in"
  echo "Private files copied from $1"
}

if [ -n "$given" ] && { [ -e "$given" ] || ! complete "$P"; }; then
  [ -e "$given" ] || stop "there is no file at $given. These are in Downloads: $(ls "$HOME/Downloads" 2>&1 | grep -i gemma | tr '\n' ' ' || true)"
  take "$given"
elif ! complete "$P"; then  # no path given: use the newest gemma-pack in Downloads
  newest=$(ls -td "$HOME"/Downloads/*gemma-pack* 2>/dev/null | head -1 || true)
  [ -n "$newest" ] || stop "the private files are not here yet, and there is no gemma-pack in Downloads. Download gemma-pack.zip, then run: bash run.sh"
  take "$newest"
fi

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
echo "Starting Gemma. This can take a minute or two the first time."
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
