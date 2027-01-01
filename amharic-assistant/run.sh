#!/bin/bash
# Run the assistant on this computer, on the CPU only: Gemma, the Addis Scribe microphone and the Chatterbox voice.
# Nothing a customer writes or says leaves it.
#
#   bash run.sh                 the first time it finds gemma-pack.zip in Downloads, then downloads about 6.5 GB
#   bash run.sh path/to/zip     when the pack is somewhere else
#   ASSISTANT_UNDERSTAND=off bash run.sh     the earlier design with Gemma version 7, instead of the trained Gemma that understands each message first
#   ASSISTANT_GEMMA=6 bash run.sh            the earlier design with Gemma version 6
#
# A newer gemma-pack.zip in Downloads is put in by itself.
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
    unzip -qo "$from" -d "$in/0" || stop "$from could not be unpacked. It is $(wc -c < "$from" | tr -d ' ') bytes. Download it again, or allow Terminal to open the Downloads folder if macOS asks."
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
else
  newest=$(ls -td "$HOME"/Downloads/*gemma-pack* 2>/dev/null | head -1 || true)
  if [ -n "$newest" ] && [ "$newest" -nt "$P/model.json" ]; then take "$newest"; touch "$P/model.json" "$P/advice.py"; fi
fi

# The bank's answers as ready speech come with the pack, or in a small file of their own for those who have an older pack.
spoken=$(ls -td "$HOME"/Downloads/*answer-clips* 2>/dev/null | head -1 || true)
if [ -n "$spoken" ] && { [ ! -d "$P/clips" ] || [ "$spoken" -nt "$P/clips/index.json" ]; }; then
  rm -rf "$P/new-clips"; mkdir -p "$P/new-clips"
  if [ -f "$spoken" ]; then unzip -qo "$spoken" -d "$P/new-clips" || true; else cp -R "$spoken"/. "$P/new-clips"/ || true; fi
  index=$(find "$P/new-clips" -name index.json -not -path '*/__MACOSX/*' | head -1 || true)
  if [ -n "$index" ]; then
    rm -rf "$P/clips"; cp -R "$(dirname "$index")" "$P/clips"; touch "$P/clips/index.json"
    echo "Ready-made speech copied from $spoken"
  else
    echo "$spoken could not be used, so those answers are spoken more slowly. Download it again."
  fi
  rm -rf "$P/new-clips"
fi

# Newer money advice, bank answers and names, in a small file of their own as well.
newer=$(ls -td "$HOME"/Downloads/*advice-update* 2>/dev/null | head -1 || true)
if [ -n "$newer" ] && [ "$newer" -nt "$P/advice.py" ]; then
  rm -rf "$P/new-advice"; mkdir -p "$P/new-advice"
  if [ -f "$newer" ]; then unzip -qo "$newer" -d "$P/new-advice" || true; else cp -R "$newer"/. "$P/new-advice"/ || true; fi
  found=$(find "$P/new-advice" -name advice.py -not -path '*/__MACOSX/*' | head -1 || true)
  if [ -n "$found" ] && [ -f "$(dirname "$found")/advice-entries-draft.json" ] && [ -f "$(dirname "$found")/documents_grader.py" ]; then
    cp "$(dirname "$found")"/{advice-entries-draft.json,documents_grader.py,advice.py} "$P"/; touch "$P/advice.py"
    if [ -f "$(dirname "$found")/names.json" ]; then cp "$(dirname "$found")/names.json" "$P"/; fi
    if [ -f "$(dirname "$found")/documents.json" ]; then cp "$(dirname "$found")/documents.json" "$P"/; fi
    if [ -f "$(dirname "$found")/banks.json" ]; then cp "$(dirname "$found")/banks.json" "$P"/; fi
    echo "Answers and names updated from $newer"
  else
    echo "$newer could not be used, so answers and names stay as they were. Download it again."
  fi
  rm -rf "$P/new-advice"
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
if [ "$free" -lt 10000 ]; then echo "Memory is short: Gemma, the microphone and the voice together use about 10 GB. It still starts, but close other apps and browser tabs, or it will be slow."; fi
needed=1000
# The model file is there already only if it has the size that the pack asks for. An older one is made into the new one, beside it.
if [ ! -f "$P/app/brain/gemma-amharic.gguf" ] || ! grep -q "\"size\": $(wc -c < "$P/app/brain/gemma-amharic.gguf" | tr -d ' ')," "$P/model.json"; then needed=$((needed + 2500)); fi
[ -f "$P/voice-base/t3_mtl23ls_v3.safetensors" ] || needed=$((needed + 5000))
[ -f "$P/scribe/encoder.onnx.data" ] || needed=$((needed + 500))
for part in "$P/gemma.part" "$P"/scribe/*.part "$P"/voice/*/*.part "$P"/voice-base/*; do  # what has already arrived needs no more space
  if [ -f "$part" ]; then needed=$((needed - $(wc -c < "$part") / 1048576)); fi
done
[ "$needed" -ge 1000 ] || needed=1000
[ "$disk" -ge "$needed" ] || stop "$((needed / 1000)) GB of free disk space is needed. Free some space and run this again."

# ---------- programs and model ----------
export PATH="$P/bin:$PATH"
if ! command -v uv >/dev/null; then
  echo "Getting uv, which installs Python and the few packages needed"
  curl -LsSf https://github.com/astral-sh/uv/releases/latest/download/uv-installer.sh | env UV_UNMANAGED_INSTALL="$P/bin" sh >/dev/null
fi
[ -d .venv ] || uv venv -q --python 3.12
[ -x .venv/bin/uvicorn ] || uv pip install -q -e .
.venv/bin/python scripts/get_gemma.py "$P"

# The microphone and the voice are always on. What is not here yet is installed while the chat already runs.
late=""
export ASSISTANT_SCRIBE_DIR="$P/scribe"
if [ ! -f "$P/speech-ready" ] || ! .venv/bin/python -c 'import importlib.util as u, sys; sys.exit(not u.find_spec("sherpa_onnx"))'; then
  rm -f "$P/speech-ready" "$P/speech-packages"
  late="speech"; export ASSISTANT_SPEECH_READY="$P/speech-ready" ASSISTANT_SPEECH_STATUS="$P/speech-status"
fi
# The one computer the voice cannot run on is an Intel Mac: PyTorch, which it needs, stopped there.
if [ "$(uname -s)" = Darwin ] && [ "$(.venv/bin/python -c 'import platform; print(platform.machine())')" != arm64 ]; then
  echo "This Mac has an Intel processor, or Terminal runs in Intel mode. The voice needs an Apple chip, so replies are not read aloud here."
else
  export ASSISTANT_VOICE_DIR="$P/voice" ASSISTANT_VOICE_BASE_DIR="$P/voice-base" ASSISTANT_CLIPS="$P/clips"
  # The last file to arrive is here and the programs are too: installed by an earlier version of this script.
  if [ -f "$P/voice-base/t3_mtl23ls_v3.safetensors" ] && .venv/bin/python -c 'import importlib.util as u, sys; sys.exit(not all(u.find_spec(m) for m in ("chatterbox", "torch", "perth", "peft", "soundfile")))'; then touch "$P/voice-ready"; fi
  if [ ! -f "$P/voice-ready" ]; then
    late="$late voice"
    export ASSISTANT_VOICE_READY="$P/voice-ready" ASSISTANT_VOICE_STATUS="$P/voice-status"
  fi
  export HF_HUB_OFFLINE=1  # everything is here already, so the voice asks no outside service for anything
fi

# Optional: the small model that checks money advice (grader B). Without its folder Gemma does that check.
if [ -f "$P/nli/model.onnx" ] && [ -f "$P/nli/tokenizer.json" ]; then
  if .venv/bin/python -c 'import onnxruntime, tokenizers' 2>/dev/null || uv pip install -q -e ".[check]"; then export ASSISTANT_NLI_DIR="$P/nli"
  else echo "The packages for the advice check could not be installed, so Gemma does that check."; fi
fi

server=$(find "$P/llama" -name llama-server -type f | head -1)
mkdir -p "$P/bin"
# --swa-full: Gemma keeps all it has read, so shared instructions are not read again for each message (5.3 -> 3.2 s a reply).
# --device none: CPU only. --cache-ram: by default llama.cpp may keep up to 8 GB of old prompts.
# With 512 MB the list of advice topics was thrown out after a few messages, and reading it again took 15 seconds.
# -np 2: the second slot holds the whole knowledge base and nothing else (oracle.py). --slot-save-path: read once, then loaded at each start.
mkdir -p "$P/kept"
ls -t "$P/kept" | tail -n +3 | while read -r old; do rm -f "$P/kept/$old"; done  # of earlier versions, 190 MB each
# The trained Gemma is a second small add-on to the same model file. It is loaded only when it is used.
trained="" load=""
if [ "${ASSISTANT_UNDERSTAND:-on}" != off ] && [ "${ASSISTANT_GEMMA:-7}" != 6 ] && [ -d "$P/app6" ] && [ -f "$P/understand.gguf" ] && [ -f "$P/understand-prompt.txt" ]; then
  trained=yes load="--lora-scaled \"$P/understand.gguf:0\""
  export ASSISTANT_UNDERSTAND=on ASSISTANT_MIND_PROMPT="$P/understand-prompt.txt" ASSISTANT_MIND_STRENGTH=0.5 ASSISTANT_MIND_ADDON=1  # version 7 is add-on 0
else
  export ASSISTANT_UNDERSTAND=off
fi
printf '#!/bin/sh\nexport LD_LIBRARY_PATH="%s"\nexec "%s" "$@" %s --device none --cache-ram 1024 --swa-full -c 20480 -np 2 --kv-unified --slot-save-path "%s"\n' "$(dirname "$server")" "$server" "$load" "$P/kept" > "$P/bin/llama-server"
chmod +x "$P/bin/llama-server"
"$P/bin/llama-server" --version >/dev/null 2>&1 || stop "llama.cpp does not start on this computer. Please send the output of: $P/bin/llama-server --version"

# ---------- start ----------
busy() { .venv/bin/python -c "import socket, sys; s = socket.socket(); sys.exit(s.connect_ex(('127.0.0.1', $1)) != 0)"; }
if busy 8766; then stop "Gemma is already running, so the assistant is probably open in another window. Close that one first."; fi
port=8000; while busy "$port"; do port=$((port + 1)); done
# Versions 6 and 7 are two small add-ons to one model file, so both are here and one is loaded.
app="$P/app"; version=7
if [ "${ASSISTANT_GEMMA:-7}" = 6 ] && [ -d "$P/app6/brain" ]; then app="$P/app6"; version=6; ln -sf ../../app/brain/gemma-amharic.gguf "$app/brain/gemma-amharic.gguf"; fi
if [ ! -d "$P/app6" ]; then version="6, because the pack is an older one. Version 7 needs the new gemma-pack.zip in Downloads"; fi
export ASSISTANT_GEMMA_DIR="$app" ASSISTANT_ADVICE_FILE="$P/advice.py" ASSISTANT_DOCUMENTS="$P/documents.json"
if [ -f "$P/banks.json" ]; then export ASSISTANT_BANKS="$P/banks.json"; fi  # other banks, and how long account numbers usually are
if [ -f "$P/names.json" ]; then export ASSISTANT_NAMES="$P/names.json"; fi  # what the bank and its app are called
both="${ASSISTANT_VOICE_DIR:+ and the voice}"; [ -z "${ASSISTANT_VOICE_READY:-}" ] || both=""
if [ -n "$trained" ]; then echo "The trained Gemma, which understands each message first."; else echo "The earlier design with Gemma version $version."; fi
echo "Starting Gemma$both. This can take a few minutes the first time."
(
  for _ in $(seq 900); do
    if curl -s --noproxy '*' "http://localhost:$port/api/demo" | grep -q '"ready":true'; then
      echo; echo "Ready: http://localhost:$port    To stop it, press Control and C in this window."
      [ -z "${ASSISTANT_VOICE_DIR:-}" ] || [ -n "${ASSISTANT_VOICE_READY:-}" ] || echo "Tap the button under a reply to hear it. Fixed replies play at once; new words, such as a balance, take about a minute."
      if [ "$(uname -s)" = Darwin ]; then open "http://localhost:$port"; fi
      break
    fi
    sleep 1
  done
) &
if [ -n "$late" ]; then
  # The chat does not wait for them. $$ becomes the assistant on the next line, and the download stops when it stops.
  coming=""
  if [ -n "${ASSISTANT_SPEECH_READY:-}" ]; then coming=" the microphone (0.4 GB)"; fi
  if [ -n "${ASSISTANT_VOICE_READY:-}" ]; then coming="${coming:+$coming and} the voice (3.5 GB)"; fi
  echo "Still installing, once only:$coming. You can use the chat meanwhile; they turn on by themselves."
  .venv/bin/python scripts/get_voice.py "$P" $$ $late &
fi
exec .venv/bin/uvicorn bank_assistant.api.app:app --port "$port" --log-level warning
