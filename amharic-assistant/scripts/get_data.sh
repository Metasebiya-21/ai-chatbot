#!/bin/sh
# Amharic part of INJONGO (Masakhane, Apache 2.0): https://huggingface.co/datasets/masakhane/InjongoIntent
set -e
cd "$(dirname "$0")/../data" && mkdir -p injongo && cd injongo
rev=fe4be3882a1614161dfe231ec793197bb74f4b44
for s in train dev test; do
  curl -sSLf -o "amh_$s.jsonl" "https://huggingface.co/datasets/masakhane/InjongoIntent/resolve/$rev/amh/$s.jsonl"
done
