#!/usr/bin/env bash
# Train KenLM models (run inside the container: ./run.sh bash scripts/train_lms.sh)
#   - orders 1..3 on every corpus size (10K, 100K, 1M, 5M)
# ARPA files are deleted after conversion to binary to save disk space.
set -euo pipefail
CORPUS_DIR=${CORPUS_DIR:-data/corpus}
MODEL_DIR=${MODEL_DIR:-models}
SIZES=${SIZES:-"10K 100K 1M 5M"}
ORDERS=${ORDERS:-"1 2 3"}
# Temp files must stay inside the container: lmplz mmaps them, and on a Docker
# Desktop bind mount (Windows folder) that segfaults. Note: Docker Desktop's
# virtual disk grows to the peak temp usage once and does not shrink back.
TMP_DIR=${TMP_DIR:-/tmp/lmplz}
mkdir -p "$MODEL_DIR" "$TMP_DIR"

for size in $SIZES; do
  for n in $ORDERS; do
    corpus="$CORPUS_DIR/news_${size}.txt"
    out="$MODEL_DIR/news_${size}_${n}gram"
    [ -f "$out.binary" ] || [ -f "$out.unigram.arpa" ] && { echo "skip $out"; continue; }
    echo "=== order=$n size=$size ==="
    start=$(date +%s)
    # --discount_fallback: Kneser-Ney discounts can't be estimated on tiny corpora
    lmplz -o "$n" -S 40% -T "$TMP_DIR" --discount_fallback \
          < "$corpus" > "$out.arpa" 2> "$out.lmplz.log"
    if [ "$n" -eq 1 ]; then
      # build_binary does not support order 1; a unigram ARPA is just the vocabulary
      mv "$out.arpa" "$out.unigram.arpa"; file="$out.unigram.arpa"
    else
      build_binary -s "$out.arpa" "$out.binary" > "$out.build.log" 2>&1
      rm -f "$out.arpa"; file="$out.binary"
    fi
    echo "$size,$n,$(( $(date +%s) - start )),$(stat -c %s "$file")" >> "$MODEL_DIR/train_times.csv"
    ls -lh "$file"
  done
done
