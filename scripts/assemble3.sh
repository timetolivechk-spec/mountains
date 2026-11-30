#!/bin/sh
# Склейка 8 планов (shots3) с наплывами 1 с + новый звук → финальный файл 2560×1440, 121 с
set -e
cd /home/claude/nature/shots3
IN=""; F=""; off=15
for k in 0 1 2 3 4 5 6 7; do IN="$IN -i shot$k.mp4"; done
F="[0:v]settb=AVTB,fps=30[v0];"
for k in 1 2 3 4 5 6 7; do F="$F[$k:v]settb=AVTB,fps=30[v$k];"; done
cur="v0"
for k in 1 2 3 4 5 6 7; do
  F="$F[$cur][v$k]xfade=transition=fade:duration=1:offset=$off[x$k];"
  cur="x$k"; off=$((off + 15))
done
F="${F%;}"
ffmpeg -y -loglevel error $IN -i ../nature3_norm.wav -filter_complex "$F" -map "[$cur]" -map 8:a \
  -c:v libx264 -preset veryfast -crf 18 -maxrate 16M -bufsize 32M -pix_fmt yuv420p \
  -c:a aac -b:a 256k -ar 48000 -shortest -movflags +faststart ../Gornoe_ozero_2min_v2.part.mp4
mv ../Gornoe_ozero_2min_v2.part.mp4 ../Gornoe_ozero_2min_v2_1440p.mp4
echo assembled
