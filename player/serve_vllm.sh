# player/serve_vllm.sh
vllm serve outputs/player_merged \
  --served-model-name sid-player \
  --port 8000 \
  --dtype bfloat16 \
  --max-model-len 1024 \
  --gpu-memory-utilization 0.30 \
  --enable-prefix-caching