# source this: gpu_free GPU -> exit status 0 if the GPU (UUID or index) has < 1 GiB in use and no process on it
gpu_free() {
  local used apps
  used=$(nvidia-smi -i "$1" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  apps=$(nvidia-smi -i "$1" --query-compute-apps=pid --format=csv,noheader | grep -c . || true)
  [ "$used" -lt 1024 ] && [ "$apps" -eq 0 ]
}
