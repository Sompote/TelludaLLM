#!/bin/zsh
# For each NCPUMOE: start server, warm up (16 tok), measure 128 tok twice, log CPU limit.
cd ${0:A:h}/..
for N in "$@"; do
  NCPUMOE=$N vk/serve.sh > vk/srv_$N.log 2>&1 &
  for i in $(seq 1 200); do curl -s localhost:8098/health | grep -q ok && break; sleep 2; done
  python3 mtp/ask.py 8098 16 >/dev/null
  for r in 1 2; do echo "ncpumoe=$N run$r $(python3 mtp/ask.py 8098 128 vk/out_$N.txt)  speedlimit=$(pmset -g therm | awk '/CPU_Speed_Limit/{print $3}')"; done
  pkill -f "llama-server.*8098"; sleep 5
done
