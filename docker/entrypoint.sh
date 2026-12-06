#!/bin/bash
set -e

/app/start_processes.sh >/dev/null 2>&1 &
python3 /app/index1-server.py >/dev/null 2>&1 &
python3 /app/index10-server.py >/dev/null 2>&1 &
python3 /app/mock_1mocat_proxy.py >/dev/null 2>&1 &

# Keep container alive for docker exec_run commands without "init" in argv
exec sleep 2147483647
