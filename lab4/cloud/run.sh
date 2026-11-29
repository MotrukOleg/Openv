#!/usr/bin/env bash
# Запускає повний прогін у tmux-сесії lab4, щоб він не залежав від SSH-з'єднання.
set -euo pipefail
STORE=/workspace/store
mkdir -p "$STORE"
if tmux has-session -t lab4 2>/dev/null; then
    echo "Прогін уже йде (tmux-сесія lab4)"
    exit 0
fi
tmux new-session -d -s lab4 "bash /workspace/lab4/cloud/job.sh 2>&1 | tee -a $STORE/runner_stdout.txt"
echo "Запущено. Лог: $STORE/run_log.txt"
