#!/usr/bin/env bash
# Керування GPU-інстансом vast.ai з локального комп'ютера (Git Bash).
# Адреса інстансу в cloud/pod.env (див. pod.env.example).
#   bash cloud/pod.sh push        скопіювати код і ноутбук на інстанс
#   bash cloud/pod.sh setup       встановити залежності, завантажити VOC, прогнати тести
#   bash cloud/pod.sh upload-voc  залити архіви VOC з lab4/data, якщо сервер VOC недоступний
#   bash cloud/pod.sh start       запустити повний прогін у tmux
#   bash cloud/pod.sh status      останні рядки логів, завантаження GPU, місце на диску
#   bash cloud/pod.sh pull [--all] забрати ноутбук з результатами й логи (з --all ще й ваги)
#   bash cloud/pod.sh stop        зупинити інстанс
#   bash cloud/pod.sh shell       відкрити SSH-сесію
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
LAB4=$(dirname "$HERE")
if [ ! -f "$HERE/pod.env" ]; then
    echo "Немає $HERE/pod.env: скопіюй pod.env.example і встав адресу та порт інстансу"
    exit 1
fi
source "$HERE/pod.env"
KEY=${POD_KEY:-$HOME/.ssh/runpod_lab4}
OPTS=(-i "$KEY" -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30)
SSH=(ssh "${OPTS[@]}" -p "$POD_PORT" "root@$POD_HOST")
SCP=(scp "${OPTS[@]}" -P "$POD_PORT")
CODE_FILES=(defpool.py deepid_net.py detection_data.py proposals.py train_eval.py error_analysis.py test_deepid.py test_pipeline.py
            lab4.ipynb cloud/setup.sh cloud/run.sh cloud/job.sh cloud/run_pod.py cloud/stop_self.sh)

case "${1:-}" in
    push)
        if "${SSH[@]}" "tmux has-session -t lab4 2>/dev/null"; then
            echo "Прогін іде, push перезаписав би ноутбук із результатами"
            exit 1
        fi
        tar -C "$LAB4" -czf - "${CODE_FILES[@]}" |
            "${SSH[@]}" "mkdir -p /workspace/lab4 && tar -xzf - -C /workspace/lab4 && sed -i 's/\r\$//' /workspace/lab4/cloud/*.sh"
        echo "Код скопійовано" ;;
    setup)
        "${SSH[@]}" "bash /workspace/lab4/cloud/setup.sh" ;;
    upload-voc)
        "${SSH[@]}" "mkdir -p /workspace/lab4/data"
        "${SCP[@]}" "$LAB4/data/VOCtrainval_06-Nov-2007.tar" "$LAB4/data/VOCtest_06-Nov-2007.tar" "root@$POD_HOST:/workspace/lab4/data/" ;;
    start)
        "${SSH[@]}" "bash /workspace/lab4/cloud/run.sh" ;;
    status)
        "${SSH[@]}" 'S=/workspace/store
            echo "== run_log"; tail -n 12 $S/run_log.txt 2>/dev/null
            echo "== train_log"; tail -n 4 $S/train_log.txt 2>/dev/null
            echo "== GPU"; nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader
            echo "== диск: $(df -h /workspace | awk "NR==2 {print \$3\" з \"\$2}")"
            [ -f $S/DONE ] && echo "== ЗАВЕРШЕНО, код $(cat $S/DONE)"
            tmux has-session -t lab4 2>/dev/null && echo "tmux-сесія lab4 працює" || echo "tmux-сесії lab4 немає"' ;;
    pull)
        DEST="$LAB4/results/cloud"
        mkdir -p "$DEST"
        WHAT="lab4/lab4.ipynb store/*.txt store/report"
        [ "${2:-}" = "--all" ] && WHAT="$WHAT store/checkpoints"
        "${SSH[@]}" "cd /workspace && ls -d $WHAT 2>/dev/null | tar -czf - -T -" | tar -xzf - -C "$DEST"
        echo "Збережено в $DEST"
        "${SSH[@]}" "[ -f /workspace/store/DONE ] && touch /workspace/store/PULLED && echo 'Прогін завершено, інстанс зупиниться протягом хвилини' || true" ;;
    stop)
        "${SSH[@]}" "bash /workspace/lab4/cloud/stop_self.sh" ;;
    shell)
        "${SSH[@]}" ;;
    *)
        sed -n '2,12p' "$0"
        exit 1 ;;
esac
