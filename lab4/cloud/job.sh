#!/usr/bin/env bash
# Виконує ноутбук, а потім зупиняє інстанс: одразу після `pod.sh pull` або через GRACE_MIN хвилин, якщо результати ніхто не забрав.
[ -f /venv/main/bin/activate ] && source /venv/main/bin/activate
export LAB4_DATA=/workspace/lab4/data LAB4_STORE=/workspace/store
STORE=$LAB4_STORE
GRACE_MIN=${GRACE_MIN:-60}
cd /workspace/lab4
rm -f "$STORE/DONE" "$STORE/PULLED"

python cloud/run_pod.py
echo $? > "$STORE/DONE"
echo "$(date '+%F %T')  прогін завершено з кодом $(cat "$STORE/DONE"), чекаю на pull до $GRACE_MIN хв" | tee -a "$STORE/run_log.txt"

for ((i = 0; i < GRACE_MIN; i++)); do
    [ -f "$STORE/PULLED" ] && break
    sleep 60
done

if [ "${AUTOSTOP:-1}" = 1 ]; then
    bash /workspace/lab4/cloud/stop_self.sh 2>&1 | tee -a "$STORE/run_log.txt"
fi
