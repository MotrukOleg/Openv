#!/usr/bin/env bash
# Зупиняє цей інстанс vast.ai. З --check лише каже, чи це вийде.
# CONTAINER_ID і CONTAINER_API_KEY беремо з PID 1: у SSH-сесію вони не завжди потрапляють.
if [ -r /proc/1/environ ]; then
    while IFS= read -r -d '' kv; do
        case "$kv" in
            CONTAINER_ID=*|CONTAINER_API_KEY=*) export "$kv" ;;
        esac
    done < /proc/1/environ
fi

if [ -z "${CONTAINER_ID:-}" ] || [ -z "${CONTAINER_API_KEY:-}" ]; then
    echo "УВАГА: немає CONTAINER_ID або CONTAINER_API_KEY, інстанс доведеться зупинити вручну на vast.ai"
    exit 1
fi
command -v vastai >/dev/null || pip install -q vastai >/dev/null 2>&1

if [ "${1:-}" = "--check" ]; then
    if command -v vastai >/dev/null; then
        echo "Автозупинка працюватиме: інстанс $CONTAINER_ID"
        exit 0
    fi
    echo "УВАГА: не вдалося встановити vastai"
    exit 1
fi
echo "$(date '+%F %T')  зупиняю інстанс $CONTAINER_ID"
vastai stop instance "$CONTAINER_ID" --api-key "$CONTAINER_API_KEY"
