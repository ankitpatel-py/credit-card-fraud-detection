#!/usr/bin/env bash

set -Eeuo pipefail

cd "$(dirname "$0")/.."

ACTION="${1:-status}"

case "$ACTION" in

    validate)

        docker compose config --quiet

        echo "PASS: Compose configuration valid"
        ;;

    start)

        docker compose config --quiet

        # Prevent simultaneous use of stateful volumes
        # by the original standalone containers.

        for container in \
            fraud-db-persistent \
            fraud-mlflow-persistent
        do

            if [ "$(docker inspect \
                --format '{{.State.Running}}' \
                "$container" 2>/dev/null || true)" = "true" ]
            then

                echo "ERROR: $container is still running."

                exit 1

            fi

        done

        docker compose up \
            -d \
            --wait \
            --wait-timeout 180
        ;;

    stop)

        docker compose stop
        ;;

    restart)

        docker compose restart "${@:2}"
        ;;

    status)

        docker compose ps
        ;;

    logs)

        docker compose logs \
            --tail 100 \
            -f \
            "${@:2}"
        ;;

    stats)

        docker compose stats --no-stream
        ;;

    verify)

        python -m tests.compose_integration_test
        ;;

    *)

        echo "Usage: $0 COMMAND"

        echo ""
        echo "Commands:"
        echo "  validate"
        echo "  start"
        echo "  stop"
        echo "  restart [service]"
        echo "  status"
        echo "  logs [service]"
        echo "  stats"
        echo "  verify"

        exit 1
        ;;

esac
