#!/bin/sh
set -e

APP_PID=""
FUSE_PID=""

cleanup() {
    if [ -n "$APP_PID" ]; then
        kill -TERM "$APP_PID" 2>/dev/null || true
        wait "$APP_PID" 2>/dev/null || true
    fi

    if [ -n "$FUSE_PID" ]; then
        fusermount3 -u /mnt/r2 2>/dev/null || true
        kill "$FUSE_PID" 2>/dev/null || true
        wait "$FUSE_PID" 2>/dev/null || true
    fi
}

trap cleanup EXIT INT TERM

if [ "$R2_MOUNT_DISABLED" != "true" ]; then
    if [ -z "$AWS_ACCESS_KEY_ID" ] || [ -z "$AWS_SECRET_ACCESS_KEY" ] || [ -z "$R2_ACCOUNT_ID" ] || [ -z "$R2_BUCKET_NAME" ]; then
        echo "Missing R2 credentials or bucket configuration." >&2
        exit 1
    fi

    mkdir -p /mnt/r2
    /usr/local/bin/tigrisfs --endpoint "https://$R2_ACCOUNT_ID.r2.cloudflarestorage.com" --region auto -f "$R2_BUCKET_NAME" /mnt/r2 &
    FUSE_PID=$!

    mounted=false
    attempt=0
    while [ "$attempt" -lt 60 ]; do
        if mountpoint -q /mnt/r2; then
            mounted=true
            break
        fi
        if ! kill -0 "$FUSE_PID" 2>/dev/null; then
            wait "$FUSE_PID" || true
            echo "R2 FUSE exited before mounting." >&2
            exit 1
        fi
        attempt=$((attempt + 1))
        sleep 1
    done

    if [ "$mounted" != "true" ]; then
        echo "Timed out waiting for the R2 FUSE mount." >&2
        exit 1
    fi

    if [ ! -d /mnt/r2/data/raw ]; then
        echo "R2 bucket is missing the required data/raw/ dataset prefix." >&2
        exit 1
    fi
    if [ ! -d /mnt/r2/outputs ]; then
        echo "R2 bucket is missing the required outputs/ prefix." >&2
        exit 1
    fi

    # Fail closed if R2 cannot support the dashboard's write and rename operations.
    probe="/mnt/r2/.boxdraft-write-probe-$$"
    printf 'boxdraft-r2-probe\n' > "$probe"
    mv "$probe" "$probe.renamed"
    test "$(cat "$probe.renamed")" = "boxdraft-r2-probe"
    rm -f "$probe.renamed"

    mkdir -p /app/data
    rm -rf /app/data/raw /app/outputs
    ln -s /mnt/r2/data/raw /app/data/raw
    ln -s /mnt/r2/outputs /app/outputs
else
    # Local Docker smoke tests only. Production must mount R2.
    mkdir -p /app/data/raw /app/outputs
fi

export DASHBOARD_DEVICE=cpu
if [ -z "$DASHBOARD_RUNS_DIR" ]; then
    DASHBOARD_RUNS_DIR=/app/outputs/dashboard
fi
export DASHBOARD_RUNS_DIR
export PYTHONPATH=/app

uvicorn scripts.dashboard:app --host 0.0.0.0 --port 8000 --workers 1 &
APP_PID=$!
wait "$APP_PID"
