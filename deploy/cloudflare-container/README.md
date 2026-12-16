# BoxDraft — Cloudflare Containers (without R2)

This deployment scaffold intentionally has no R2 integration. The existing production Workers.dev + Windows-agent service is left untouched.

## Runtime design

- Worker + Durable Object: one named Container instance.
- Container: FastAPI/Uvicorn on port 8000, one worker, CPU-only inference.
- Model: the existing yolo26n.pt is baked into the image.
- Data and outputs: container-local paths /app/data/raw and /app/outputs only.
- No R2 bucket binding, R2 credentials, S3 endpoint, or FUSE mount is configured.
- CVAT credentials, if required, are passed through Cloudflare Worker secrets and never placed in this repository or browser code.

## Important persistence limitation

Container-local data is not a durable replacement for object storage. Treat /app/data/raw and /app/outputs as ephemeral: data can be lost when a container is recreated. Do not use this deployment for production annotation until a separate persistence strategy is chosen. The existing desktop-backed BoxDraft service remains the rollback path.

## Local image smoke test

Run from the repository root in PowerShell:

~~~powershell
docker build --platform linux/amd64 -f Dockerfile.cloudflare -t boxdraft-container:local .
New-Item -ItemType Directory -Force C:\Temp\boxdraft-container-smoke\outputs | Out-Null
docker run -d --name boxdraft-container-smoke -p 18000:8000 -e DASHBOARD_DEVICE=cpu -e DASHBOARD_RUNS_DIR=/app/outputs/dashboard -v D:\AI20K\YOLO-PreAnnotation-Pipeline\data\raw:/app/data/raw:ro -v C:\Temp\boxdraft-container-smoke\outputs:/app/outputs boxdraft-container:local
~~~

The local test uses bind mounts from the host and does not access R2.

## Deployment

The container scaffold is not deployed. The existing Worker named boxdraft remains unchanged. Do not deploy this scaffold until its data-persistence behavior and access controls have passed acceptance tests.
