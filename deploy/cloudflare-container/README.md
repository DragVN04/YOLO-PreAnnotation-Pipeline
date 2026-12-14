# BoxDraft — Cloudflare Containers (Option A)

This deployment target keeps the existing YOLO26/FastAPI application and moves inference to a Cloudflare Container running CPU-only PyTorch. The current Workers.dev + Windows-agent deployment is left intact as a rollback path until the new service passes acceptance tests.

## Runtime design

- Worker + Durable Object: one named, stateful Container instance.
- Container: FastAPI/Uvicorn on port 8000, one worker, CPU-only inference.
- Model: the existing yolo26n.pt is baked into the image.
- Dataset and outputs: private R2 bucket boxdraft-outputs, mounted read/write with tigrisfs under /mnt/r2; the app sees data/raw and outputs through symlinks.
- CVAT credentials: Cloudflare Worker secrets passed to the Container at startup. Never place them in this repository or the browser.
- The old Windows API/agent scheduled tasks are not stopped by this migration.

## Local image smoke test

Run from the repository root in PowerShell:

~~~powershell
docker build --platform linux/amd64 -f Dockerfile.cloudflare -t boxdraft-container:local .
New-Item -ItemType Directory -Force C:\Temp\boxdraft-container-smoke\outputs | Out-Null
docker run -d --name boxdraft-container-smoke -p 18000:8000 -e R2_MOUNT_DISABLED=true -e DASHBOARD_DEVICE=cpu -e DASHBOARD_RUNS_DIR=/app/outputs/dashboard -v D:\AI20K\YOLO-PreAnnotation-Pipeline\data\raw:/app/data/raw:ro -v C:\Temp\boxdraft-container-smoke\outputs:/app/outputs boxdraft-container:local
~~~

Then verify http://127.0.0.1:18000/api/config and run a one-image BDD100K CPU inference. The smoke test writes only to the temporary C:\Temp output folder; it does not alter the existing outputs directory.

## Cloud deployment prerequisites

1. Enable the Cloudflare Workers Paid plan. Containers API currently rejects this account until the plan is enabled.
2. Create a bucket-scoped R2 Access Key with Object Read and Write access to boxdraft-outputs. Add the values as Worker secrets AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY.
3. Upload the existing data/raw/ and outputs/ trees to the bucket, preserving those prefixes. Current local inventory is approximately 7.987 GiB of raw data and 1.605 GiB of outputs (110,002 raw files and 16,278 output files).
4. Add the CVAT token as Worker secret CVAT_ACCESS_TOKEN if cloud-side CVAT publishing is required.
5. Configure a Cloudflare Access application for the new Worker and allow only the intended owner account.
6. Deploy with Wrangler from this directory. The custom domain is not attached in this configuration; first test the Worker on its workers.dev hostname.

## Persistence check

The startup script performs a write/read/rename/delete probe against R2 before starting FastAPI. This is intentional: the dashboard uses temporary files and atomic rename operations. Cloudflare documents that R2 FUSE does not provide full POSIX semantics, so the production container must not start if this basic persistence test fails.

## Cost and limits

The target instance is standard-4 (4 vCPU, 12 GiB RAM, 20 GB disk). CPU inference is expected to be slower than the local RTX 3050 Ti. Containers require Workers Paid; the base plan is $5/month plus any usage above included allowances. R2 storage and request usage may also incur charges.
