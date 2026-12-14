# BoxDraft — Public deployment

## Public website

- URL: https://boxdraft.longtk292.workers.dev
- The main website and its `/api/*` routes are intentionally public.
- No Cloudflare Access login, Gmail allowlist, or OTP is required for normal website access.
- Anyone who knows the URL can view run history, images, detections, reports, and call the public dashboard actions.

## Important public-mode security implications

- Anonymous visitors can submit inference jobs, request CVAT publishing, upload corrected annotations, run evaluation, and change image approval states through the exposed dashboard API.
- The application currently has no per-user identity, role separation, or per-user audit trail. Do not put confidential datasets or sensitive annotations in this public instance.
- The host still runs inference and stores source data locally. Keep the Windows host powered on and online.
- Public API access is not equivalent to an isolated team workspace. Anyone can use the public URL; do not share it as a private secret.

## Protected machine channel

- `/connect` remains protected by Cloudflare Access Service Token authentication.
- `/__health` remains protected by the same service-token policy.
- The browser-facing website does not need a token. Never place the host Service Token in frontend code.
- The local FastAPI service remains bound to `127.0.0.1:8000`; no inbound router port is opened.

## Architecture

Browser → public Cloudflare Workers.dev Worker → Durable Object WebSocket bridge → authenticated BoxDraft agent on Windows → FastAPI at `127.0.0.1:8000`.

YOLO26, GPU, dataset, outputs, and CVAT credentials remain on the Windows host.

## Windows startup

Task Scheduler tasks:
- `BoxDraft API Server`: starts local FastAPI if port 8000 is not already listening and restarts it if it exits.
- `BoxDraft Cloudflare Agent`: maintains the authenticated outbound WebSocket connection.

Both tasks are configured to start when the Windows Admin user signs in. Keep the host powered on, connected to the Internet, and signed in for the public website to remain available.

## Local secrets

`configs/boxdraft-agent.local.json` contains the host's Cloudflare Access Service Token credentials. It is excluded by `.gitignore` and has restricted Windows ACLs. Never commit, expose, or copy this file to the browser.

## Bridge limits

- Request body limit: 16 MiB.
- Response body limit: 20 MiB.
- The host must remain online; sleep, shutdown, network loss, or a stopped FastAPI process will temporarily take the site offline.
- workers.dev and Durable Objects are subject to Cloudflare plan quotas and service terms.

## Deployment verification — 2026-12-13

- Anonymous `GET /`: HTTP 200.
- Anonymous `GET /api/config`, `/api/runs`, `/api/benchmark`, `/api/taxonomy`, `/api/reports`, and `/openapi.json`: HTTP 200.
- Anonymous `GET /connect` and `/__health`: HTTP 403, confirming the machine-only paths remain protected.
- Public inference smoke test: one BDD100K Pilot image processed successfully; 11 detections; zero failed images.
- Public run image, predictions, log, approvals, and prediction export endpoints returned successfully.
- Evaluation, QA, calibration, validation, and benchmark report detail endpoints returned HTTP 200.
- CVAT fetch was correctly blocked with HTTP 409 because the existing CVAT task had 0/1 jobs marked Completed. Complete the CVAT job before fetching corrections.
- Frontend JavaScript modules passed `node --check`.

## Scheduled task checks

    Get-ScheduledTask -TaskName "BoxDraft API Server","BoxDraft Cloudflare Agent"
    Get-NetTCPConnection -LocalPort 8000 -State Listen
    Get-Content .\outputs\boxdraft-agent.log -Tail 30

## Manual agent restart

    Stop-ScheduledTask -TaskName "BoxDraft Cloudflare Agent"
    Start-ScheduledTask -TaskName "BoxDraft Cloudflare Agent"

## Smoke-test run

- Run ID: `d93bbdabd3db49238918ac6ebfca1d04`.
- Name: `Public deployment smoke test`.
- Source: BDD100K Pilot.
- Images: 1 processed / 1 total.
- Detections: 11.
- Status: `done`.
- Edge headless browser smoke test rendered the public homepage and loaded live BDD100K data; no application-level JavaScript or fetch errors were found in the DOM/error scan.
- Project unit-test suite: `python -m unittest discover -s tests -p 'test_*.py' -v` — 99 tests passed.
