"""Persistent outbound WebSocket agent connecting this Windows host to BoxDraft.

Cloudflare Access Service Token authenticates the host connection. HTTP requests
are proxied to the existing FastAPI dashboard on loopback only.
"""
import asyncio
import base64
import json
import logging
import msvcrt
from logging.handlers import RotatingFileHandler
from pathlib import Path

import httpx
import websockets

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_FILE = PROJECT_ROOT / "configs" / "boxdraft-agent.local.json"
LOG_DIR = PROJECT_ROOT / "outputs"
LOG_DIR.mkdir(exist_ok=True)
LOCK_FILE = LOG_DIR / "boxdraft-agent.lock"
MAX_RESPONSE_BYTES = 20 * 1024 * 1024
HOP_HEADERS = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailers", "transfer-encoding", "upgrade", "host", "content-length",
    "cookie", "forwarded", "x-forwarded-for", "x-forwarded-host", "x-forwarded-proto",
    "x-forwarded-port", "x-forwarded-prefix", "x-forwarded-scheme", "x-forwarded-ssl",
    "x-original-forwarded-for", "x-real-ip",
    "cf-access-jwt-assertion", "cf-access-client-id",
    "cf-access-client-secret", "cf-connecting-ip", "cf-ray", "cf-visitor",
}
LOCAL_ORIGIN = "http://127.0.0.1:8000"
_LOCK_HANDLE = None

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.StreamHandler(),
        RotatingFileHandler(
            LOG_DIR / "boxdraft-agent.log",
            maxBytes=5 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        ),
    ],
)

def acquire_single_instance_lock():
    global _LOCK_HANDLE
    _LOCK_HANDLE = open(LOCK_FILE, "a+", encoding="utf-8")
    _LOCK_HANDLE.seek(0)
    if _LOCK_HANDLE.read(1) == "":
        _LOCK_HANDLE.write("0")
        _LOCK_HANDLE.flush()
    _LOCK_HANDLE.seek(0)
    try:
        msvcrt.locking(_LOCK_HANDLE.fileno(), msvcrt.LK_NBLCK, 1)
        return True
    except OSError:
        logging.info("Another BoxDraft agent is already running; exiting.")
        return False

def load_config():
    if not CONFIG_FILE.is_file():
        raise FileNotFoundError(f"Missing local config: {CONFIG_FILE}")
    config = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
    for key in ("access_client_id", "access_client_secret", "websocket_url"):
        if not config.get(key):
            raise ValueError(f"Missing configuration key: {key}")
    return config

async def handle_http_request(ws, client, send_lock, message):
    request_id = message.get("id", "")
    try:
        method = str(message.get("method", "GET")).upper()
        path = str(message.get("path", "/"))
        if not path.startswith("/") or path.startswith("//"):
            raise ValueError("Invalid request path")

        headers = {}
        for key, value in message.get("headers", []):
            normalized_key = key.lower()
            if normalized_key in HOP_HEADERS:
                continue
            if normalized_key == "origin":
                headers["Origin"] = LOCAL_ORIGIN
            elif normalized_key == "referer":
                headers["Referer"] = LOCAL_ORIGIN + "/"
            else:
                headers[key] = value
        headers["Host"] = "127.0.0.1:8000"

        encoded_body = message.get("body")
        body = base64.b64decode(encoded_body) if encoded_body else None

        response = await client.request(
            method,
            LOCAL_ORIGIN + path,
            headers=headers,
            content=body,
            follow_redirects=False,
        )

        response_body = response.content
        if len(response_body) > MAX_RESPONSE_BYTES:
            raise ValueError("Response exceeds the 20 MiB WebSocket bridge limit")

        response_headers = []
        for key, value in response.headers.multi_items():
            if key.lower() not in HOP_HEADERS and key.lower() not in {
                "content-length", "content-encoding", "set-cookie"
            }:
                response_headers.append([key, value])

        result = {
            "type": "http_response",
            "id": request_id,
            "status": response.status_code,
            "headers": response_headers,
            "body": base64.b64encode(response_body).decode("ascii") if response_body else None,
        }
    except Exception as exc:
        logging.warning("Proxy request %s failed: %s", request_id, exc)
        result = {
            "type": "http_response",
            "id": request_id,
            "status": 502,
            "headers": [["content-type", "text/plain; charset=utf-8"]],
            "body": base64.b64encode(b"BoxDraft local API proxy failed.").decode("ascii"),
        }

    try:
        async with send_lock:
            await ws.send(json.dumps(result, separators=(",", ":")))
    except Exception as exc:
        logging.warning("Could not return response %s to Cloudflare: %s", request_id, exc)

async def run_agent():
    config = load_config()
    headers = {
        "CF-Access-Client-Id": config["access_client_id"],
        "CF-Access-Client-Secret": config["access_client_secret"],
    }
    timeout = httpx.Timeout(300.0, connect=10.0)
    limits = httpx.Limits(max_connections=12, max_keepalive_connections=6)

    async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:
        while True:
            try:
                logging.info("Connecting to BoxDraft Cloudflare gateway...")
                async with websockets.connect(
                    config["websocket_url"],
                    additional_headers=headers,
                    open_timeout=20,
                    close_timeout=10,
                    ping_interval=20,
                    ping_timeout=20,
                    max_size=32 * 1024 * 1024,
                    max_queue=32,
                ) as ws:
                    logging.info("Connected. Local FastAPI origin: %s", LOCAL_ORIGIN)
                    send_lock = asyncio.Lock()
                    tasks = set()
                    async for raw in ws:
                        try:
                            message = json.loads(raw)
                        except (TypeError, json.JSONDecodeError):
                            continue
                        if message.get("type") != "http_request":
                            continue
                        task = asyncio.create_task(
                            handle_http_request(ws, client, send_lock, message)
                        )
                        tasks.add(task)
                        task.add_done_callback(tasks.discard)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logging.warning("BoxDraft connection lost: %s; retrying in 5 seconds", exc)
                await asyncio.sleep(5)

if __name__ == "__main__":
    if not acquire_single_instance_lock():
        raise SystemExit(0)
    try:
        asyncio.run(run_agent())
    except KeyboardInterrupt:
        logging.info("BoxDraft agent stopped.")
