import { DurableObject } from "cloudflare:workers";

interface Env {
  BOXDRAFT_CONTAINER: DurableObjectNamespace<BoxDraftContainer>;
  R2_ACCOUNT_ID: string;
  R2_BUCKET_NAME: string;
  AWS_ACCESS_KEY_ID: string;
  AWS_SECRET_ACCESS_KEY: string;
  R2_MOUNT_DISABLED?: string;
  CVAT_SERVER_URL?: string;
  CVAT_ACCESS_TOKEN?: string;
  CVAT_PROJECT_ID?: string;
  CVAT_ORG?: string;
  REQUIRE_ACCESS?: string;
}

const PORT = 8000;
const IDLE_TIMEOUT_MS = 10 * 60 * 1000;
const ACTIVE_TIMEOUT_MS = 6 * 60 * 60 * 1000;
const INTERNAL_ORIGIN = "http://127.0.0.1:8000";
const WRITE_METHODS = new Set(["POST", "PUT", "PATCH", "DELETE"]);
const HOP_HEADERS = [
  "connection",
  "keep-alive",
  "proxy-authenticate",
  "proxy-authorization",
  "te",
  "trailer",
  "transfer-encoding",
  "upgrade",
  "host",
  "content-length",
  "cookie",
  "cf-access-jwt-assertion",
  "cf-access-client-id",
  "cf-access-client-secret",
  "cf-connecting-ip",
  "cf-ray",
  "cf-visitor",
];

export class BoxDraftContainer extends DurableObject<Env> {
  private starting: Promise<void> | undefined;
  private monitoring: Promise<void> | undefined;

  constructor(ctx: DurableObjectState, env: Env) {
    super(ctx, env);

    if (ctx.container?.running) {
      void ctx.blockConcurrencyWhile(async () => {
        await ctx.container!.setInactivityTimeout(IDLE_TIMEOUT_MS);
        await ctx.storage.setAlarm(Date.now() + 60_000);
      });
      this.observeExit();
    }
  }

  async fetch(request: Request): Promise<Response> {
    const publicUrl = new URL(request.url);
    const accessAssertion = request.headers.get("cf-access-jwt-assertion");
    const requireAccess = this.env.REQUIRE_ACCESS !== "false";

    if (requireAccess && !accessAssertion) {
      return new Response("Cloudflare Access authentication required.", {
        status: 401,
        headers: { "Cache-Control": "no-store" },
      });
    }

    if (WRITE_METHODS.has(request.method.toUpperCase())) {
      const origin = request.headers.get("origin");
      if (origin !== null && origin !== publicUrl.origin) {
        return new Response("Cross-origin request blocked.", {
          status: 403,
          headers: { "Cache-Control": "no-store" },
        });
      }
      if (origin === null && !accessAssertion) {
        return new Response("Origin header required.", {
          status: 403,
          headers: { "Cache-Control": "no-store" },
        });
      }
    }

    this.starting ??= this.startAndWaitForPort().finally(() => {
      this.starting = undefined;
    });
    await this.starting;

    const upstreamUrl = new URL(request.url);
    upstreamUrl.protocol = "http:";
    upstreamUrl.hostname = "127.0.0.1";
    upstreamUrl.port = String(PORT);

    const headers = new Headers(request.headers);
    for (const name of HOP_HEADERS) headers.delete(name);
    if (request.headers.has("origin")) headers.set("origin", INTERNAL_ORIGIN);
    if (request.headers.has("referer")) headers.set("referer", INTERNAL_ORIGIN + "/");

    const init: RequestInit = {
      method: request.method,
      headers,
      redirect: "manual",
    };
    if (request.method !== "GET" && request.method !== "HEAD") {
      init.body = request.body;
    }

    const response = await this.ctx.container!.getTcpPort(PORT).fetch(new Request(upstreamUrl, init));

    if (request.method === "POST" && publicUrl.pathname === "/api/runs" && response.status === 202) {
      await this.ctx.container!.setInactivityTimeout(ACTIVE_TIMEOUT_MS);
      await this.ctx.storage.setAlarm(Date.now() + 60_000);
    }

    if (request.method === "GET" && publicUrl.pathname === "/api/runs") {
      const payload = await response.clone().json().catch(() => null) as unknown;
      if (this.hasActiveRuns(payload)) {
        await this.ctx.container!.setInactivityTimeout(ACTIVE_TIMEOUT_MS);
        await this.ctx.storage.setAlarm(Date.now() + 60_000);
      } else {
        await this.ctx.container!.setInactivityTimeout(IDLE_TIMEOUT_MS);
        await this.ctx.storage.deleteAlarm();
      }
    }

    return response;
  }

  async alarm(): Promise<void> {
    const container = this.ctx.container;
    if (!container?.running) {
      await this.ctx.storage.deleteAlarm();
      return;
    }

    try {
      const response = await container.getTcpPort(PORT).fetch(INTERNAL_ORIGIN + "/api/runs", {
        signal: AbortSignal.timeout(5000),
      });
      if (!response.ok) throw new Error("Could not read active BoxDraft runs.");
      const payload = await response.json() as unknown;

      if (this.hasActiveRuns(payload)) {
        await container.setInactivityTimeout(ACTIVE_TIMEOUT_MS);
        await this.ctx.storage.setAlarm(Date.now() + 60_000);
      } else {
        await container.setInactivityTimeout(IDLE_TIMEOUT_MS);
        await this.ctx.storage.deleteAlarm();
      }
    } catch (error) {
      console.error("BoxDraft activity check failed:", error);
      await container.setInactivityTimeout(ACTIVE_TIMEOUT_MS);
      await this.ctx.storage.setAlarm(Date.now() + 60_000);
    }
  }

  private hasActiveRuns(payload: unknown): boolean {
    return Array.isArray(payload) && payload.some((record) => {
      if (!record || typeof record !== "object") return false;
      const status = (record as { status?: unknown }).status;
      return status === "queued" || status === "running";
    });
  }

  private async startAndWaitForPort(): Promise<void> {
    const container = this.ctx.container;
    if (!container) {
      throw new Error("BoxDraft Container binding is unavailable.");
    }

    if (!container.running) {
      container.start({
        image: container.images.base,
        instance: "standard-4",
        enableInternet: true,
        env: {
          DASHBOARD_DEVICE: "cpu",
          DASHBOARD_RUNS_DIR: "/app/outputs/dashboard",
          R2_ACCOUNT_ID: this.env.R2_ACCOUNT_ID,
          R2_BUCKET_NAME: this.env.R2_BUCKET_NAME,
          AWS_ACCESS_KEY_ID: this.env.AWS_ACCESS_KEY_ID,
          AWS_SECRET_ACCESS_KEY: this.env.AWS_SECRET_ACCESS_KEY,
          R2_MOUNT_DISABLED: this.env.R2_MOUNT_DISABLED || "false",
          CVAT_SERVER_URL: this.env.CVAT_SERVER_URL || "https://app.cvat.ai",
          CVAT_ACCESS_TOKEN: this.env.CVAT_ACCESS_TOKEN || "",
          CVAT_PROJECT_ID: this.env.CVAT_PROJECT_ID || "",
          CVAT_ORG: this.env.CVAT_ORG || "",
        },
      });
    }

    this.observeExit();
    await container.setInactivityTimeout(IDLE_TIMEOUT_MS);

    const port = container.getTcpPort(PORT);
    for (let attempt = 0; attempt < 120; attempt++) {
      try {
        const response = await port.fetch(INTERNAL_ORIGIN + "/api/config", {
          signal: AbortSignal.timeout(1000),
        });
        await response.body?.cancel();
        if (response.ok) return;
      } catch {
        // The container may still be mounting R2 or starting FastAPI.
      }
      await scheduler.wait(500);
    }

    throw new Error("BoxDraft Container did not become ready on port 8000.");
  }

  private observeExit(): void {
    if (this.monitoring || !this.ctx.container) return;

    this.monitoring = this.ctx.container
      .monitor()
      .then(() => console.log("BoxDraft Container exited normally."))
      .catch((error: unknown) => console.error("BoxDraft Container failed:", error))
      .finally(() => {
        this.monitoring = undefined;
      });

    this.ctx.waitUntil(this.monitoring);
  }
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    const instance = env.BOXDRAFT_CONTAINER.getByName("boxdraft-singleton");
    return instance.fetch(request);
  },
};
