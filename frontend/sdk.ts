/**
 * SentinelIQ — TypeScript SDK.
 *
 * Lightweight, dependency-free client for the SentinelIQ multi-agent API.
 * Works in Node 18+ and modern browsers (uses native fetch).
 */

export type AgentName = "knowledge" | "compliance" | "analytics" | "research";

export type RunStatus =
  | "pending"
  | "safety_blocked"
  | "planning"
  | "dispatching"
  | "synthesizing"
  | "completed"
  | "failed";

export interface SafetyVerdict {
  allowed: boolean;
  risk_score: number;
  top_category: string;
  reason: string;
}

export interface AgentResult {
  agent: string;
  success: boolean;
  output: string;
  iterations: number;
  duration_ms: number;
  error?: string | null;
}

export interface QueryResponse {
  request_id: string;
  status: RunStatus;
  answer: string;
  plan: Array<{ agent: string; subtask: string }>;
  agents: AgentResult[];
  safety: SafetyVerdict | null;
  duration_ms: number;
  error?: string | null;
}

export interface IngestRequest {
  document_id: string;
  tenant_id?: string;
  text: string;
  source_type?: string;
  metadata?: Record<string, unknown>;
}

export interface IngestResponse {
  document_id: string;
  chunks_stored: number;
}

export interface AuditTrace {
  request_id: string;
  tenant_id: string;
  status: string;
  answer: string;
  plan: Array<{ agent: string; subtask: string }>;
  safety_verdict: SafetyVerdict | null;
  duration_ms: number;
  created_at: string;
  events: Array<{
    sequence: number;
    agent: string;
    kind: string;
    payload: Record<string, unknown>;
    timestamp: string;
  }>;
}

export interface ClientOptions {
  baseUrl: string;
  token: string;
  /** Custom fetch implementation (for testing or non-standard environments) */
  fetch?: typeof fetch;
  /** Request timeout in milliseconds. Default: 120_000 */
  timeoutMs?: number;
}

export class SentinelIQError extends Error {
  constructor(
    message: string,
    public readonly status: number,
    public readonly body: unknown
  ) {
    super(message);
    this.name = "SentinelIQError";
  }
}

export class SentinelIQClient {
  private readonly baseUrl: string;
  private readonly token: string;
  private readonly fetchImpl: typeof fetch;
  private readonly timeoutMs: number;

  constructor(opts: ClientOptions) {
    this.baseUrl = opts.baseUrl.replace(/\/+$/, "");
    this.token = opts.token;
    this.fetchImpl = opts.fetch ?? fetch;
    this.timeoutMs = opts.timeoutMs ?? 120_000;
  }

  /** Submit a question to the multi-agent orchestrator. */
  async query(params: {
    query: string;
    tenantId?: string;
    userId?: string;
    context?: Record<string, unknown>;
  }): Promise<QueryResponse> {
    return this.request<QueryResponse>("POST", "/api/v1/query", {
      query: params.query,
      tenant_id: params.tenantId ?? "default",
      user_id: params.userId,
      context: params.context ?? {},
    });
  }

  /** Ingest a document into the knowledge base. */
  async ingest(req: IngestRequest): Promise<IngestResponse> {
    return this.request<IngestResponse>("POST", "/api/v1/ingest", req);
  }

  /** Fetch the full audit trace for a previous run. */
  async getAudit(requestId: string): Promise<AuditTrace> {
    return this.request<AuditTrace>(
      "GET",
      `/api/v1/audit/${encodeURIComponent(requestId)}`
    );
  }

  /** List available specialist agents. */
  async listAgents(): Promise<{ agents: Array<{ name: string; description: string }> }> {
    return this.request("GET", "/api/v1/agents");
  }

  async health(): Promise<{ status: string; version: string }> {
    return this.request("GET", "/api/v1/health");
  }

  private async request<T>(
    method: string,
    path: string,
    body?: unknown
  ): Promise<T> {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), this.timeoutMs);
    try {
      const resp = await this.fetchImpl(`${this.baseUrl}${path}`, {
        method,
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${this.token}`,
        },
        body: body !== undefined ? JSON.stringify(body) : undefined,
        signal: controller.signal,
      });
      const text = await resp.text();
      const parsed = text ? safeJsonParse(text) : null;
      if (!resp.ok) {
        throw new SentinelIQError(
          `SentinelIQ API ${resp.status}: ${resp.statusText}`,
          resp.status,
          parsed
        );
      }
      return parsed as T;
    } finally {
      clearTimeout(timer);
    }
  }
}

function safeJsonParse(text: string): unknown {
  try {
    return JSON.parse(text);
  } catch {
    return text;
  }
}

// ─── Example usage ──────────────────────────────────────────────────────
// const client = new SentinelIQClient({
//   baseUrl: "https://siq.internal.example.com",
//   token: process.env.SIQ_TOKEN!,
// });
// const result = await client.query({
//   query: "Summarize our refund policy and flag any GDPR concerns.",
//   tenantId: "acme-corp",
// });
// console.log(result.answer);
