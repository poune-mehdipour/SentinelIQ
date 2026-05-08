/**
 * SentinelIQ — React console component.
 *
 * Drop-in UI for submitting queries and inspecting the multi-agent execution.
 * Designed for an internal "operator console" page.
 */
import React, { useState, useCallback } from "react";
import {
  SentinelIQClient,
  QueryResponse,
  AgentResult,
  SentinelIQError,
} from "./sdk";

interface ConsoleProps {
  client: SentinelIQClient;
  defaultTenant?: string;
}

const STATUS_COLOR: Record<string, string> = {
  completed: "text-emerald-600",
  failed: "text-red-600",
  safety_blocked: "text-amber-600",
};

export const SentinelIQConsole: React.FC<ConsoleProps> = ({
  client,
  defaultTenant = "default",
}) => {
  const [query, setQuery] = useState("");
  const [tenant, setTenant] = useState(defaultTenant);
  const [response, setResponse] = useState<QueryResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const submit = useCallback(async () => {
    if (!query.trim()) return;
    setLoading(true);
    setError(null);
    setResponse(null);
    try {
      const result = await client.query({ query, tenantId: tenant });
      setResponse(result);
    } catch (e) {
      if (e instanceof SentinelIQError) {
        setError(`${e.status}: ${e.message}`);
      } else if (e instanceof Error) {
        setError(e.message);
      } else {
        setError("Unknown error");
      }
    } finally {
      setLoading(false);
    }
  }, [client, query, tenant]);

  return (
    <div className="mx-auto max-w-4xl space-y-6 p-6 font-sans">
      <header>
        <h1 className="text-2xl font-semibold">SentinelIQ Console</h1>
        <p className="text-sm text-slate-500">
          Multi-agent enterprise intelligence
        </p>
      </header>

      <div className="space-y-3 rounded-lg border bg-white p-4 shadow-sm">
        <label className="block text-sm font-medium">Tenant</label>
        <input
          className="w-full rounded border px-3 py-2 text-sm"
          value={tenant}
          onChange={(e) => setTenant(e.target.value)}
        />
        <label className="block text-sm font-medium">Query</label>
        <textarea
          className="h-28 w-full rounded border px-3 py-2 text-sm"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="e.g. Summarize our data-retention policy and flag any GDPR risks."
        />
        <button
          className="rounded bg-slate-900 px-4 py-2 text-sm font-medium text-white disabled:opacity-50"
          onClick={submit}
          disabled={loading || !query.trim()}
        >
          {loading ? "Running…" : "Submit"}
        </button>
      </div>

      {error && (
        <div className="rounded border border-red-300 bg-red-50 p-3 text-sm text-red-800">
          {error}
        </div>
      )}

      {response && <ResultView result={response} />}
    </div>
  );
};

const ResultView: React.FC<{ result: QueryResponse }> = ({ result }) => (
  <div className="space-y-4">
    <div className="rounded-lg border bg-white p-4 shadow-sm">
      <div className="flex items-baseline justify-between">
        <h2 className="text-lg font-semibold">Answer</h2>
        <span
          className={`text-xs font-mono ${STATUS_COLOR[result.status] ?? "text-slate-500"}`}
        >
          {result.status} · {result.duration_ms}ms
        </span>
      </div>
      <div className="mt-2 whitespace-pre-wrap text-sm text-slate-800">
        {result.answer}
      </div>
    </div>

    {result.safety && (
      <div className="rounded-lg border bg-white p-4 text-sm shadow-sm">
        <h3 className="mb-2 font-semibold">Safety screen</h3>
        <div>Allowed: {result.safety.allowed ? "yes" : "no"}</div>
        <div>Top category: {result.safety.top_category}</div>
        <div>Risk score: {result.safety.risk_score.toFixed(3)}</div>
      </div>
    )}

    {result.plan.length > 0 && (
      <div className="rounded-lg border bg-white p-4 text-sm shadow-sm">
        <h3 className="mb-2 font-semibold">Plan</h3>
        <ol className="list-decimal space-y-1 pl-5">
          {result.plan.map((step, i) => (
            <li key={i}>
              <span className="font-mono text-xs">{step.agent}</span>{" "}
              — {step.subtask}
            </li>
          ))}
        </ol>
      </div>
    )}

    <div className="space-y-3">
      {result.agents.map((a, i) => (
        <AgentCard key={i} agent={a} />
      ))}
    </div>

    <div className="rounded-lg border bg-white p-4 text-xs shadow-sm">
      <h3 className="mb-2 font-semibold">Request</h3>
      <code className="font-mono text-slate-600">{result.request_id}</code>
    </div>
  </div>
);

const AgentCard: React.FC<{ agent: AgentResult }> = ({ agent }) => (
  <div className="rounded-lg border bg-white p-4 text-sm shadow-sm">
    <div className="flex items-baseline justify-between">
      <h3 className="font-semibold">{agent.agent}</h3>
      <span
        className={`text-xs font-mono ${
          agent.success ? "text-emerald-600" : "text-red-600"
        }`}
      >
        {agent.success ? "OK" : "FAILED"} · {agent.iterations} iter ·{" "}
        {agent.duration_ms}ms
      </span>
    </div>
    <pre className="mt-2 whitespace-pre-wrap text-xs text-slate-700">
      {agent.output || agent.error}
    </pre>
  </div>
);
