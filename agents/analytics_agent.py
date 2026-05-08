"""
SentinelIQ — Analytics Agent.

Translates natural-language questions about business metrics into SQL,
executes against a read-only warehouse, and produces forecasts using a
simple PyTorch LSTM. Designed for safe, non-destructive analytics.
"""
from __future__ import annotations

import json
import re
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from agents.base import BaseAgent, Tool
from core.llm import ToolDefinition


ANALYTICS_SYSTEM_PROMPT = """\
You are SentinelIQ's Analytics Agent. You answer business questions by
querying the data warehouse and, when appropriate, generating forecasts.

You have access to these tables: {schema}

Workflow:
1. Use `run_sql` for read-only SELECT queries. Never DELETE, UPDATE, INSERT
   or DROP — these are blocked at the gateway anyway.
2. Use `forecast_timeseries` when the user asks for projections.
3. Summarize findings in plain language with concrete numbers.

Safety: queries are auto-LIMITed to 10,000 rows.
"""


class _LSTMForecaster(nn.Module):
    """Tiny PyTorch LSTM for univariate time series forecasting.

    Production deployments should use a heavier model (TFT, N-BEATS) or a
    foundation model like TimesFM. This is a real, working forecaster
    suitable for short horizons.
    """

    def __init__(self, hidden_size: int = 32, num_layers: int = 2) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=1, hidden_size=hidden_size, num_layers=num_layers,
            batch_first=True, dropout=0.1,
        )
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])


def _train_and_forecast(series: list[float], horizon: int, epochs: int = 200) -> list[float]:
    """Quick fit-then-forecast on a single series. CPU-friendly."""
    if len(series) < 8:
        # Too short for LSTM — fall back to last-value naive forecast
        return [series[-1]] * horizon

    arr = np.asarray(series, dtype=np.float32)
    mean, std = arr.mean(), arr.std() + 1e-6
    norm = (arr - mean) / std

    window = max(4, min(16, len(norm) // 4))
    X, y = [], []
    for i in range(len(norm) - window):
        X.append(norm[i:i + window])
        y.append(norm[i + window])
    X_t = torch.tensor(np.asarray(X), dtype=torch.float32).unsqueeze(-1)
    y_t = torch.tensor(np.asarray(y), dtype=torch.float32).unsqueeze(-1)

    model = _LSTMForecaster()
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    loss_fn = nn.MSELoss()
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        pred = model(X_t)
        loss = loss_fn(pred, y_t)
        loss.backward()
        opt.step()

    model.eval()
    history = list(norm[-window:])
    forecast: list[float] = []
    with torch.inference_mode():
        for _ in range(horizon):
            inp = torch.tensor(history[-window:], dtype=torch.float32).view(1, -1, 1)
            nxt = model(inp).item()
            forecast.append(nxt)
            history.append(nxt)
    return [float(v * std + mean) for v in forecast]


class AnalyticsAgent(BaseAgent):
    name = "analytics"
    description = (
        "Answers business-metrics questions via read-only SQL against the "
        "warehouse, plus PyTorch LSTM forecasting for projections."
    )

    def __init__(
        self,
        sql_executor,  # callable: async (sql: str) -> list[dict]
        schema_description: str,
        llm=None,
    ) -> None:
        self.sql_executor = sql_executor
        self.schema = schema_description
        super().__init__(llm=llm)

    def system_prompt(self, context: dict[str, Any]) -> str:
        return ANALYTICS_SYSTEM_PROMPT.format(schema=self.schema)

    def _register_tools(self) -> None:
        async def run_sql(args: dict[str, Any]) -> str:
            sql = args["sql"].strip().rstrip(";")
            if not re.match(r"(?is)^\s*(select|with)\b", sql):
                return json.dumps({
                    "error": "Only SELECT/WITH queries allowed.",
                })
            forbidden = ["insert", "update", "delete", "drop", "alter",
                         "truncate", "grant", "revoke", "create"]
            lowered = sql.lower()
            for kw in forbidden:
                if re.search(rf"\b{kw}\b", lowered):
                    return json.dumps({"error": f"Forbidden keyword: {kw}"})
            if " limit " not in lowered:
                sql = f"{sql} LIMIT 10000"
            try:
                rows = await self.sql_executor(sql)
                # Cap returned rows in the LLM context
                return json.dumps({
                    "row_count": len(rows),
                    "rows": rows[:200],
                    "truncated": len(rows) > 200,
                }, default=str)
            except Exception as exc:
                return json.dumps({"error": str(exc)})

        async def forecast_timeseries(args: dict[str, Any]) -> str:
            series = args["values"]
            horizon = int(args.get("horizon", 12))
            if not series:
                return json.dumps({"error": "Empty series"})
            try:
                forecast = _train_and_forecast(series, horizon)
                return json.dumps({
                    "horizon": horizon,
                    "forecast": forecast,
                    "model": "LSTM(2x32)",
                })
            except Exception as exc:
                return json.dumps({"error": str(exc)})

        self.add_tool(Tool(
            definition=ToolDefinition(
                name="run_sql",
                description="Run a read-only SQL query against the warehouse.",
                parameters={
                    "type": "object",
                    "properties": {"sql": {"type": "string"}},
                    "required": ["sql"],
                },
            ),
            handler=run_sql,
        ))
        self.add_tool(Tool(
            definition=ToolDefinition(
                name="forecast_timeseries",
                description=(
                    "Forecast future values of a univariate time series "
                    "using a PyTorch LSTM. Use after fetching historical "
                    "values via run_sql."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "values": {
                            "type": "array",
                            "items": {"type": "number"},
                            "description": "Historical values, ordered.",
                        },
                        "horizon": {
                            "type": "integer",
                            "description": "Number of periods to forecast.",
                        },
                    },
                    "required": ["values"],
                },
            ),
            handler=forecast_timeseries,
        ))
