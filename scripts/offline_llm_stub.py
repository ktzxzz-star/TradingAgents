"""A keyless, offline OpenAI-compatible chat server for plumbing tests.

Why this exists
---------------
Every LLM provider the framework supports needs an API key, so there is no way
to exercise the full LangGraph run — analyst tool loops, the debate rounds, the
structured-output agents, report rendering — without one. This module stands up
a tiny ``/v1/chat/completions`` endpoint on localhost that speaks just enough of
the OpenAI wire format to drive that graph to completion.

Point the framework at it with the ``openai_compatible`` provider, which is
already keyless (``key_optional=True`` in
``tradingagents.llm_clients.openai_client.OPENAI_COMPATIBLE_PROVIDERS``)::

    llm_provider = "openai_compatible"
    backend_url  = "http://127.0.0.1:<port>/v1"

THE RESPONSES ARE NOT MODEL OUTPUT. Text is a fixed placeholder and structured
fields are synthesized from the requested JSON Schema. This validates that the
wiring works; it says nothing whatsoever about any instrument. Never read a
run against this stub as analysis.

Behaviour, which mirrors what the pipeline asks for on the wire:

* A single bound tool -> always a ``tool_calls`` reply. This is the structured
  output shape: ``with_structured_output`` binds the schema as one tool, and
  ``LocalCompatibleChatOpenAI`` deliberately sends no ``tool_choice``.
* Several bound tools (an analyst's ``bind_tools``) -> one tool call per round,
  walking the bound list in order, then plain text once every tool has been
  called. Answering only the first tool would leave most of the data layer
  unexercised, which is the whole point of the harness.
* ``response_format`` of type ``json_schema`` -> reply with JSON content.
* otherwise -> plain text.

Call :func:`configure` before serving so synthesized tool arguments carry a real
ticker and date. Tools like ``get_indicators`` parse their arguments, so without
it they receive placeholder prose and fail instead of reading the seeded cache.
"""

from __future__ import annotations

import argparse
import json
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# Stamped into every generated string so synthetic text is obvious wherever it
# surfaces — terminal output, saved reports, the markdown memory log.
MARKER = "[SYNTHETIC — offline stub, not model output]"

PLACEHOLDER_TEXT = (
    f"{MARKER}\n\n"
    "This paragraph was emitted by a local stub server, not a language model. "
    "It exists so the agent graph has a well-formed assistant turn to consume. "
    "It contains no analysis, no market view, and no reasoning about any "
    "instrument. Any ticker, direction, or number appearing in this run is a "
    "fixture value chosen for determinism."
)

# When an enum offers a neutral option, take it: a synthetic run must not render
# as a directional recommendation. Matched case-insensitively against the
# enum's values (PortfolioRating.HOLD == "Hold", SentimentBand.NEUTRAL, ...).
_NEUTRAL_PREFERENCE = ("hold", "neutral", "mixed", "medium")

# Buy-side ordering, selectable only so the buy branches of the reporting layer
# (the spot-setup section in particular) can be exercised. Never the default: a
# synthetic run must not render as a directional call unless someone explicitly
# asked for that shape.
_BUY_PREFERENCE = ("buy", "bullish", "overweight", "high")

_ENUM_PREFERENCE = _NEUTRAL_PREFERENCE


def set_enum_bias(bias: str) -> None:
    """Choose which enum members synthesized values prefer.

    ``"neutral"`` (default) or ``"buy"``. Anything else is rejected rather than
    silently ignored — a typo here would quietly change what every report says.
    """
    global _ENUM_PREFERENCE
    if bias == "neutral":
        _ENUM_PREFERENCE = _NEUTRAL_PREFERENCE
    elif bias == "buy":
        _ENUM_PREFERENCE = _BUY_PREFERENCE
    else:
        raise ValueError(f"unknown enum bias {bias!r}; expected 'neutral' or 'buy'")

# Argument values for tool parameters the real tools actually parse. A date
# field filled with placeholder prose makes ``get_indicators`` raise instead of
# reading the seeded OHLCV cache, so the harness would report success while
# testing none of the data layer. Populated by ``configure``.
ARG_HINTS: dict[str, object] = {}

# Per-tool overrides, for parameters whose name collides across tools with
# different vocabularies — ``indicator`` means an OHLCV statistic to
# ``get_indicators`` but a FRED series to ``get_macro_indicators``.
TOOL_ARG_HINTS: dict[str, dict[str, object]] = {
    "get_macro_indicators": {"indicator": "cpi"},
    "get_prediction_markets": {"topic": "Fed rate cut"},
}


def configure(ticker: str, curr_date: str, look_back_days: int = 30) -> None:
    """Set the argument values synthesized tool calls should carry."""
    from datetime import date, timedelta

    start = (date.fromisoformat(curr_date) - timedelta(days=look_back_days)).isoformat()
    ARG_HINTS.update(
        {
            "symbol": ticker,
            "ticker": ticker,
            "curr_date": curr_date,
            "end_date": curr_date,
            "start_date": start,
            "indicator": "rsi",
            "look_back_days": look_back_days,
            "limit": 5,
        }
    )


def _resolve(schema: dict, defs: dict) -> dict:
    """Follow a local ``$ref`` (Pydantic v2 emits nested enums/models as refs)."""
    seen = 0
    while isinstance(schema, dict) and "$ref" in schema and seen < 10:
        ref = schema["$ref"]
        name = ref.rsplit("/", 1)[-1]
        schema = defs.get(name, {})
        seen += 1
    return schema if isinstance(schema, dict) else {}


def _pick_enum(values: list):
    """Pick an enum member matching the configured bias (neutral by default)."""
    for wanted in _ENUM_PREFERENCE:
        for v in values:
            if isinstance(v, str) and v.strip().lower() == wanted:
                return v
    for wanted in _ENUM_PREFERENCE:
        for v in values:
            if isinstance(v, str) and wanted in v.strip().lower():
                return v
    return values[0] if values else None


def _number_in_range(schema: dict, integral: bool):
    """A value satisfying any ``minimum``/``maximum`` the schema declares.

    The sentiment schema constrains ``overall_score`` to ``ge=0.0, le=10.0``, so
    ignoring bounds would fail Pydantic validation. Midpoint when both bounds
    exist, which also happens to be the neutral point on that scale.
    """
    lo = schema.get("minimum", schema.get("exclusiveMinimum"))
    hi = schema.get("maximum", schema.get("exclusiveMaximum"))
    if lo is not None and hi is not None:
        value = (float(lo) + float(hi)) / 2
    elif lo is not None:
        value = float(lo) + 1
    elif hi is not None:
        value = float(hi) - 1
    else:
        value = 0
    return int(value) if integral else round(float(value), 2)


def _hint_for(name: str | None, tool: str | None, schema: dict):
    """A configured value for parameter ``name``, or ``_NO_HINT``.

    Skipped when the schema constrains the field to an enum the hint is not a
    member of, so a hint can never produce an invalid value.
    """
    if not name:
        return _NO_HINT
    scoped = TOOL_ARG_HINTS.get(tool or "", {})
    if name in scoped:
        value = scoped[name]
    elif name in ARG_HINTS:
        value = ARG_HINTS[name]
    else:
        return _NO_HINT
    enum = schema.get("enum")
    if isinstance(enum, list) and value not in enum:
        return _NO_HINT
    return value


_NO_HINT = object()


def synth(
    schema: dict,
    defs: dict | None = None,
    depth: int = 0,
    *,
    name: str | None = None,
    tool: str | None = None,
):
    """Build a minimal value satisfying ``schema``.

    Deliberately conservative: nullable fields become ``null`` rather than an
    invented number, so a synthetic run never renders a plausible-looking price
    target or stop-loss. ``name``/``tool`` let configured argument hints win for
    the parameters real tools parse.
    """
    if not isinstance(schema, dict):
        return None
    if defs is None:
        defs = schema.get("$defs") or schema.get("definitions") or {}
    schema = _resolve(schema, defs)
    if depth > 8:
        return None

    hint = _hint_for(name, tool, schema)
    if hint is not _NO_HINT:
        return hint

    if "enum" in schema and isinstance(schema["enum"], list):
        return _pick_enum(schema["enum"])
    if "const" in schema:
        return schema["const"]

    for key in ("anyOf", "oneOf"):
        options = schema.get(key)
        if isinstance(options, list) and options:
            # ``float | None`` arrives as [number, null]; choose null.
            for option in options:
                if _resolve(option, defs).get("type") == "null":
                    return None
            return synth(options[0], defs, depth + 1, name=name, tool=tool)
    if isinstance(schema.get("allOf"), list) and schema["allOf"]:
        return synth(schema["allOf"][0], defs, depth + 1, name=name, tool=tool)

    stype = schema.get("type")
    if isinstance(stype, list):
        stype = next((t for t in stype if t != "null"), "string")

    if stype == "object" or "properties" in schema:
        props = schema.get("properties") or {}
        return {
            key: synth(sub, defs, depth + 1, name=key, tool=tool)
            for key, sub in props.items()
        }
    if stype == "array":
        item = schema.get("items") or {}
        count = max(1, int(schema.get("minItems") or 1))
        return [synth(item, defs, depth + 1, tool=tool) for _ in range(count)]
    if stype == "boolean":
        return False
    if stype == "integer":
        return _number_in_range(schema, integral=True)
    if stype == "number":
        return _number_in_range(schema, integral=False)
    if stype == "null":
        return None
    return PLACEHOLDER_TEXT


def _choose_tool(tools: list, tool_choice, rounds_done: int) -> dict | None:
    """The tool to answer with, or ``None`` to end the loop with text.

    A forced ``tool_choice`` always wins. A single bound tool is a structured
    output call, which is one-shot and must always be answered. Otherwise walk
    the bound tools in order, one per round: ``rounds_done`` counts the tool
    messages already in history, and each round appends exactly one, so the
    index strictly increases and the analyst falls through to text once every
    tool has run.
    """
    if not tools:
        return None
    if isinstance(tool_choice, dict):
        wanted = (tool_choice.get("function") or {}).get("name")
        for tool in tools:
            if (tool.get("function") or {}).get("name") == wanted:
                return tool
        return None
    if len(tools) == 1:
        return tools[0]
    return tools[rounds_done] if rounds_done < len(tools) else None


def build_reply(body: dict) -> dict:
    """Assistant message for one chat-completions request."""
    messages = body.get("messages") or []
    tools = body.get("tools") or []
    response_format = body.get("response_format") or {}

    rounds_done = sum(
        1 for m in messages if isinstance(m, dict) and m.get("role") == "tool"
    )

    if response_format.get("type") == "json_schema":
        schema = (response_format.get("json_schema") or {}).get("schema") or {}
        return {
            "role": "assistant",
            "content": json.dumps(synth(schema), indent=2),
        }, "stop"

    tool = _choose_tool(tools, body.get("tool_choice"), rounds_done)
    if tool is not None:
        fn = tool.get("function") or {}
        name = fn.get("name") or "unknown"
        args = synth(fn.get("parameters") or {}, tool=name)
        return {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": f"call_{uuid.uuid4().hex[:16]}",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args)},
                }
            ],
        }, "tool_calls"

    return {"role": "assistant", "content": PLACEHOLDER_TEXT}, "stop"


def _completion(model: str, message: dict, finish_reason: str) -> dict:
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
        "object": "chat.completion",
        # Fixed so repeated runs diff cleanly; nothing consumes the timestamp.
        "created": 0,
        "model": model,
        "choices": [
            {"index": 0, "message": message, "finish_reason": finish_reason}
        ],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    # Per-request logging would bury the pipeline's own output.
    def log_message(self, *args):  # noqa: D102
        pass

    def _send(self, payload: dict, status: int = 200) -> None:
        raw = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):  # noqa: N802 — BaseHTTPRequestHandler's naming
        if self.path.rstrip("/").endswith("/models"):
            self._send(
                {
                    "object": "list",
                    "data": [
                        {
                            "id": "offline-stub",
                            "object": "model",
                            "created": 0,
                            "owned_by": "offline-stub",
                        }
                    ],
                }
            )
            return
        self._send({"error": {"message": f"unsupported path {self.path}"}}, 404)

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError as exc:
            self._send({"error": {"message": f"bad JSON: {exc}"}}, 400)
            return

        if not self.path.rstrip("/").endswith("/chat/completions"):
            self._send({"error": {"message": f"unsupported path {self.path}"}}, 404)
            return

        message, finish_reason = build_reply(body)
        payload = _completion(body.get("model") or "offline-stub", message, finish_reason)

        if body.get("stream"):
            self._send_stream(payload, message, finish_reason)
            return
        self._send(payload)

    def _send_stream(self, payload: dict, message: dict, finish_reason: str) -> None:
        """Single-chunk SSE. ``invoke()`` is non-streaming, but a caller that
        flips ``streaming=True`` should still work rather than hang."""
        delta = {"role": "assistant"}
        if message.get("content") is not None:
            delta["content"] = message["content"]
        if message.get("tool_calls"):
            delta["tool_calls"] = [
                {"index": i, **tc} for i, tc in enumerate(message["tool_calls"])
            ]
        chunk = {
            "id": payload["id"],
            "object": "chat.completion.chunk",
            "created": 0,
            "model": payload["model"],
            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
        }
        done = {
            "id": payload["id"],
            "object": "chat.completion.chunk",
            "created": 0,
            "model": payload["model"],
            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
        }
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        for event in (chunk, done):
            self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")
        self.close_connection = True


def serve(port: int = 0) -> tuple[ThreadingHTTPServer, str]:
    """Start the stub on a daemon thread; return the server and its base URL.

    ``port=0`` lets the OS pick a free port, so concurrent runs don't collide.
    """
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{server.server_port}/v1"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8099)
    args = parser.parse_args()
    server, base_url = serve(args.port)
    print(f"{MARKER}\nOpenAI-compatible stub listening on {base_url}")
    print("Configure:  llm_provider=openai_compatible  backend_url=" + base_url)
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        server.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
