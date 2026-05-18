"""Agent entrypoint: prompts the user, asks Gemini to pick MCP tools, executes them."""
from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from throttle import throttle_async as _throttle

ROOT = Path(__file__).parent
load_dotenv(ROOT / ".env")

MODEL = "gemini-2.5-flash-lite"
MAX_TOOL_ITERS = 20
MAX_MALFORMED_RETRIES = 3
MAX_RATE_LIMIT_RETRIES = 5
RATE_LIMIT_FALLBACK_DELAY = 30.0  # used when the 429 response doesn't include a retry hint
MAX_TOOL_RESULT_CHARS = 4000  # cap on what each tool result contributes to conversation history

SYSTEM_INSTRUCTION = (
    "You are a capable, proactive assistant. The user will give short, high-level "
    "prompts — interpret them generously and aim for a thorough, well-presented "
    "result without asking the user to re-specify.\n\n"
    "You have MCP tools for web search (gemini_search), workspace file CRUD, and a "
    "library of dashboard prefab components. When the user asks for a dashboard, "
    "report, or any visual artifact, PREFER render_dashboard — it builds the whole "
    "page from a JSON spec in a single call. Save it into the workspace with a "
    "descriptive .html filename via save_as. render_dashboard's docstring lists "
    "every supported component type (kpi_card, line_chart, bar_chart, table, "
    "progress, ring, h1/h3/text/muted, badge, checkbox, row/column, card, tabs, "
    "raw) — call it directly with a JSON spec rather than enumerating prefabs "
    "first.\n\n"
    "When the task needs fresh real-world data (prices, news, facts), call "
    "gemini_search first, then synthesize the result into the artifact. Chain tools "
    "freely; only stop calling tools when you have a complete answer for the user."
)

# JSON Schema keywords that Gemini's function-declaration schema does not accept.
_DROP_KEYWORDS = frozenset({"definitions", "$schema", "default", "additionalProperties", "$defs"})


def _strip_unsupported(schema):
    """Recursively drop JSON Schema keywords Gemini's tool schema rejects."""
    if isinstance(schema, dict):
        return {k: _strip_unsupported(v) for k, v in schema.items() if k not in _DROP_KEYWORDS}
    if isinstance(schema, list):
        return [_strip_unsupported(v) for v in schema]
    return schema


def _to_plain(obj):
    """Convert proto Struct / dataclass-ish objects from Gemini into plain Python."""
    if hasattr(obj, "items"):
        return {k: _to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_plain(v) for v in obj]
    return obj


def _retry_delay_from_error(err: Exception) -> float | None:
    """Pull the server-suggested retry seconds out of a 429 error, if present."""
    details = getattr(err, "details", None)
    if isinstance(details, dict):
        for item in details.get("error", {}).get("details", []) or []:
            if item.get("@type", "").endswith("RetryInfo"):
                delay = item.get("retryDelay", "")
                if isinstance(delay, str) and delay.endswith("s"):
                    try:
                        return float(delay[:-1])
                    except ValueError:
                        pass
    return None


async def _generate_with_retry(client, contents, config):
    """Call Gemini with throttle + 429 backoff. Returns the response or raises."""
    last_err: Exception | None = None
    for attempt in range(MAX_RATE_LIMIT_RETRIES):
        await _throttle()
        try:
            return client.models.generate_content(model=MODEL, contents=contents, config=config)
        except Exception as e:
            status = getattr(e, "code", None) or getattr(e, "status_code", None)
            msg = str(e)
            is_rate_limit = status == 429 or "RESOURCE_EXHAUSTED" in msg or "429" in msg
            if not is_rate_limit:
                raise
            last_err = e
            wait = _retry_delay_from_error(e)
            if wait is None:
                wait = RATE_LIMIT_FALLBACK_DELAY * (2 ** attempt)
            print(f"  (rate-limited; sleeping {wait:.1f}s before retry {attempt + 1}/{MAX_RATE_LIMIT_RETRIES})")
            await asyncio.sleep(wait)
    raise last_err if last_err else RuntimeError("rate-limit retries exhausted")


def _extract_text(call_result) -> str:
    """Flatten an MCP CallToolResult.content list into a single string."""
    parts = []
    for block in getattr(call_result, "content", []) or []:
        text = getattr(block, "text", None)
        if text is not None:
            parts.append(text)
        else:
            parts.append(str(block))
    return "\n".join(parts).strip()


async def run() -> None:
    api_key = os.environ.get("gemini_api")
    if not api_key:
        print("error: gemini_api missing from .env", file=sys.stderr)
        return

    server_params = StdioServerParameters(
        command=sys.executable,
        args=[str(ROOT / "server.py")],
    )

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tool_list = await session.list_tools()

            function_decls = []
            for t in tool_list.tools:
                params = _strip_unsupported(t.inputSchema or {"type": "object", "properties": {}})
                function_decls.append(types.FunctionDeclaration(
                    name=t.name,
                    description=t.description or "",
                    parameters=params,
                ))
            gemini_tools = [types.Tool(function_declarations=function_decls)]
            print(f"connected to MCP server — {len(function_decls)} tools available")
            print("type your prompt; ':quit' (or Ctrl-D) exits and stops the dashboard server")

            client = genai.Client(api_key=api_key)
            config = types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                tools=gemini_tools,
                max_output_tokens=32768,
                # Disable internal "thinking" — keeps the full output budget for actual
                # text / function-call emission, which is what gets truncated on big
                # render_dashboard payloads and triggers MALFORMED_FUNCTION_CALL.
                thinking_config=types.ThinkingConfig(thinking_budget=0),
            )
            contents: list = []

            while True:
                try:
                    user_prompt = input("\nyou> ").strip()
                except (EOFError, KeyboardInterrupt):
                    print()
                    return
                if not user_prompt:
                    continue
                if user_prompt in (":quit", ":q", ":exit"):
                    return

                contents.append(types.Content(role="user", parts=[types.Part(text=user_prompt)]))

                malformed = 0
                for step in range(MAX_TOOL_ITERS):
                    try:
                        resp = await _generate_with_retry(client, contents, config)
                    except Exception as e:
                        print(f"gemini error: {e}", file=sys.stderr)
                        break

                    candidate = resp.candidates[0] if resp.candidates else None
                    parts = (candidate.content.parts if candidate and candidate.content else None) or []

                    fn_calls = [p.function_call for p in parts if getattr(p, "function_call", None)]
                    text_parts = [p.text for p in parts if getattr(p, "text", None)]

                    if not fn_calls and not text_parts:
                        fr = getattr(candidate, "finish_reason", None) if candidate else None
                        fr_name = getattr(fr, "name", str(fr))
                        pf = getattr(resp, "prompt_feedback", None)

                        # Terminal: content was blocked or budget exhausted. Retrying with
                        # the same input won't change anything — surface and end the turn.
                        if fr_name in {"SAFETY", "RECITATION", "PROHIBITED_CONTENT",
                                       "SPII", "BLOCKLIST", "LANGUAGE", "IMAGE_SAFETY",
                                       "IMAGE_PROHIBITED_CONTENT", "IMAGE_RECITATION"}:
                            print(f"\nerror: response blocked ({fr_name})", file=sys.stderr)
                            if pf:
                                print(f"  prompt_feedback: {pf}", file=sys.stderr)
                            break
                        if fr_name == "MAX_TOKENS":
                            print(
                                "\nerror: model hit MAX_TOKENS while generating output. "
                                "Try asking for a smaller artifact (e.g., fewer dashboard sections) "
                                "or break the request into multiple prompts.",
                                file=sys.stderr,
                            )
                            break
                        if fr_name == "STOP":
                            print("\nassistant> (no further output)")
                            break

                        # Recoverable (MALFORMED_FUNCTION_CALL, OTHER, UNEXPECTED_TOOL_CALL):
                        # nudge the model and retry, counting against the malformed budget.
                        print(f"  (empty response — finish_reason={fr_name}; nudging and retrying)")
                        contents.append(types.Content(
                            role="user",
                            parts=[types.Part(text=(
                                f"Your previous response had no usable output "
                                f"(finish_reason={fr_name}). If you were calling a tool, the "
                                "arguments were likely too large or malformed JSON. Retry with "
                                "smaller, well-formed arguments, or split the work across "
                                "multiple tool calls."
                            ))],
                        ))
                        malformed += 1
                        if malformed >= MAX_MALFORMED_RETRIES:
                            print("error: model returned no usable output after retries", file=sys.stderr)
                            break
                        continue
                    malformed = 0

                    if not fn_calls:
                        print("\nassistant>", "\n".join(text_parts).strip())
                        contents.append(types.Content(role="model", parts=parts))
                        break

                    if text_parts:
                        print("\nassistant>", "\n".join(text_parts).strip())

                    contents.append(types.Content(role="model", parts=parts))

                    response_parts = []
                    saved_urls: list[str] = []
                    for call in fn_calls:
                        name = call.name
                        args = _to_plain(call.args) if call.args else {}
                        arg_preview = ", ".join(f"{k}=…" for k in args)
                        print(f"  → {name}({arg_preview})")
                        try:
                            result = await session.call_tool(name, args)
                            output = _extract_text(result)
                        except Exception as e:
                            output = f"tool error: {e}"
                        for line in output.splitlines():
                            line = line.strip()
                            if line.startswith("view at: "):
                                saved_urls.append(line[len("view at: "):])
                        if len(output) > MAX_TOOL_RESULT_CHARS:
                            stored = (
                                output[:MAX_TOOL_RESULT_CHARS]
                                + f"\n... [truncated; {len(output) - MAX_TOOL_RESULT_CHARS} more chars omitted to stay within token budget]"
                            )
                        else:
                            stored = output
                        response_parts.append(types.Part.from_function_response(
                            name=name,
                            response={"result": stored},
                        ))
                    contents.append(types.Content(role="user", parts=response_parts))

                    if saved_urls:
                        msg = f"Done. View at: {saved_urls[-1]}"
                        print(f"\nassistant> {msg}")
                        contents.append(types.Content(role="model", parts=[types.Part(text=msg)]))
                        break
                else:
                    print(f"stopped: reached MAX_TOOL_ITERS ({MAX_TOOL_ITERS})", file=sys.stderr)


if __name__ == "__main__":
    asyncio.run(run())
