"""MCP server: web search (Gemini grounded), file CRUD, dashboard prefab components."""
from __future__ import annotations

import json
import os
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from dotenv import load_dotenv
from fastmcp import FastMCP
from google import genai
from google.genai import types

from throttle import throttle_sync as _throttle_gemini  # shared cross-process throttle

load_dotenv(Path(__file__).parent / ".env")

mcp = FastMCP("assignment4")

WORKSPACE = Path(__file__).parent / "workspace"
WORKSPACE.mkdir(exist_ok=True)

_SERVER_LOCK = threading.Lock()
_SERVER_PORT: int | None = None


class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, format, *args):  # silence stderr access logs
        pass


def _ensure_http_server(preferred_port: int = 8765) -> int:
    """Start a daemon HTTP server serving WORKSPACE on first call. Idempotent."""
    global _SERVER_PORT
    with _SERVER_LOCK:
        if _SERVER_PORT is not None:
            return _SERVER_PORT
        handler = partial(_QuietHandler, directory=str(WORKSPACE))
        for port in [preferred_port, 0]:  # 0 = OS-assigned fallback
            try:
                httpd = ThreadingHTTPServer(("127.0.0.1", port), handler)
                break
            except OSError:
                continue
        else:
            raise RuntimeError("could not bind an HTTP port")
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        _SERVER_PORT = httpd.server_address[1]
        return _SERVER_PORT


def _safe_path(name: str) -> Path:
    p = (WORKSPACE / name).resolve()
    root = WORKSPACE.resolve()
    if p != root and root not in p.parents:
        raise ValueError(f"path escapes workspace: {name}")
    return p


# ---------- 1) Internet search (Gemini grounded) ----------

@mcp.tool
def gemini_search(query: str) -> str:
    """Search the web using Gemini's grounded Google Search and return a synthesized
    answer with source citations. Use for any question that needs fresh, real-world
    information (stock prices, news, facts, etc)."""
    api_key = os.environ.get("gemini_api")
    if not api_key:
        return "error: gemini_api missing from .env"
    _throttle_gemini()
    client = genai.Client(api_key=api_key)
    resp = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=query,
        config=types.GenerateContentConfig(
            tools=[types.Tool(google_search=types.GoogleSearch())],
        ),
    )
    text = resp.text or ""
    try:
        chunks = resp.candidates[0].grounding_metadata.grounding_chunks or []
        cites = [f"- {c.web.title}: {c.web.uri}" for c in chunks if getattr(c, "web", None)]
        if cites:
            text += "\n\nSources:\n" + "\n".join(cites)
    except Exception:
        pass
    return text


# ---------- 2) File CRUD (sandboxed to ./workspace) ----------

@mcp.tool
def list_files() -> list[str]:
    """List all files in the workspace directory."""
    return sorted(p.name for p in WORKSPACE.iterdir() if p.is_file())


@mcp.tool
def read_file(name: str) -> str:
    """Read the contents of a file from the workspace."""
    return _safe_path(name).read_text()


@mcp.tool
def create_file(name: str, content: str = "") -> str:
    """Create a new file in the workspace. Fails if it already exists.
    Prefer writing the FULL content in this single call rather than splitting
    across multiple appends — fewer round-trips."""
    p = _safe_path(name)
    if p.exists():
        return f"error: file already exists: {name}"
    p.write_text(content)
    return f"created: {name} ({len(content)} chars)"


@mcp.tool
def update_file(name: str, content: str) -> str:
    """Overwrite a file's contents in the workspace."""
    p = _safe_path(name)
    p.write_text(content)
    return f"updated: {name} ({len(content)} chars)"


@mcp.tool
def append_file(name: str, content: str) -> str:
    """Append content to an existing file in the workspace."""
    p = _safe_path(name)
    with p.open("a") as f:
        f.write(content)
    return f"appended {len(content)} chars to: {name}"


@mcp.tool
def delete_file(name: str) -> str:
    """Delete a file from the workspace."""
    _safe_path(name).unlink()
    return f"deleted: {name}"


# ---------- 3) Dashboard prefab components ----------
#
# The HTML for each component lives in a plain `_xxx_html(...)` helper so that
# both the individual @mcp.tool wrappers AND the bulk `render_dashboard` tool
# share the same source of truth.

# ----- plain HTML helpers (used by tool wrappers AND render_dashboard) -----

def _kpi_card_html(label: str, value: str, delta: str = "") -> str:
    delta_html = f'<div class="delta">{delta}</div>' if delta else ""
    return (
        f'<div class="kpi"><div class="label">{label}</div>'
        f'<div class="value">{value}</div>{delta_html}</div>'
    )


def _line_chart_html(title: str, labels: list, series: list, chart_id: str) -> str:
    datasets = [
        {"label": s["name"], "data": s["data"], "fill": False, "tension": 0.25}
        for s in series
    ]
    cfg = {
        "type": "line",
        "data": {"labels": labels, "datasets": datasets},
        "options": {"plugins": {"title": {"display": True, "text": title}}},
    }
    return (
        f'<div class="chart"><canvas id="{chart_id}"></canvas></div>'
        f'<script>new Chart(document.getElementById("{chart_id}"), {json.dumps(cfg)});</script>'
    )


def _bar_chart_html(title: str, labels: list, series: list, chart_id: str) -> str:
    datasets = [{"label": s["name"], "data": s["data"]} for s in series]
    cfg = {
        "type": "bar",
        "data": {"labels": labels, "datasets": datasets},
        "options": {"plugins": {"title": {"display": True, "text": title}}},
    }
    return (
        f'<div class="chart"><canvas id="{chart_id}"></canvas></div>'
        f'<script>new Chart(document.getElementById("{chart_id}"), {json.dumps(cfg)});</script>'
    )


def _table_html(headers: list, rows: list) -> str:
    h = "".join(f"<th>{c}</th>" for c in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table><thead><tr>{h}</tr></thead><tbody>{body}</tbody></table>'


def _h1_html(text: str) -> str:
    return f'<h1 class="pf-h1">{text}</h1>'


def _h3_html(text: str) -> str:
    return f'<h3 class="pf-h3">{text}</h3>'


def _text_html(text: str) -> str:
    return f'<p class="pf-text">{text}</p>'


def _muted_html(text: str) -> str:
    return f'<span class="pf-muted">{text}</span>'


def _badge_html(text: str, variant: str = "default") -> str:
    v = variant if variant in {"default", "success", "warning", "danger", "info"} else "default"
    return f'<span class="pf-badge pf-badge-{v}">{text}</span>'


def _checkbox_html(label: str, checked: bool = False) -> str:
    c = "checked" if checked else ""
    return f'<label class="pf-checkbox"><input type="checkbox" disabled {c}><span>{label}</span></label>'


def _progress_html(value: float, total: float = 100, label: str = "") -> str:
    pct = 0.0 if not total else max(0.0, min(100.0, (value / total) * 100))
    label_html = f'<div class="pf-progress-label">{label} <span class="pf-muted">{pct:.0f}%</span></div>' if label else ""
    return (
        f'<div class="pf-progress">{label_html}'
        f'<div class="pf-progress-track"><div class="pf-progress-fill" style="width:{pct:.1f}%"></div></div>'
        f'</div>'
    )


def _ring_html(value: float, total: float = 100, label: str = "") -> str:
    pct = 0.0 if not total else max(0.0, min(100.0, (value / total) * 100))
    r = 36
    circ = 2 * 3.141592653589793 * r
    dash = circ * (pct / 100)
    label_html = f'<div class="pf-ring-label">{label}</div>' if label else ""
    return (
        f'<div class="pf-ring">'
        f'<svg viewBox="0 0 100 100" width="100" height="100">'
        f'<circle cx="50" cy="50" r="{r}" class="pf-ring-bg"/>'
        f'<circle cx="50" cy="50" r="{r}" class="pf-ring-fg" '
        f'stroke-dasharray="{dash:.2f} {circ:.2f}" transform="rotate(-90 50 50)"/>'
        f'<text x="50" y="55" text-anchor="middle" class="pf-ring-text">{pct:.0f}%</text>'
        f'</svg>{label_html}</div>'
    )


def _column_html(children_html: str, gap: int = 12) -> str:
    return f'<div class="pf-column" style="gap:{gap}px">{children_html}</div>'


def _row_html(children_html: str, gap: int = 12) -> str:
    return f'<div class="pf-row" style="gap:{gap}px">{children_html}</div>'


def _card_html(content_html: str, title: str = "") -> str:
    if title:
        inner = (
            f'<div class="pf-card-header"><div class="pf-card-title">{title}</div></div>'
            f'<div class="pf-card-content">{content_html}</div>'
        )
        return f'<div class="pf-card">{inner}</div>'
    return f'<div class="pf-card">{content_html}</div>'


def _card_header_html(content_html: str) -> str:
    return f'<div class="pf-card-header">{content_html}</div>'


def _card_title_html(text: str) -> str:
    return f'<div class="pf-card-title">{text}</div>'


def _card_content_html(content_html: str) -> str:
    return f'<div class="pf-card-content">{content_html}</div>'


def _tabs_html(tabs: list, group_id: str) -> str:
    nav, panes = [], []
    for i, t in enumerate(tabs):
        active = " active" if i == 0 else ""
        pane_id = f"{group_id}-{i}"
        nav.append(f'<button class="pf-tab-btn{active}" data-tab="{pane_id}">{t.get("label", "")}</button>')
        panes.append(f'<div class="pf-tab-pane{active}" id="{pane_id}">{t.get("content", "")}</div>')
    return (
        f'<div class="pf-tabs" data-group="{group_id}">'
        f'<div class="pf-tab-nav">{"".join(nav)}</div>'
        f'<div class="pf-tab-body">{"".join(panes)}</div>'
        f'</div>'
    )


# ----- thin @mcp.tool wrappers that delegate to the helpers -----

@mcp.tool
def make_kpi_card(label: str, value: str, delta: str = "") -> str:
    """Render a KPI card HTML snippet."""
    return _kpi_card_html(label, value, delta)


@mcp.tool
def make_line_chart(title: str, labels: list[str], series: list[dict], chart_id: str = "lineChart") -> str:
    """Render a Chart.js line chart HTML snippet. `series` is a list of
    {"name": str, "data": list[number]} objects."""
    return _line_chart_html(title, labels, series, chart_id)


@mcp.tool
def make_bar_chart(title: str, labels: list[str], series: list[dict], chart_id: str = "barChart") -> str:
    """Render a Chart.js bar chart HTML snippet. `series` is a list of
    {"name": str, "data": list[number]} objects."""
    return _bar_chart_html(title, labels, series, chart_id)


@mcp.tool
def make_table(headers: list[str], rows: list[list[str]]) -> str:
    """Render an HTML table from headers and rows."""
    return _table_html(headers, rows)


@mcp.tool
def make_h1(text: str) -> str:
    """Large page heading."""
    return _h1_html(text)


@mcp.tool
def make_h3(text: str) -> str:
    """Subheading."""
    return _h3_html(text)


@mcp.tool
def make_text(text: str) -> str:
    """Plain paragraph text."""
    return _text_html(text)


@mcp.tool
def make_muted(text: str) -> str:
    """Muted/secondary inline text."""
    return _muted_html(text)


@mcp.tool
def make_badge(text: str, variant: str = "default") -> str:
    """Small inline pill. variant: default | success | warning | danger | info."""
    return _badge_html(text, variant)


@mcp.tool
def make_checkbox(label: str, checked: bool = False) -> str:
    """Display-only labeled checkbox."""
    return _checkbox_html(label, checked)


@mcp.tool
def make_progress(value: float, total: float = 100, label: str = "") -> str:
    """Horizontal progress bar from 0..total."""
    return _progress_html(value, total, label)


@mcp.tool
def make_ring(value: float, total: float = 100, label: str = "") -> str:
    """Circular progress ring (SVG) from 0..total."""
    return _ring_html(value, total, label)


@mcp.tool
def make_column(items: list[str], gap: int = 12) -> str:
    """Vertical stack of HTML snippets."""
    return _column_html("".join(items), gap)


@mcp.tool
def make_row(items: list[str], gap: int = 12) -> str:
    """Horizontal row of HTML snippets (wraps on small screens)."""
    return _row_html("".join(items), gap)


@mcp.tool
def make_card_title(text: str) -> str:
    """Card title — typically placed inside a card header."""
    return _card_title_html(text)


@mcp.tool
def make_card_header(content: str) -> str:
    """Header region of a card. Pass HTML (e.g. a card_title plus a badge)."""
    return _card_header_html(content)


@mcp.tool
def make_card_content(content: str) -> str:
    """Body region of a card. Pass any inner HTML."""
    return _card_content_html(content)


@mcp.tool
def make_card(content: str, title: str = "") -> str:
    """Container card. For simple cases pass `title` plus `content` HTML.
    For richer structure, build header/content with make_card_header /
    make_card_title / make_card_content and concatenate them, then pass the
    combined HTML as `content` (omit `title`)."""
    return _card_html(content, title)


@mcp.tool
def make_tabs(tabs: list[dict], group_id: str = "tabs") -> str:
    """Tab group. `tabs` is a list of {"label": str, "content": str} dicts where
    content is HTML for that tab's pane. First tab is active by default."""
    return _tabs_html(tabs, group_id)


# ----- spec-driven recursive renderer -----

def _children_html(node: dict) -> str:
    """Render any nested children for container nodes. Accepts either `children`
    (list of nodes) or `content` (list of nodes OR a single string)."""
    if "children" in node:
        kids = node["children"] or []
        return "".join(_render_node(c) for c in kids)
    if "content" in node:
        c = node["content"]
        if isinstance(c, list):
            return "".join(_render_node(n) for n in c)
        return str(c)
    return ""


def _render_node(node) -> str:
    """Render a single spec node to HTML, recursing into children."""
    if isinstance(node, str):
        return node  # raw HTML passthrough
    if not isinstance(node, dict):
        return ""
    t = node.get("type", "")

    # leaf widgets
    if t == "kpi_card":
        return _kpi_card_html(node["label"], node["value"], node.get("delta", ""))
    if t == "line_chart":
        return _line_chart_html(
            node.get("title", ""), node["labels"], node["series"],
            node.get("chart_id", f"chart_{id(node)}"),
        )
    if t == "bar_chart":
        return _bar_chart_html(
            node.get("title", ""), node["labels"], node["series"],
            node.get("chart_id", f"bar_{id(node)}"),
        )
    if t == "table":
        return _table_html(node["headers"], node["rows"])
    if t == "h1":
        return _h1_html(node["text"])
    if t == "h3":
        return _h3_html(node["text"])
    if t == "text":
        return _text_html(node["text"])
    if t == "muted":
        return _muted_html(node["text"])
    if t == "badge":
        return _badge_html(node["text"], node.get("variant", "default"))
    if t == "checkbox":
        return _checkbox_html(node["label"], node.get("checked", False))
    if t == "progress":
        return _progress_html(node["value"], node.get("total", 100), node.get("label", ""))
    if t == "ring":
        return _ring_html(node["value"], node.get("total", 100), node.get("label", ""))

    # containers
    if t == "row":
        return _row_html(_children_html(node), node.get("gap", 12))
    if t == "column":
        return _column_html(_children_html(node), node.get("gap", 12))
    if t == "card":
        return _card_html(_children_html(node), node.get("title", ""))
    if t == "card_header":
        return _card_header_html(_children_html(node))
    if t == "card_title":
        return _card_title_html(node["text"])
    if t == "card_content":
        return _card_content_html(_children_html(node))
    if t == "tabs":
        # tabs node: {type: "tabs", tabs: [{label, content: [...nodes...] | "html"}]}
        rendered = []
        for tab in node.get("tabs", []):
            content = tab.get("content", "")
            if isinstance(content, list):
                content_html = "".join(_render_node(c) for c in content)
            else:
                content_html = str(content)
            rendered.append({"label": tab.get("label", ""), "content": content_html})
        return _tabs_html(rendered, node.get("group_id", f"tabs_{id(node)}"))

    # escape hatch
    if t == "raw":
        return node.get("html", "")

    return f"<!-- unknown component type: {t} -->"


# ----- shared dashboard HTML template -----

_DASHBOARD_STYLES = """
  :root {
    --bg:#0b0d10; --panel:#161b22; --border:#30363d; --text:#e6edf3; --muted:#8b949e;
    --accent:#3b82f6; --success:#3fb950; --warning:#d29922; --danger:#f85149; --info:#58a6ff;
  }
  * { box-sizing: border-box; }
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
         background:var(--bg); color:var(--text); padding:24px; margin:0; }
  h1 { margin: 0 0 20px; font-weight: 600; }
  .grid { display:grid; grid-template-columns: repeat(auto-fit, minmax(280px,1fr)); gap:16px; }
  .kpi { background:var(--panel); padding:16px; border-radius:10px; }
  .kpi .label { color:var(--muted); font-size:13px; }
  .kpi .value { font-size:28px; font-weight:600; margin-top:4px; }
  .kpi .delta { color:var(--success); margin-top:4px; font-size:13px; }
  .chart { background:var(--panel); padding:12px; border-radius:10px; }
  table { width:100%; border-collapse:collapse; background:var(--panel); border-radius:10px; overflow:hidden; }
  th, td { padding:8px 12px; border-bottom:1px solid var(--border); text-align:left; }
  th { color:var(--muted); font-weight:500; font-size:13px; }

  /* typography */
  .pf-h1 { font-size:28px; font-weight:600; margin:0 0 12px; }
  .pf-h3 { font-size:16px; font-weight:600; margin:0 0 8px; color:var(--text); }
  .pf-text { margin:0 0 8px; line-height:1.5; }
  .pf-muted { color:var(--muted); font-size:13px; }

  /* badges */
  .pf-badge { display:inline-block; padding:2px 8px; border-radius:999px; font-size:12px;
              font-weight:500; background:#21262d; color:var(--text); }
  .pf-badge-success { background:rgba(63,185,80,.15); color:var(--success); }
  .pf-badge-warning { background:rgba(210,153,34,.15); color:var(--warning); }
  .pf-badge-danger  { background:rgba(248,81,73,.15);  color:var(--danger); }
  .pf-badge-info    { background:rgba(88,166,255,.15); color:var(--info); }

  /* checkbox */
  .pf-checkbox { display:inline-flex; align-items:center; gap:8px; cursor:default; font-size:14px; }
  .pf-checkbox input { accent-color: var(--accent); }

  /* progress */
  .pf-progress { background:var(--panel); padding:12px; border-radius:10px; }
  .pf-progress-label { display:flex; justify-content:space-between; font-size:13px;
                       color:var(--text); margin-bottom:6px; }
  .pf-progress-track { background:#21262d; height:8px; border-radius:999px; overflow:hidden; }
  .pf-progress-fill { background:var(--accent); height:100%; transition:width .3s; }

  /* ring */
  .pf-ring { background:var(--panel); padding:12px; border-radius:10px; display:flex;
             flex-direction:column; align-items:center; gap:6px; }
  .pf-ring .pf-ring-bg { fill:none; stroke:#21262d; stroke-width:10; }
  .pf-ring .pf-ring-fg { fill:none; stroke:var(--accent); stroke-width:10; stroke-linecap:round; }
  .pf-ring .pf-ring-text { fill:var(--text); font-size:18px; font-weight:600; font-family:inherit; }
  .pf-ring-label { color:var(--muted); font-size:13px; }

  /* layout */
  .pf-column { display:flex; flex-direction:column; }
  .pf-row { display:flex; flex-wrap:wrap; align-items:stretch; }

  /* card */
  .pf-card { background:var(--panel); border-radius:10px; border:1px solid var(--border); overflow:hidden; }
  .pf-card-header { padding:12px 16px; border-bottom:1px solid var(--border);
                    display:flex; align-items:center; justify-content:space-between; gap:8px; }
  .pf-card-title { font-weight:600; font-size:15px; }
  .pf-card-content { padding:16px; }

  /* tabs */
  .pf-tabs { background:var(--panel); border-radius:10px; border:1px solid var(--border); overflow:hidden; }
  .pf-tab-nav { display:flex; border-bottom:1px solid var(--border); }
  .pf-tab-btn { flex:1; padding:10px 14px; background:transparent; color:var(--muted);
                border:0; border-bottom:2px solid transparent; cursor:pointer;
                font-size:13px; font-weight:500; font-family:inherit; }
  .pf-tab-btn:hover { color:var(--text); }
  .pf-tab-btn.active { color:var(--text); border-bottom-color:var(--accent); }
  .pf-tab-pane { display:none; padding:16px; }
  .pf-tab-pane.active { display:block; }
"""

_DASHBOARD_TAB_JS = """
  document.addEventListener('click', function(e) {
    var btn = e.target.closest('.pf-tab-btn'); if (!btn) return;
    var group = btn.closest('.pf-tabs');
    group.querySelectorAll('.pf-tab-btn').forEach(function(b){ b.classList.remove('active'); });
    group.querySelectorAll('.pf-tab-pane').forEach(function(p){ p.classList.remove('active'); });
    btn.classList.add('active');
    var pane = document.getElementById(btn.dataset.tab); if (pane) pane.classList.add('active');
  });
"""


def _dashboard_page(title: str, body_html: str) -> str:
    return (
        '<!doctype html>\n'
        f'<html><head><meta charset="utf-8"><title>{title}</title>\n'
        '<script src="https://cdn.jsdelivr.net/npm/chart.js"></script>\n'
        f'<style>{_DASHBOARD_STYLES}</style></head>\n'
        f'<body><h1>{title}</h1><div class="grid">{body_html}</div>\n'
        f'<script>{_DASHBOARD_TAB_JS}</script>\n'
        '</body></html>'
    )


def _save_and_host(html: str, save_as: str) -> str:
    p = _safe_path(save_as)
    p.write_text(html)
    port = _ensure_http_server()
    return f"saved: {p}\nview at: http://localhost:{port}/{p.name}"


# ----- the big one: render an entire dashboard from a JSON spec -----

@mcp.tool
def render_dashboard(title: str, sections: list[dict], save_as: str = "") -> str:
    """Render an entire dashboard from a JSON spec IN A SINGLE CALL. Prefer this
    over calling individual make_* tools — far fewer round-trips.

    `sections` is a list of component nodes. Each node has a `type` field plus
    type-specific props. Container nodes take a `children` list (or `content`)
    of nested nodes — you can nest as deep as you want.

    Supported node types (all string field names, all snake_case):
      Leaves:
        {"type":"kpi_card","label":str,"value":str,"delta":str?}
        {"type":"line_chart","title":str,"labels":[str,...],"series":[{"name":str,"data":[num,...]}, ...]}
        {"type":"bar_chart", ...same shape as line_chart...}
        {"type":"table","headers":[str,...],"rows":[[str,...], ...]}
        {"type":"progress","value":num,"total":num?,"label":str?}
        {"type":"ring","value":num,"total":num?,"label":str?}
        {"type":"h1","text":str}    {"type":"h3","text":str}
        {"type":"text","text":str}  {"type":"muted","text":str}
        {"type":"badge","text":str,"variant":"default|success|warning|danger|info"}
        {"type":"checkbox","label":str,"checked":bool?}
      Containers (use "children" for nested nodes):
        {"type":"row","children":[...],"gap":12?}
        {"type":"column","children":[...],"gap":12?}
        {"type":"card","title":str?,"children":[...]}
        {"type":"card_header","children":[...]}
        {"type":"card_title","text":str}
        {"type":"card_content","children":[...]}
        {"type":"tabs","tabs":[{"label":str,"content":[...nodes...]}, ...]}
      Escape hatch:
        {"type":"raw","html":str}

    Example sections value:
      [
        {"type":"h1","text":"NVDA"},
        {"type":"row","children":[
          {"type":"kpi_card","label":"Price","value":"$237","delta":"+1.2%"},
          {"type":"ring","value":68,"label":"RSI"}
        ]},
        {"type":"line_chart","title":"5d","labels":["M","T","W","Th","F"],
         "series":[{"name":"NVDA","data":[230,234,231,236,237]}]},
        {"type":"tabs","tabs":[
          {"label":"News","content":[{"type":"text","text":"..."}]},
          {"label":"Risks","content":[{"type":"text","text":"..."}]}
        ]}
      ]

    If `save_as` is given, the page is written to the workspace and hosted; the
    returned string includes the URL ("view at: http://localhost:PORT/...")."""
    body = "".join(_render_node(n) for n in sections)
    html = _dashboard_page(title, body)
    if save_as:
        return _save_and_host(html, save_as)
    return html


# ----- legacy multi-step assembly (kept for incremental work) -----

@mcp.tool
def make_dashboard(title: str, components: list[str], save_as: str = "") -> str:
    """Combine pre-built component HTML snippets into a full styled dashboard page.
    Useful when you've already built snippets with individual make_* tools.
    For new work, prefer `render_dashboard` (one call from a JSON spec)."""
    html = _dashboard_page(title, "\n".join(components))
    if save_as:
        return _save_and_host(html, save_as)
    return html


@mcp.tool
def serve_workspace() -> str:
    """Start (or report) the local HTTP server that hosts the workspace.
    Returns the base URL so any saved file can be viewed by appending its name."""
    port = _ensure_http_server()
    return f"http://localhost:{port}/"


if __name__ == "__main__":
    mcp.run()
