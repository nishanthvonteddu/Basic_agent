# MCP Research Agent


![MCP Research Agent Banner](assets/mcp-research-agent-banner.png)


> **Learning Project Notice**
>
> This is a basic learning project intended to demonstrate the MCP workflow and agent-tool interaction pattern. It is a good starting point for experimentation, but it should be iterated on, tested, secured, and extended before being used in a professional or production environment.

## Overview

This project is an interactive Python research assistant that connects a Gemini-powered agent to a local MCP server. The agent can search the web, manage files inside a workspace, and generate simple HTML dashboards from research results.

Generated files are stored in the local `workspace/` directory. This keeps research notes, summaries, and dashboard files separate from the main application code.

## What This Project Does

The application has two main parts:

- `agent.py` starts the interactive assistant. It accepts a user prompt, asks Gemini which MCP tools to use, executes those tools, and returns the final answer.
- `server.py` starts a FastMCP server that exposes tools for web search, file operations, dashboard components, and workspace hosting.

Together, they allow a user to enter a high-level request such as:

```text
Research a topic, summarize the findings, and create a dashboard.
```

The agent can then:

1. Search the web using Gemini with Google Search grounding.
2. Save summaries or analysis files into `workspace/`.
3. Generate dashboard HTML using reusable components.
4. Serve generated dashboard files locally for viewing in a browser.

## Key Features

- Gemini-powered tool selection and reasoning
- MCP server integration through `fastmcp`
- Grounded web search for fresh information
- Sandboxed file create, read, update, append, delete, and list operations
- Reusable dashboard components such as KPI cards, charts, tables, tabs, badges, progress bars, and rings
- HTML dashboard generation with Chart.js
- Local workspace hosting through a lightweight HTTP server
- Shared Gemini rate limiting to reduce free-tier API throttling issues

## Project Structure

```text
mcp-research-agent/
├── agent.py
├── server.py
├── throttle.py
├── assets/
│   └── mcp-research-agent-banner.png
└── workspace/
    └── generated files are saved here
```

## Prerequisites

Before running the project, make sure you have:

- Python 3.10 or newer
- A Gemini API key
- A `.env` file in the project root
- Required Python packages installed

The `.env` file must contain:

```env
gemini_api=your_gemini_api_key_here
```

Install the required packages:

```bash
pip install fastmcp google-genai python-dotenv mcp
```

If you are using a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
pip install fastmcp google-genai python-dotenv mcp
```

## How To Run

Start the interactive agent:

```bash
python agent.py
```

You should see a message similar to:

```text
connected to MCP server - tools available
type your prompt; ':quit' exits
```

Enter a research or dashboard request at the prompt:

```text
you> Research renewable energy adoption trends and create a dashboard
```

To exit:

```text
:quit
```

## How It Works

When `agent.py` starts, it launches `server.py` as a local MCP server over stdio. The agent asks the server for its available tools and converts those tool definitions into Gemini function declarations.

After the user enters a prompt, Gemini decides whether it needs to call tools. For example, it may call `gemini_search` to gather fresh data, then call `create_file` or `update_file` to save the result, and finally call `render_dashboard` to create an HTML dashboard.

The server keeps all generated files inside the `workspace/` directory. This prevents tool calls from writing outside the intended project workspace.

## Available MCP Tools

The MCP server includes tools for:

- Web search: `gemini_search`
- Workspace files: `list_files`, `read_file`, `create_file`, `update_file`, `append_file`, `delete_file`
- Dashboard snippets: KPI cards, line charts, bar charts, tables, headings, text, badges, checkboxes, progress bars, rings, rows, columns, cards, and tabs
- Full dashboard rendering: `render_dashboard`
- Local hosting: `serve_workspace`

## Workspace Output

The agent writes generated artifacts to `workspace/`. Depending on the prompt, these may include:

- Research summaries
- Analysis notes
- Structured text files
- HTML dashboard files

If a dashboard is generated with `save_as`, the server returns a local URL such as:

```text
http://localhost:8765/research_dashboard.html
```

The exact port may change if `8765` is already in use.

## Notes

- Do not commit your `.env` file or API keys.
- Web and market data can change quickly, so generated financial analysis should be treated as time-sensitive.
- The `throttle.py` module applies a shared delay between Gemini calls to reduce rate-limit errors.
- Dashboard charts use Chart.js from a CDN, so viewing dashboards may require an internet connection.

## Project Summary

This project demonstrates how an LLM agent can use MCP tools to perform multi-step work instead of only returning plain text. It shows a practical workflow where the agent researches current information, stores structured outputs, and creates a browser-viewable dashboard from the results.
