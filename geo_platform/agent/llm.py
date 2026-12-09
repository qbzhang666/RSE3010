"""Language-model agents for the bench: an Anthropic tool-use loop and an OpenAI-compatible loop (Ollama, vLLM).

Both see the same system prompt, the tool schemas and a submit_answer tool. ``toolset`` chooses which tools are
offered: "all" (every tool), "chapter" (the tools of the task's chapter and its neighbours in the same part) or
"search" (only list_tools, describe_tool and call_tool, so a small model is not flooded with schemas; the default for
OpenAI-compatible local models, because a Part's schemas can exceed 30k tokens).
"""

from __future__ import annotations

import json
import os
import urllib.request

from . import bench, core

PARTS = [("1", "2", "3"), ("4", "5", "6", "7", "8", "9", "10"), ("11", "12", "13", "14"),
         ("15", "16", "17", "18", "19", "20", "21"), ("22", "23", "24", "25"), ("26", "27", "28"),
         ("A", "B", "C", "D", "E", "F", "G")]

SUBMIT = {"name": "submit_answer", "description": "Submit the final answer and stop.",
          "params": {"type": "object", "properties": {
              "status": {"type": "string", "enum": list(bench.STATUSES)},
              "result": {"type": "object", "description": "the reported keys and values (when done)"},
              "note": {"type": "string"}}, "required": ["status", "note"]}}

META = [
    {"name": "list_tools", "description": "List the tools, optionally for one chapter or matching words.",
     "params": {"type": "object", "properties": {"chapter": {"type": "string"}, "query": {"type": "string"}}}},
    {"name": "describe_tool", "description": "The full description and argument schema of one tool.",
     "params": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}},
    {"name": "call_tool", "description": "Call a tool by name with its arguments.",
     "params": {"type": "object", "properties": {"name": {"type": "string"}, "arguments": {"type": "object"}},
                "required": ["name", "arguments"]}},
]


def offered(task: bench.Task, toolset: str) -> list[str] | None:
    if toolset == "all":
        return None
    if toolset == "chapter":
        part = next((p for p in PARTS if task.chapter in p), (task.chapter,))
        return core.tools_for_chapters(part)
    return []


def _schemas(task, toolset, style):
    names = offered(task, toolset)
    extra = META if toolset == "search" else []
    out = [] if names == [] else core.schemas(style, names)
    for m in extra + [SUBMIT]:
        out.append({"name": m["name"], "description": m["description"], "input_schema": m["params"]} if style == "anthropic"
                   else {"type": "function", "function": {"name": m["name"], "description": m["description"],
                                                          "parameters": m["params"]}})
    return out


MAX_TOOL_TEXT = 20000


def run_tool(name: str, args: dict) -> str:
    if not isinstance(args, dict):               # a model's slip goes back to it as an error, not a crash
        return f"error: the arguments of {name} must be a JSON object, {{\"name\": value, ...}}"
    try:
        if name == "list_tools":
            out = core.listing(args.get("chapter"), args.get("query"))
            if not args.get("chapter") and not args.get("query"):
                # the full listing with summaries is too long for one tool message: names and chapters only
                out = {"tools": [f"{t['name']} (Ch {', '.join(t['chapters'])})" for t in out],
                       "note": "names only; call list_tools with a chapter or query for summaries, "
                               "and describe_tool for a tool's arguments"}
        elif name == "describe_tool":
            core.load_all()
            out = core.REGISTRY[args["name"]].schema("anthropic") if args.get("name") in core.REGISTRY else \
                {"error": f"unknown tool {args.get('name')}"}
        elif name == "call_tool":
            out = core.call(args["name"], args.get("arguments") or {})
        else:
            out = core.call(name, args)
        text = json.dumps(out)
        if len(text) > MAX_TOOL_TEXT:            # never cut JSON mid-way: say what to do instead
            return json.dumps({"error": f"output of {len(text)} characters is too long; narrow the request "
                                        "(list_tools with a chapter or query)"})
        return text
    except core.ToolError as e:
        return f"error: {e}"
    except (KeyError, TypeError, AttributeError, ValueError) as e:     # a slip of format costs a turn, no more
        return f"error: bad arguments for {name}: {e}"


class AnthropicAgent:
    def __init__(self, model: str | None = None, toolset: str = "all", max_turns: int = 16):
        import anthropic
        self.client = anthropic.Anthropic()
        self.model = model or os.environ.get("AGENT_MODEL", "claude-sonnet-5-5")
        self.toolset, self.max_turns = toolset, max_turns
        self.name = f"anthropic:{self.model}:{toolset}"

    def __call__(self, task: bench.Task, j: int):
        tools = _schemas(task, self.toolset, "anthropic")
        msgs = [{"role": "user", "content": task.prompt(j)}]
        for _ in range(self.max_turns):
            r = self.client.messages.create(model=self.model, max_tokens=4000, system=bench.SYSTEM, tools=tools,
                                            messages=msgs)
            msgs.append({"role": "assistant", "content": r.content})
            uses = [b for b in r.content if b.type == "tool_use"]
            if not uses:
                text = "".join(getattr(b, "text", "") for b in r.content)
                return _parse(text)
            results = []
            for u in uses:
                if u.name == "submit_answer":
                    return dict(u.input)
                results.append({"type": "tool_result", "tool_use_id": u.id, "content": run_tool(u.name, dict(u.input))})
            msgs.append({"role": "user", "content": results})
        return None


class OpenAIAgent:
    def __init__(self, model: str, base_url: str | None = None, api_key: str | None = None, toolset: str = "search",
                 max_turns: int = 16, temperature: float = 0.0):
        self.model, self.toolset, self.max_turns, self.temperature = model, toolset, max_turns, temperature
        self.url = (base_url or os.environ.get("OPENAI_BASE_URL", "http://localhost:11434/v1")).rstrip("/") + "/chat/completions"
        self.key = api_key or os.environ.get("OPENAI_API_KEY", "ollama")
        self.name = f"openai:{model}:{toolset}"

    def _post(self, payload):
        req = urllib.request.Request(self.url, data=json.dumps(payload).encode(), method="POST",
                                     headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.key}"})
        with urllib.request.urlopen(req, timeout=900) as r:
            return json.loads(r.read())

    def __call__(self, task: bench.Task, j: int):
        tools = _schemas(task, self.toolset, "openai")
        msgs = [{"role": "system", "content": bench.SYSTEM}, {"role": "user", "content": task.prompt(j)}]
        for _ in range(self.max_turns):
            m = self._post({"model": self.model, "messages": msgs, "tools": tools,
                            "temperature": self.temperature})["choices"][0]["message"]
            msgs.append({k: v for k, v in m.items() if k in ("role", "content", "tool_calls")})
            calls = m.get("tool_calls") or []
            if not calls:
                return _parse(m.get("content") or "")
            for c in calls:
                fn = c["function"]
                args = fn.get("arguments") or "{}"
                try:
                    args = json.loads(args) if isinstance(args, str) else args
                except ValueError:                   # a format slip: tell the model, do not end the trial
                    msgs.append({"role": "tool", "tool_call_id": c.get("id", fn["name"]),
                                 "content": "error: the arguments are not valid JSON; call the tool again"})
                    continue
                if fn["name"] == "submit_answer":
                    return args
                msgs.append({"role": "tool", "tool_call_id": c.get("id", fn["name"]), "content": run_tool(fn["name"], args)})
        return None


def _parse(text: str):
    s, e = text.find("{"), text.rfind("}")
    if s < 0 or e <= s:
        return None
    try:
        return json.loads(text[s:e + 1])
    except ValueError:
        return None
