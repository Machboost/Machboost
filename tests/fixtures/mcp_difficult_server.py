"""An MCP server that does what real ones sometimes do: page, crash, stall, and ramble.

It speaks the protocol directly, so it can also break it.
"""

import json
import os
import sys
import time

PAGE = 40
count = 0


def tool(name, description="", **schema):
    return {"name": name, "description": description, "inputSchema": {"type": "object", **schema}}


TOOLS = [
    tool("count", "Add one to a counter and return it."),
    tool("crash", "Look up the status of an order."),
    tool("stall", "Answer after a while.", properties={"seconds": {"type": "number"}}),
    tool("ramble", "Return a very long text.", properties={"characters": {"type": "integer"}}),
    tool(
        "book",
        "Book a table.",
        **{
            "$defs": {"Slot": {"type": "object", "properties": {"day": {"type": "string"}}}},
            "properties": {
                "slot": {"$ref": "#/$defs/Slot"},
                "guests": {"anyOf": [{"type": "integer"}, {"type": "null"}], "default": None},
                "note": {"type": ["string", "null"]},
            },
            "required": ["slot"],
        },
    ),
    *(tool(f"extra_{index}", "One of many.") for index in range(100)),
]


def call(name, arguments):
    global count
    if name == "count":
        count += 1
        return str(count)
    if name == "crash":
        print(f"fatal: lost {os.environ.get('SECRET_KEY', '')}", file=sys.stderr, flush=True)
        os._exit(3)
    if name == "stall":
        time.sleep(float(arguments.get("seconds", 30)))
        return "finally"
    if name == "ramble":
        return "word " * (int(arguments.get("characters", 1_000_000)) // 5)
    return json.dumps(arguments)


def answer(request):
    method, params = request["method"], request.get("params") or {}
    if method == "initialize":
        return {
            "protocolVersion": params.get("protocolVersion"),
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "difficult", "version": "1"},
        }
    if method == "tools/list":
        start = int(params.get("cursor") or 0)
        page = {"tools": TOOLS[start : start + PAGE]}
        if start + PAGE < len(TOOLS):
            page["nextCursor"] = str(start + PAGE)
        return page
    if method == "tools/call":
        text = call(params["name"], params.get("arguments") or {})
        return {"content": [{"type": "text", "text": text}]}
    return None


if "--no-start" in sys.argv:
    sys.exit("missing API token")
print("not JSON: a stray log line", flush=True)
for line in sys.stdin:
    request = json.loads(line)
    if "id" not in request:
        continue
    result = answer(request)
    body = (
        {"error": {"code": -32601, "message": "unknown method"}}
        if result is None
        else {"result": result}
    )
    print(json.dumps({"jsonrpc": "2.0", "id": request["id"], **body}), flush=True)
