"""The impossible-pair check as a small web service: a page, a JSON endpoint, a tool for AI agents, and an agent itself.

    uvicorn --app-dir cloud_run app:app --port 8080

    GET  /         a page to try it on
    POST /check    a CSV as the body, the result as JSON (with ?pairs=1 also every single pair)
         /mcp      the same check as a tool, over the Model Context Protocol
         /a2a      the same check as an agent, over the Agent2Agent protocol (its card: /.well-known/agent-card.json)

Tables are read in memory and not kept.
"""
import asyncio
import os
import sys
import threading
from functools import cache
from pathlib import Path

from mcp.server import MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MOST = {"bytes": 2_000_000, "rows": 20_000, "individuals": 40, "signals": 16}      # keeps one request to a few seconds
one_at_a_time = asyncio.Lock()                                                     # check() sets a module-wide value
server = MCPServer("impossible-pairs", instructions="Before you claim that a signal predicts an outcome within individuals, check the claim with check_claim.")


def load():
    """The slow imports. They wait until the page is out, so a service that was asleep shows something sooner."""
    import impossible
    return impossible


async def judge(text, gap=None, pairs=False):
    """The result of impossible.check, or {"error": why}."""
    if len(text) > MOST["bytes"]:
        return {"error": f"The table is too large. The limit here is {MOST['bytes'] // 1_000_000} MB. Run impossible.py on your computer for more."}
    impossible = await asyncio.to_thread(load)
    try:
        table = impossible.read_csv(text)
        size = {"rows": len(table), "individuals": table["individual"].nunique() if "individual" in table else 0, "signals": len(table.columns) - 3}
        if over := [f"{n} {k} (at most {MOST[k]})" for k, n in size.items() if n > MOST[k]]:
            return {"error": "The table has too many " + " and ".join(over) + ". Run impossible.py on your computer for more."}
        async with one_at_a_time:
            return await asyncio.to_thread(impossible.check, table, gap, pairs=pairs)
    except (ValueError, TypeError) as e:                                           # includes unreadable files and text where numbers belong
        return {"error": str(e)[:600]}


@server.tool()
async def check_claim(csv_text: str, gap: float | None = None) -> dict:
    """Tests a claim of the form "this signal predicts this outcome" on a CSV with the columns individual, time,
    outcome and one or more signals. Pairs each signal with other individuals' outcomes, where a yes must be false.
    Report the claim only if "supported" is true. gap: the largest time difference for matching two individuals.
    Give the complete table, never a part of it. If you can run commands, do not type a file out. Send it instead, to the
    address of this server with /check in place of /mcp: curl -sS --data-binary @table.csv <address>/check"""
    return await judge(csv_text.encode(), gap)


async def read(request, most):
    """The body, cut off soon after the limit."""
    body = b""
    async for part in request.stream():
        body += part
        if len(body) > most:
            break
    return body


@server.custom_route("/check", methods=["POST"])
async def check(request):
    result = await judge(await read(request, MOST["bytes"]), pairs="pairs" in request.query_params)
    return JSONResponse(result, status_code=400 if "error" in result else 200)


@cache
def auditor():
    """The A2A agent, loaded when the first agent asks for it."""
    import a2a_agent
    return a2a_agent, a2a_agent.answer(judge)


@server.custom_route("/.well-known/agent-card.json", methods=["GET"])
async def agent_card(request):
    agent, _ = await asyncio.to_thread(auditor)
    scheme = request.headers.get("x-forwarded-proto", request.url.scheme)          # Cloud Run ends the encryption before this service
    return JSONResponse(agent.agent_card_to_dict(agent.card(f"{scheme}://{request.url.netloc}")))


@server.custom_route("/a2a", methods=["POST"])
async def ask_auditor(request):
    _, answer = await asyncio.to_thread(auditor)
    body = await read(request, MOST["bytes"] + 100_000)
    if len(body) > MOST["bytes"] + 100_000:
        return JSONResponse({"error": "The table is too large."}, status_code=413)

    async def whole():
        return {"type": "http.request", "body": body}
    return await answer(Request(request.scope, whole))


@server.custom_route("/", methods=["GET"])
async def page(request):
    threading.Thread(target=load, daemon=True).start()
    return FileResponse(ROOT / "cloud_run" / "page.html")


@server.custom_route("/archivo.woff2", methods=["GET"])
async def font(request):
    return FileResponse(ROOT / "cloud_run" / "archivo.woff2", headers={"cache-control": "public, max-age=31536000, immutable"})


@server.custom_route("/examples/{name}", methods=["GET"])
async def example(request):
    name = request.path_params["name"]
    known = name in ("drift.csv", "real.csv", "drift.json", "real.json")           # the tables, and what the check says about them
    return FileResponse(ROOT / "examples" / name) if known else JSONResponse({"error": "no such example"}, status_code=404)


# The service has no login and no cookies, so there is nothing for a rebinding attack to reach. Cloud Run checks the host itself.
app = server.streamable_http_app(stateless_http=True, json_response=True, max_request_body_size=MOST["bytes"] + 100_000,
                                 transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8080)))
