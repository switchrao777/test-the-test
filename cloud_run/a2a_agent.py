"""The check as an agent that other agents can talk to, over A2A (the Agent2Agent protocol).

    from google.adk.agents.remote_a2a_agent import RemoteA2aAgent
    auditor = RemoteA2aAgent(name="auditor", agent_card="https://<this service>/.well-known/agent-card.json")

An analyst agent hands over its table, the auditor answers whether the claim holds. The auditor needs no model and no key,
so nobody can talk it into a yes.
"""
from itertools import takewhile

from a2a.helpers import new_data_part, new_message, new_text_part
from a2a.server.agent_execution import AgentExecutor
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.request_handlers.response_helpers import agent_card_to_dict
from a2a.server.routes import create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import AgentCapabilities, AgentCard, AgentInterface, AgentSkill
from a2a.utils.errors import UnsupportedOperationError

NEEDED = "Send the table as CSV with the columns individual, time, outcome and one or more signals."


def card(address):
    """Who this agent is and what it can do. Other agents read this first."""
    skill = AgentSkill(id="check_claim", name="Check a claim", tags=["evaluation", "statistics", "time series", "guardrail"],
                       description="Pairs each individual's signal with other individuals' outcomes, where a yes must be false, and says whether "
                                   "people's own signals do better. " + NEEDED,
                       examples=["individual,time,outcome,heart\np01,0,5.4,0.31\np01,10,5.6,0.28\n..."])
    return AgentCard(name="Impossible-pairs auditor", version="1.0.0", skills=[skill], capabilities=AgentCapabilities(streaming=False),
                     description="Audits claims of the form \"this signal predicts this outcome\" before anybody reports them.",
                     supported_interfaces=[AgentInterface(url=f"{address}/a2a", protocol_binding="JSONRPC", protocol_version=v) for v in ("1.0", "0.3")],
                     default_input_modes=["text/csv", "text/plain"], default_output_modes=["text/plain", "application/json"],
                     documentation_url="https://github.com/switchrao777/test-the-test")


def table_in(message):
    """The CSV in a message: an attached file, or the lines from the header on, whatever is written around them."""
    for part in message.parts:
        lines = (part.raw.decode("utf-8", "replace") if part.raw else part.text).splitlines()
        for i, line in enumerate(lines):
            if {"individual", "time", "outcome"} <= {name.strip(' "') for name in line.split(",")}:
                return "\n".join(takewhile(lambda row: row.count(",") == line.count(","), lines[i:])).encode()


class Auditor(AgentExecutor):
    def __init__(self, judge):
        self.judge = judge

    async def execute(self, context, event_queue):
        table = table_in(context.message)
        result = await self.judge(table) if table else {"error": NEEDED}
        said = result.get("error") or f"{'Supported' if result['supported'] else 'Not supported'}. {result['in_words']}"
        await event_queue.enqueue_event(new_message([new_text_part(said), new_data_part(result)], context_id=context.context_id))

    async def cancel(self, context, event_queue):
        raise UnsupportedOperationError                                            # an answer takes a few seconds


def answer(judge):
    """The function that answers one A2A request."""
    handler = DefaultRequestHandler(agent_executor=Auditor(judge), task_store=InMemoryTaskStore(), agent_card=card(""))
    return create_jsonrpc_routes(handler, "/a2a", enable_v0_3_compat=True)[0].endpoint
