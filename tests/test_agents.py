"""Agent loop behaviour and the scripted model's LangChain compatibility."""

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from tests.conftest import TODAY
from travelplanner.agents.base import run_tool_agent, submit_tool
from travelplanner.agents.nodes import SubmitFlights
from travelplanner.context import RunContext
from travelplanner.offline.scripted_llm import ScriptedChatModel
from travelplanner.schemas import SupervisorPlan


def test_scripted_model_supports_structured_output():
    llm = ScriptedChatModel(today=TODAY).with_structured_output(SupervisorPlan)
    plan = llm.invoke(
        [
            SystemMessage("ROLE: supervisor"),
            HumanMessage("From Mumbai to Paris 10-15 March 2027 for 2 adults, museums, budget 4 lakh"),
        ]
    )
    assert isinstance(plan, SupervisorPlan)
    assert plan.request.destination == "Paris" and plan.request.nights == 5 and plan.request.budget == 400000
    assert [t.agent for t in plan.tasks] == ["flights", "places", "routes"]


class ToolCallingFake(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


async def test_invalid_submission_is_returned_to_the_model_then_corrected():
    msgs = iter(
        [
            AIMessage(
                content="",
                tool_calls=[{"name": "submit_flights", "args": {"alternative_ids": "not-a-list"}, "id": "1"}],
            ),
            AIMessage(
                content="", tool_calls=[{"name": "submit_flights", "args": {"selected_id": "F1"}, "id": "2"}]
            ),
        ]
    )
    ctx = RunContext()
    out = await run_tool_agent(
        ctx=ctx,
        agent="flights",
        llm=ToolCallingFake(messages=msgs),
        tools=[],
        submit=submit_tool("submit_flights", SubmitFlights, "submit"),
        schema=SubmitFlights,
        system="ROLE: flights",
        user="go",
        max_steps=3,
    )
    assert out.selected_id == "F1" and ctx.llm_calls == 2


async def test_step_budget_forces_a_final_submission():
    msgs = iter(
        [
            AIMessage(content="thinking"),
            AIMessage(content="still thinking"),
            AIMessage(
                content="", tool_calls=[{"name": "submit_flights", "args": {"selected_id": None}, "id": "3"}]
            ),
        ]
    )
    ctx = RunContext()
    out = await run_tool_agent(
        ctx=ctx,
        agent="flights",
        llm=ToolCallingFake(messages=msgs),
        tools=[],
        submit=submit_tool("submit_flights", SubmitFlights, "submit"),
        schema=SubmitFlights,
        system="ROLE: flights",
        user="go",
        max_steps=2,
    )
    assert out.selected_id is None
    assert any(e.name == "forced_submit" for e in ctx.trace)
