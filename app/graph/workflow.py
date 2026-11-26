from typing import Dict, Any, Callable
from app.graph.state import AgentState
from app.agents.specialists import (
    SupervisorAgent,
    OperationsAgent,
    FinanceAgent,
    CustomerSupportAgent,
    EvaluatorAgent
)
from app.core.config import settings

# Graceful import of official LangGraph with embedded contract fallback
try:
    from langgraph.graph import StateGraph, END
    _HAS_LANGGRAPH = True
except ImportError:
    _HAS_LANGGRAPH = False
    END = "__END__"

    class StateGraph:
        """Lightweight runtime fallback preserving LangGraph 0.2+ contract."""
        def __init__(self, state_schema):
            self.state_schema = state_schema
            self.nodes = {}
            self.edges = {}
            self.conditional_edges = {}
            self.entry_point = None

        def add_node(self, name: str, func: Callable):
            self.nodes[name] = func

        def set_entry_point(self, name: str):
            self.entry_point = name

        def add_edge(self, source: str, target: str):
            self.edges[source] = target

        def add_conditional_edges(self, source: str, router: Callable, routes: Dict[str, str]):
            self.conditional_edges[source] = (router, routes)

        def compile(self):
            return CompiledGraph(self)

    class CompiledGraph:
        def __init__(self, graph: StateGraph):
            self.graph = graph

        def invoke(self, state: Dict[str, Any]) -> Dict[str, Any]:
            current = self.graph.entry_point
            current_state = dict(state)
            max_steps = 15
            step = 0

            while current != END and step < max_steps:
                step += 1
                node_func = self.graph.nodes[current]
                output = node_func(current_state)
                # Merge output into current_state
                for k, v in output.items():
                    if k == "audit_trail" and "audit_trail" in current_state:
                        current_state["audit_trail"] = current_state["audit_trail"] + v
                    else:
                        current_state[k] = v

                # Determine next node
                if current in self.graph.conditional_edges:
                    router, routes = self.graph.conditional_edges[current]
                    next_node_key = router(current_state)
                    current = routes.get(next_node_key, END)
                elif current in self.graph.edges:
                    current = self.graph.edges[current]
                else:
                    break

            return current_state

def create_agent_graph():
    """
    Constructs the cyclic StateGraph with supervisor dispatch,
    domain specialists, and self-correction reflection loops.
    """
    workflow = StateGraph(AgentState)

    # Register Specialist Nodes
    workflow.add_node("supervisor", SupervisorAgent.route)
    workflow.add_node("operations", OperationsAgent.execute)
    workflow.add_node("finance", FinanceAgent.execute)
    workflow.add_node("customer_support", CustomerSupportAgent.execute)
    workflow.add_node("evaluator", EvaluatorAgent.evaluate)

    # Supervisor routing conditional edge
    def route_to_specialist(state: AgentState) -> str:
        return state.get("routed_domain", "operations")

    workflow.set_entry_point("supervisor")
    workflow.add_conditional_edges(
        "supervisor",
        route_to_specialist,
        {
            "operations": "operations",
            "finance": "finance",
            "customer_support": "customer_support"
        }
    )

    # Specialists connect to Evaluator Node
    workflow.add_edge("operations", "evaluator")
    workflow.add_edge("finance", "evaluator")
    workflow.add_edge("customer_support", "evaluator")

    # Evaluator conditional reflection loop: self-correction if ungrounded
    def check_evaluation(state: AgentState) -> str:
        if state.get("is_grounded", False):
            return END
        if state.get("revision_count", 0) >= settings.MAX_REVISION_LOOPS:
            return END
        return state.get("routed_domain", "operations")

    workflow.add_conditional_edges(
        "evaluator",
        check_evaluation,
        {
            "operations": "operations",
            "finance": "finance",
            "customer_support": "customer_support",
            END: END
        }
    )

    return workflow.compile()

# Pre-compiled application graph instance
agent_graph = create_agent_graph()
