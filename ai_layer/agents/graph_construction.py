from langgraph.graph import END, StateGraph

from ai_layer.state_definitions import AgentState
from ai_layer.agents.supervisor_agent import supervisor_node
from ai_layer.agents.drafter_agent import draftsman_node
from ai_layer.agents.safety_guardian_agent import safety_guardian_node
from ai_layer.agents.clinical_critic_agent import clinical_critic_node
from ai_layer.agents.debate_agent import debate_node
from ai_layer.utils.checkpointers_sqlite_config import get_checkpointer
from ai_layer.agents.critics_aggregate_agent import critics_aggregate_node
from ai_layer.agents.human_in_the_loop import human_review_node
from ai_layer.agents.routing_logics import (
    route_after_critics_aggregate,
    route_after_supervisor,
    route_after_human
)



def create_foundry_graph(checkpointer=None):
    """Create the Cerina Protocol Foundry graph.
    
    This creates a proper graph structure (not a linear workflow):
    - START -> supervisor (initial routing)
    - supervisor -> draftsman (create/revise draft)
    - draftsman -> [safety_guardian, clinical_critic] (parallel execution)
    - [safety_guardian, clinical_critic] -> critics_aggregate (fan-in)
    - critics_aggregate -> supervisor (decision point)
    - supervisor -> human_review (final review) OR draftsman (revision loop)
    - human_review -> END (if approved) OR supervisor (if needs revision)
    
    Args:
        checkpointer: Optional checkpointer for state persistence.
    """
    
    # Initialize state graph
    graph = StateGraph(AgentState)
    
    # Add all nodes
    graph.add_node("supervisor", supervisor_node)
    graph.add_node("draftsman", draftsman_node)
    graph.add_node("safety_guardian", safety_guardian_node)
    graph.add_node("clinical_critic", clinical_critic_node)
    graph.add_node("critics_aggregate", critics_aggregate_node)
    graph.add_node("debate", debate_node)
    graph.add_node("human_review", human_review_node)
    
    
    graph.set_entry_point("supervisor") #_START
    
    # Connect edges
    #1. Supervisor 
    graph.add_conditional_edges(
        "supervisor", # from node name
        route_after_supervisor,
        # below dict is created just for better visualization of the graph, routing func already returns node name. 
        # this is only needed when agents are not ready and you just want to visualize the graph.
        { 
            "draftsman": "draftsman",
            "safety_guardian": "safety_guardian",
            "clinical_critic": "clinical_critic",
            "human_review": "human_review",
            "__end__": END
        }
    )
    
    # 2. Draftsman fans directly to critics (parallel edges)
    graph.add_edge("draftsman", "safety_guardian")
    graph.add_edge("draftsman", "clinical_critic")
    
    # 3. Fan-in: Both critics feed into the aggregator
    # The aggregator node receives state from both critics (LangGraph handles state merging)
    # This creates a proper fan-in pattern in the graph structure
    graph.add_edge("safety_guardian", "critics_aggregate")
    graph.add_edge("clinical_critic", "critics_aggregate")
    
    # 4. After aggregating, go back to supervisor for decision
    graph.add_conditional_edges(
        "critics_aggregate",
        route_after_critics_aggregate,
        {
            "debate": "debate",
            "supervisor": "supervisor",
        }
    )

    # 4b. Debate routes back to supervisor
    graph.add_edge("debate", "supervisor")
    
    # 5. Human review routes to END or back to supervisor
    graph.add_conditional_edges(
        "human_review",
        route_after_human,
        {
            "__end__": END,
            "supervisor": "supervisor"
        }
    )
    
    return graph.compile(checkpointer=checkpointer)
