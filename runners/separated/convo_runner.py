import numpy as np
import logging
import tiktoken
from typing import Annotated, Literal, TypedDict, Any, List
from dotenv import load_dotenv
from algorithms.HeuristicAgent import HeuristicAgent
from algorithms.LlmSimpleAgent import LlmSimpleAgent
from langgraph.checkpoint import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages


def num_tokens_from_string(string: str, encoding_name: str) -> int:
    """Returns the number of tokens in a text string."""
    encoding = tiktoken.get_encoding(encoding_name)
    num_tokens = len(encoding.encode(string))
    return num_tokens


load_dotenv()

logger = logging.getLogger('train_env_logger')

# Global variables for the distributed decision-making framework (set from the CLI in Runner.__init__).
num_iter = 3                    # negotiation loops per agent pair (--num_iter)
communication_boolean = True    # True = negotiation framework, False = information sharing only
prev_demand_obs = 30            # lookback window (steps) for the demand history passed to the agents and tools
use_tool_llm = False            # whether the LLM agent uses the tool (demand forecast or EOQ)
bullwhip_boolean = False        # False = minimize global costs, True = minimize bullwhip effect
fix_agreement_wording = False   # set from --fix_agreement_wording


def agreement_objective():
    """Objective named in the agreement prompt: "the bullwhip effect" in bullwhip runs with
    --fix_agreement_wording, otherwise "the global costs"."""
    return "the bullwhip effect" if (bullwhip_boolean and fix_agreement_wording) else "the global costs"


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    summaries: dict[int, str]
    metadata: dict[str, Any]
    aid: int
    actual_observations: list[list[int]]
    communication_boolean: bool
    counter: int
    num_iter: int
    final_decision: str
    messages_simple: List[str]


# Conversation intros. One string per line so trailing spaces stay visible. They are part of the prompts, so don't let an editor strip them.
convo_prompt_costs = "\n".join([
    ' ',
    '        This is a conversation between two neighboring agents about the amount of inventory which they should each order in order to minimize the costs of the supply chain.',
    '        Each agent represents a company in a sequential supply chain. The lower-number agent orders a certain amount from the higher-number agent.',
    '        The downstream agent always has the name with the lower number, and the upstream agent has the name with the higher number, for example, a conversation between Agent0 and Agent1 means that Agent0 is downstream and Agent1 is upstream.',
    '        Each agent has its own values for inventory, backlog, and orders, which are shared with the other agent.',
    '        The objective of the conversation is for each agent to decide how much to order in order to minimize the overall costs in the supply chain.',
    '        Keep in mind that it is also acceptable to not order any inventory at all.',
    '        The order amount should be a number between 0 and {max_ordering_amount}, inclusive.',
    "        Each agent has already made a tentative decision, made without considering the other agent's information. This tentative decision is shared with the other agent before the conversation starts.",
    '        This tentative decision is not binding and can be changed based on the new information that the agent acquires.',
    '        Here is the conversation so far:',
    '',
    '',
])

convo_prompt_bullwhip = "\n".join([
    ' ',
    '        This is a conversation between two neighboring agents about the amount of inventory which they should each order. ',
    '        Your objective is to minimize your local bullwhip effect and the bullwhip effect in the ',
    '        entire sequential supply chain. ',
    '        Each agent represents a company in a sequential supply chain, indexing starts downstream and starts from 0. ',
    '        So agent 0 is the most downstream agent and ships directly to the consumer. ',
    '        Agent 0 orders from agent 1, agent 1 orders from agent 2, and so on.',
    '        This supply chain has {num_agents} agents in total, and the agents are indexed from 0 to {max_agent_indexing}.',
    '        The lower-number agent/company orders a certain amount from the higher-number agent/company.',
    '        The bullwhip effect for each company/agent/tier/echelon is a measure of the variability in the orders placed by each agent in the supply chain.',
    "        The formula for the company's/agent's local bullwhip effect is the ratio of the standard deviation to the mean of the order quantities:",
    '        np.std(order_history)/np.mean(order_history).',
    '        The higher the value of this ratio, the higher the bullwhip effect (undersirable).',
    '        The global bullwhip effect in the supply chain is the product of the local bullwhip effects of each company/agent in the sequential supply chain.',
    '        Each agent has its own values for inventory, backlog, and orders.',
    '        The objective of the conversation is for each agent to decide how much to order in order to minimize the overall bullwhip effect.',
    '        Keep in mind that it is also acceptable to not order any inventory at all.',
    '        The order amount should be a number between 0 and {max_ordering_amount}, inclusive.',
    "        Each agent has already made a tentative decision without considering the other agent's information. ",
    '        This tentative decision is shared with the other agent before the conversation starts.',
    '        This tentative decision is not binding and can be changed based on the new information that the agent acquires.',
    '        Here is the conversation so far:',
    '',
    '',
])


def agents_info_sharing_baseline(state: AgentState) -> AgentState:
    if bullwhip_boolean:
        state['messages_simple'].append(convo_prompt_bullwhip.format(max_ordering_amount=AGENT_MAPPING[state['aid']].max_ordering_capacity, num_agents=len(AGENT_MAPPING), max_agent_indexing=len(AGENT_MAPPING)-1))
    else:
        state['messages_simple'].append(convo_prompt_costs.format(max_ordering_amount=AGENT_MAPPING[state['aid']].max_ordering_capacity))

    state['messages_simple'].append(f"Agent{state['aid']}: Hello Agent{state['aid'] + 1}!")
    state['messages_simple'].append(f"Agent{state['aid']+1}: Hello Agent{state['aid']}!")

    initial_message_current = f"Agent{state['aid']} shares information relative to itself. Here is the info: {AGENT_MAPPING[state['aid']].prompt_agent_info}. END OF INFO on Agent{state['aid']}. "
    initial_message_next = f"Agent{state['aid']+1} shares information relative to itself. Here is the info: {AGENT_MAPPING[state['aid']+1].prompt_agent_info}. END OF INFO on Agent{state['aid']+1}."

    state['messages_simple'].append(initial_message_current)
    state['messages_simple'].append(initial_message_next)

    state['messages_simple'].append(f"Agent{state['aid']} has made a tentative decision on the order amount before sharing information with Agent{state['aid']+1}. This tentative decision is: {tentative_decision[state['aid']]}")
    state['messages_simple'].append(f"Agent{state['aid']+1} has made a tentative decision on the order amount before sharing information with Agent{state['aid']}. This tentative decision is: {tentative_decision[state['aid']+1]}")

    if state['communication_boolean']:
        # The EOQ / predicted demand is shared even without --use_tool. In cost runs it then reads "None";
        # in bullwhip runs the EOQ can be "nan" (zero mean demand).
        if bullwhip_boolean:
            state['messages_simple'].append("Have a conversation about how much to order in order to minimize the overall bullwhip effect of the sequential supply chain.")
            state['messages_simple'].append("Use the Economic Order Quantites (EOQs) shared by each agent as upper and lower bound for the negotiation. Try to agree on the amount to order by the end of the conversation. By using your EOQs as upper and lower bounds for the negotiation, you will minimize the bullwhip effect in the supply chain.")
            state['messages_simple'].append(f"Agent{state['aid']}: My EOQ is {AGENT_MAPPING[state['aid']].eoq}; I am willing to negotiate how much to order in order to minimize the bullwhip effect.")
            state['messages_simple'].append(f"Agent{state['aid']+1}: My EOQ is {AGENT_MAPPING[state['aid']+1].eoq}; I am willing to negotiate how much to order in order to minimize the bullwhip effect.")
        else:
            state['messages_simple'].append("Have a conversation about how much to order in order to minimize the overall global costs of the sequential supply chain.")
            state['messages_simple'].append("Use the Predicted Demand shared by each agent as upper and lower bound for the negotiation. Try to agree on the amount to order by the end of the conversation. By using your Predicted Demand as upper and lower bounds for the negotiation, you will minimize the global costs in the supply chain.")
            state['messages_simple'].append(f"Agent{state['aid']}: My Predicted Demand is {AGENT_MAPPING[state['aid']].tool_result}; I am willing to negotiate how much to order to minimize the global costs.")
            state['messages_simple'].append(f"Agent{state['aid']+1}: My Predicted Demand is {AGENT_MAPPING[state['aid']+1].tool_result}; I am willing to negotiate how much to order to minimize the global costs.")

    logger.info(f"Current messagesx info-share: {state['messages']}")
    logger.info(f"Current messages_simple info-share: {state['messages_simple']}")
    return state


def agent_initiates(state: AgentState) -> AgentState:
    logger.info(f"Agent {state['aid']} initiates conversation pass with Agent {state['aid']+1}\n")
    convo_so_far = "".join([msg for msg in state['messages_simple']])
    agent = AGENT_MAPPING[state['aid']]
    logger.info(f"Prompt string length: {len(convo_so_far)}")
    logger.info(f"openai tokens prompt: {num_tokens_from_string(convo_so_far, 'cl100k_base')}")
    promptx = convo_so_far + f"What is Agent{state['aid']}'s response to Agent{state['aid']+1}? Please provide only the response for Agent{state['aid']} in triple square brackets, e.g. [[[18]]]. Your response:"
    response = agent.invoke_convo_pass(promptx, summarize_or_convo=True)
    state['messages_simple'].append(f"Agent{state['aid']}: {response}")
    logger.info("finished agent_initiates")
    return state


def agent_responds(state: AgentState) -> AgentState:
    logger.info(f"Agent {state['aid']+1} responds in this pass to Agent {state['aid']}\n")
    convo_so_far = "".join([msg for msg in state['messages_simple']])
    agent = AGENT_MAPPING[state['aid']+1]
    logger.info(f"PROMPTX: {len(convo_so_far)}")
    promptx = convo_so_far + f"What is Agent{state['aid']+1}'s response to Agent{state['aid']}? Please provide only the response for Agent{state['aid']+1} in triple square brackets, e.g. [[[18]]]. Your response:"
    logger.info(f"openai tokens promptx: {num_tokens_from_string(convo_so_far, 'cl100k_base')}")
    response = agent.invoke_convo_pass(promptx, summarize_or_convo=True)
    state['messages_simple'].append(f"Agent{state['aid']+1}: {response}")
    logger.info("finished agent_responds")
    state['counter'] += 1
    return state


def agent_agreement(state: AgentState) -> AgentState:
    logger.info("Start of agent_agreement\n")
    conclusive_p_1 = f"Agent{state['aid']}, what is your final decision on the amount to order, given the shared information from the other agent? Provide only a number between 0 and {AGENT_MAPPING[state['aid']].max_ordering_capacity} as your answer. Provide your answer in triple square brackets, e.g. [[[18]]]. Your answer:"
    state['messages_simple'].append(conclusive_p_1)
    agent_downstream = AGENT_MAPPING[state['aid']]
    relevant_messages = [msg for msg in state['messages_simple']]
    conclusive_prompt_1 = ""
    conclusive_prompt_1 += "\n".join([
        f"Next msg: {msg}" for msg in relevant_messages
    ])

    final_prompt_1 = f"""You now represent agent {state['aid']}. You have had a conversation with agent {state['aid']+1} about the amount of inventory to order. Here is the conversation you had:\n"""
    if communication_boolean:
        final_prompt_1 += f"It is important that you agree on a common order amount with agent {state['aid']+1} in order to minimize {agreement_objective()} in the supply chain. "
    else:
        final_prompt_1 += "Each agent should make an individual decision, not the same decision as the agent it is conversing with."
    final_prompt_1 += conclusive_prompt_1
    logger.info(f"openai tokens prompt: {num_tokens_from_string(final_prompt_1, 'cl100k_base')}")
    logger.info(f"Prompt zzzzz: {final_prompt_1}")
    response_downstream = agent_downstream.invoke_convo_pass(final_prompt_1, summarize_or_convo=False)
    final_response_1 = f"Agent{state['aid']} final decision: {response_downstream}"
    state['messages_simple'].append(f"{final_response_1}")

    conclusive_p_2 = f"Agent{state['aid']+1}, what is your final decision on the amount to order, given the shared information from the other agent? Provide only a number between 0 and {AGENT_MAPPING[state['aid']].max_ordering_capacity} as your answer."
    state['messages_simple'].append(conclusive_p_2)
    agent_upstream = AGENT_MAPPING[state['aid']+1]
    relevant_messages = [msg for msg in state['messages_simple']]
    conclusive_prompt_2 = ""
    conclusive_prompt_2 += "\n".join([
        f"Next msg: {msg}" for msg in relevant_messages
    ])
    final_prompt_2 = f"""You now represent agent {state['aid']+1}. You have had a conversation with agent {state['aid']} about the amount of inventory to order. Here is the conversation you had:\n"""
    if communication_boolean:
        final_prompt_2 += f"It is important that you agree on a common order amount with agent {state['aid']} in order to minimize {agreement_objective()} in the supply chain. "
    else:
        final_prompt_2 += "Each agent should make an individual decision, not the same decision as the agent it is conversing with."
    final_prompt_2 += conclusive_prompt_2
    logger.info(f"openai tokens prompt: {num_tokens_from_string(final_prompt_2, 'cl100k_base')}")
    response_upstream = agent_upstream.invoke_convo_pass(final_prompt_2, summarize_or_convo=False)
    final_response_2 = f"Agent{state['aid']+1} final decision: {response_upstream}"
    state['messages_simple'].append(f"{final_response_2}")
    final_response = f"Final decisions from conversation between Agent{state['aid']} and Agent{state['aid']+1}. Agent{state['aid']}'s final decision is to order {response_downstream}; Agent{state['aid']+1}'s final decision is to order {response_upstream}."
    state['final_decision'] = final_response
    logger.info(f"FINISHED agent_agreement; final_decision in agent_agreement: {final_response}")
    return state


def agent_summarizes(state: AgentState) -> AgentState:
    relevant_messages = [msg for msg in state['messages_simple']]
    logger.info("START agent_summarizes")
    logger.info(f"Relevant messages length: {len(relevant_messages)}")
    logger.info(f"messagesx length: {len(state['messages'])}")
    logger.info(f"messages_simple length: {len(state['messages_simple'])}")
    logger.info(f"messages_simple: {state['messages_simple']}")
    logger.info(f"messagesx: {state['messages']}")

    if relevant_messages:
        summary_prompt_1 = f"Summarize the following conversation between Agents {state['aid']} and {state['aid']+1}:\n"
        summary_prompt_1 += "\n".join([f"Next msg: {msg}" for msg in relevant_messages])
        summary_prompt_2 = summary_prompt_1 + "[EOS]"
        logger.info(f"SUMMARY PROMPT: {summary_prompt_2}")
        agent = AGENT_MAPPING[state['aid']]
        logger.info("END OF SUMMARY PROMPT \n")
        logger.info(f"Prompt string length: {len(summary_prompt_2)}")
        logger.info(f"openai tokens prompt: {num_tokens_from_string(summary_prompt_2, 'cl100k_base')}")
        summary = agent.invoke_convo_pass(summary_prompt_2, summarize_or_convo=True)
    else:
        summary = f"Agent{state['aid']} did not have any significant conversation."

    if state['aid'] not in state['summaries']:
        state['summaries'][state['aid']] = summary
    logger.info("FINISHED agent_summarizes")
    return state


def should_continue_to_agreement(state: AgentState) -> Literal["agent_initiates", "agent_agreement"]:
    if state['counter'] == state['num_iter']:
        return "agent_agreement"
    return "agent_initiates"


def create_conversation_graph(aid: int, actual_observations: list[list[int]], num_iter: int, communication_boolean: bool, messages_simple: list[str], summariesx: list[str]) -> StateGraph:
    workflow = StateGraph(AgentState)

    def initial_state(state: AgentState):
        return {
            "summaries": summariesx,
            "metadata": {},
            "aid": aid,
            "actual_observations": actual_observations,
            "communication_boolean": communication_boolean,
            "counter": 0,
            "num_iter": num_iter-1,  # --num_iter N gives N-1 LLM exchanges per pair
            "final_decision": None,
            "messages_simple": messages_simple
        }

    workflow.add_node("entry_point", initial_state)
    workflow.add_node("agent_to_agent_info_sharing", agents_info_sharing_baseline)
    workflow.add_edge("entry_point", "agent_to_agent_info_sharing")

    if communication_boolean:
        # info sharing -> initiates -> responds, repeated num_iter-1 times, then agreement
        workflow.add_node("agent_initiates", agent_initiates)
        workflow.add_edge("agent_to_agent_info_sharing", "agent_initiates")
        workflow.add_node("agent_responds", agent_responds)
        workflow.add_edge("agent_initiates", "agent_responds")

    workflow.add_node("agent_agreement", agent_agreement)
    workflow.add_node("agent_summarizes", agent_summarizes)

    if communication_boolean:
        workflow.add_conditional_edges("agent_responds", should_continue_to_agreement)
    else:
        workflow.add_edge("agent_to_agent_info_sharing", "agent_agreement")  # information sharing only: straight to the final decision

    workflow.add_edge("agent_agreement", "agent_summarizes")
    workflow.set_entry_point("entry_point")
    workflow.add_edge("agent_summarizes", END)
    memory = MemorySaver()
    return workflow.compile(checkpointer=memory)


class Runner(object):

    def __init__(self, config, max_inventory_capacity, max_ordering_capacity):
        logger.info("Initializing Runner with config")
        self.all_args = config['all_args']

        global bullwhip_boolean
        bullwhip_boolean = self.all_args.bullwhip
        global fix_agreement_wording
        fix_agreement_wording = self.all_args.fix_agreement_wording

        # Negotiation (True) vs information sharing only (False); see create_conversation_graph.
        global communication_boolean
        communication_boolean = (self.all_args.algorithm_name == "communication") and not self.all_args.info_sharing

        global use_tool_llm
        use_tool_llm = self.all_args.use_tool

        global num_iter
        num_iter = self.all_args.num_iter
        if communication_boolean and num_iter < 2:
            raise ValueError("--num_iter must be >= 2 (the graph runs num_iter - 1 LLM exchanges per pair)")

        self.eval_envs = config['eval_envs']
        self.num_agents = config['num_agents']

        self.algorithm_name = self.all_args.algorithm_name

        self.max_inventory_capacity = max_inventory_capacity
        self.max_ordering_capacity = max_ordering_capacity

    def initialize_agents(self, agent_type):
        logger.info(f"Initializing agents of type {agent_type}")
        if agent_type == "heuristic" or agent_type == "heuristic_with_tool" or agent_type == "heuristic_chen":
            self.agents = [HeuristicAgent(i, self.max_inventory_capacity[i], fix_forecast_tool=self.all_args.fix_forecast_tool, max_ordering_capacity=self.max_ordering_capacity[i]) for i in range(self.num_agents)]
        elif agent_type == "llm":
            self.agents = [LlmSimpleAgent(i, self.max_inventory_capacity[i], self.max_ordering_capacity[i], use_tool_llm, bullwhip_boolean, model_name=self.all_args.model_name, thinking_budget=self.all_args.thinking_budget, fix_forecast_tool=self.all_args.fix_forecast_tool) for i in range(self.num_agents)]
        elif agent_type == "convo_type_2":
            # inspired by AutoGen paper: each node in the LangGraph is an agent
            self.agents = [LlmSimpleAgent(i, self.max_inventory_capacity[i], self.max_ordering_capacity[i], use_tool_llm, bullwhip_boolean, model_name=self.all_args.model_name, thinking_budget=self.all_args.thinking_budget, fix_forecast_tool=self.all_args.fix_forecast_tool) for i in range(self.num_agents)]
            global AGENT_MAPPING
            AGENT_MAPPING = {i: self.agents[i] for i in range(self.num_agents)}
        else:
            logger.error(f"Agent type {agent_type} is not implemented")
            raise NotImplementedError

    def run(self):
        if self.algorithm_name == "communication":
            agent_types = ["convo_type_2"]
        elif self.algorithm_name == "heuristic":
            agent_types = ["heuristic_with_tool"]
        elif self.algorithm_name == "heuristic_ss":
            agent_types = ["heuristic"]
        elif self.algorithm_name == "heuristic_chen":
            agent_types = ["heuristic_chen"]
        else:
            agent_types = ["llm"]

        for agent_type in agent_types:
            logger.info(f"Running simulation for agent type: {agent_type}")
            self.initialize_agents(agent_type)
            cumulative_global_costs, overall_bw = self.run_single_agent(agent_type)

        return cumulative_global_costs[-1], overall_bw

    def run_single_agent(self, agent_type):
        global number_of_tokens
        number_of_tokens = 0

        actions = []
        observations, _ = self.eval_envs.reset()

        if observations is None:
            logger.error("Initial observations from environment are None.")
            raise ValueError("Initial observations from environment are None.")

        if isinstance(observations[0], np.ndarray):
            logger.debug(f"Shape of the numpy array in observations: {observations[0].shape}")

        step_counter = 0

        backlogs = [[] for _ in range(self.num_agents)]
        orders = [[] for _ in range(self.num_agents)]
        in_transit_orders = [[] for _ in range(self.num_agents)]
        cumulative_global_costs = []

        # final_decisions_post_convo and final_summaries_post_convo collect all conversation
        # results per agent across all pairs; passed to act_after_convo_type_2 at step end.
        while True:
            final_decisions_post_convo = [[] for i in range(self.num_agents)]
            final_summaries_post_convo = [[] for i in range(self.num_agents)]
            actions = []  # Reset actions at the beginning of each step
            logger.info(f"STEP: {step_counter}")
            actual_observations = observations[0]

            logger.debug(f"Step {step_counter}: actual_observations {actual_observations}")

            for agent_id in range(self.num_agents):
                in_transit_orders[agent_id] = []
                for i in range(self.eval_envs.env_list[0].lead_time):
                    in_transit_orders[agent_id].append(actual_observations[agent_id][i + 3])

                backlogs[agent_id].append(actual_observations[agent_id][1])
                orders[agent_id].append(actual_observations[agent_id][2])

                logger.debug("----------------------------------------------------------------------------------------------------------------------------------------------------------------")
                logger.debug(f"STEP {step_counter}")
                logger.debug(f"AGENT {agent_id}")
                logger.debug(f"Storing observation for agent {agent_id} at step {step_counter}: {actual_observations[agent_id]}")

                if actual_observations[agent_id] is None:
                    logger.error("Received None observation for an agent.")
                    raise ValueError("Received None observation for an agent.")

                if agent_type == "heuristic":
                    actions.append(self.agents[agent_id].act(actual_observations[agent_id]))

                elif agent_type == "heuristic_with_tool" or agent_type == "heuristic_chen":
                    demand_counter = step_counter + 1
                    if agent_id != 0:
                        demand = [o + b for o, b in zip(orders[agent_id-1][-prev_demand_obs:], backlogs[agent_id][-prev_demand_obs:])]
                        demand_chen = [d + b for d, b in zip(self.eval_envs.env_list[0].demand_list[:demand_counter][-prev_demand_obs:], backlogs[0][-prev_demand_obs:])]
                    else:
                        demand = [d + b for d, b in zip(self.eval_envs.env_list[0].demand_list[:demand_counter][-prev_demand_obs:], backlogs[agent_id][-prev_demand_obs:])]
                        demand_chen = [d + b for d, b in zip(self.eval_envs.env_list[0].demand_list[:demand_counter][-prev_demand_obs:], backlogs[0][-prev_demand_obs:])]

                    if agent_type == "heuristic_chen":
                        actions.append(self.agents[agent_id].act_chen(demand_chen))
                    else:
                        actions.append(self.agents[agent_id].act_with_tool_prediction_model(demand, actual_observations[agent_id], bullwhip_boolean))

                elif agent_type == "llm":
                    objective_function = (
                        # H/B/C are indexed [agent_id + 1] here but [agent_id] in serial.py; equivalent only while all costs are 1.
                        "Minimize the total cost, where the total cost is the sum of:\n"
                        f"Holding cost: inventory level * ({self.eval_envs.env_list[0].H[agent_id + 1]})\n"
                        f"+ Backlog cost: backlog level * ({self.eval_envs.env_list[0].B[agent_id + 1]})\n"
                        f"+ Ordering cost: order quantity * ({self.eval_envs.env_list[0].C[agent_id + 1]})\n"
                        f"+ Fixed cost: a fixed cost (= {self.eval_envs.env_list[0].F_C}) if the order quantity is greater than zero")

                    current_cumulative_local_cost = self.eval_envs.env_list[0].cumulative_local_costs[agent_id]
                    demand_counter = step_counter + 1

                    # Demand for agent i > 0: orders[i-1] (orders received by agent i-1) plus own backlog
                    latest_actions = self.eval_envs.env_list[0].action_history[agent_id][-prev_demand_obs:]
                    lead_time = self.eval_envs.env_list[0].lead_time

                    logger.debug(f"In transit orders for agent {agent_id}: {in_transit_orders[agent_id]}")

                    if agent_id != 0:
                        demand_downstream_for_agents_after_0 = [o + b for o, b in zip(orders[agent_id-1][-prev_demand_obs:], backlogs[agent_id][-prev_demand_obs:])]
                        logger.debug(f"backlog of agent i at time t, i={agent_id}: {backlogs[agent_id][-prev_demand_obs:]}")
                        logger.debug(f"quantity of orders placed by downstream actor i-1 at time t, i={agent_id}: {orders[agent_id-1][-prev_demand_obs:]}")
                        actions.append(self.agents[agent_id].act(actual_observations[agent_id], demand_downstream_for_agents_after_0, current_cumulative_local_cost, objective_function, latest_actions, lead_time, in_transit_orders[agent_id]))
                    else:
                        demand_agent_0 = [d + b for d, b in zip(self.eval_envs.env_list[0].demand_list[:demand_counter][-prev_demand_obs:], backlogs[agent_id][-prev_demand_obs:])]
                        logger.debug(f"backlog of agent i at time t, i={agent_id}: {backlogs[agent_id][-prev_demand_obs:]}")
                        logger.debug(f"quantity of orders placed by downstream actor i-1 at time t, i={agent_id}: {self.eval_envs.env_list[0].demand_list[:demand_counter][-prev_demand_obs:]}")
                        actions.append(self.agents[agent_id].act(actual_observations[agent_id], demand_agent_0, current_cumulative_local_cost, objective_function, latest_actions, lead_time, in_transit_orders[agent_id]))

                elif agent_type == "convo_type_2":
                    print(f"Running conversing agent {agent_id} at step {step_counter}\n")
                    logger.debug(f"Running conversing agent {agent_id} at step {step_counter}\n")

                    global tentative_decision
                    # Without --fix_tentative_decisions the list is reset for every agent_id, so only the (0,1)
                    # conversation sees the real tentative decisions. The (1,2) conversation and the final prompts see 0.
                    if agent_id == 0 or not self.all_args.fix_tentative_decisions:
                        tentative_decision = [0 for _ in range(self.num_agents)]

                    objective_function = ["" for _ in range(self.num_agents)]
                    current_cumulative_local_cost = [0 for _ in range(self.num_agents)]

                    if agent_id == 0:  # All solo decisions are made before the conversation starts
                        for i in range(self.num_agents):
                            logger.info(f"Making tentative decision for agent {i} before conversation starts.")
                            # H/B/C are indexed [i + 1] here but [i] in serial.py; equivalent only while all costs are 1.
                            objective_function[i] = (
                                "Minimize the total cost, where the total cost is the sum of:\n"
                                f"Holding cost: inventory level * ({self.eval_envs.env_list[0].H[i + 1]} = inventory holding cost for single item)\n"
                                f"+ Backlog cost: backlog level * ({self.eval_envs.env_list[0].B[i + 1]} = backlog cost for single item)\n"
                                f"+ Ordering cost: order quantity * ({self.eval_envs.env_list[0].C[i + 1]} = ordering cost for single item)\n"
                                f"+ Fixed cost: a fixed cost (= {self.eval_envs.env_list[0].F_C}) if the order quantity is greater than zero")

                            current_cumulative_local_cost[i] = self.eval_envs.env_list[0].cumulative_local_costs[i]
                            demand_counter = step_counter + 1

                            # Demand for agent i > 0: orders[i-1] (orders received by agent i-1) plus own backlog
                            latest_actions = self.eval_envs.env_list[0].action_history[i][-prev_demand_obs:]
                            lead_time = self.eval_envs.env_list[0].lead_time

                            if i != 0:
                                demand_downstream_for_agents_after_0 = [o + b for o, b in zip(orders[i-1][-prev_demand_obs:], backlogs[i][-prev_demand_obs:])]
                                logger.debug(f"backlog of agent i at time t, i={i}: {backlogs[i][-prev_demand_obs:]}")
                                logger.debug(f"quantity of orders placed by downstream actor i-1 at time t, i={i}: {orders[i-1][-prev_demand_obs:]}")
                                tentative_decision[i] = self.agents[i].act(actual_observations[i], demand_downstream_for_agents_after_0, current_cumulative_local_cost[i], objective_function[i], latest_actions, lead_time, in_transit_orders[i])
                            else:
                                demand_agent_0 = [d + b for d, b in zip(self.eval_envs.env_list[0].demand_list[:demand_counter][-prev_demand_obs:], backlogs[i][-prev_demand_obs:])]
                                logger.debug(f"backlog of agent i at time t, i={i}: {backlogs[i][-prev_demand_obs:]}")
                                logger.debug(f"quantity of orders placed by downstream actor i-1 at time t, i={i}: {self.eval_envs.env_list[0].demand_list[:demand_counter][-prev_demand_obs:]}")
                                tentative_decision[i] = self.agents[i].act(actual_observations[i], demand_agent_0, current_cumulative_local_cost[i], objective_function[i], latest_actions, lead_time, in_transit_orders[i])

                            logger.info(f"Agent {i} tentative decision: {tentative_decision[i]}")

                    logger.info("NOW THINGS CHANGE.")

                    if agent_id < len(self.agents)-1:
                        config = {"configurable": {"thread_id": f"agent{agent_id}_agent{agent_id+1}"}, "recursion_limit": 100}
                        messages_simple = []
                        summariesx = ["" for _ in range(self.num_agents)]
                        logger.info(f"Starting Graph for Conversation between Agent {agent_id} and Agent {agent_id + 1}")
                        app = create_conversation_graph(agent_id,actual_observations.tolist(), num_iter, communication_boolean, messages_simple, summariesx)
                        initial_state = AgentState(metadata={})
                        result = app.invoke(initial_state, config=config)

                        # Both agents of the pair keep the result of this conversation
                        final_decisions_post_convo[agent_id].append(result["final_decision"])
                        final_decisions_post_convo[agent_id + 1].append(result["final_decision"])
                        final_summaries_post_convo[agent_id].append(result["summaries"][agent_id])
                        final_summaries_post_convo[agent_id + 1].append(result["summaries"][agent_id])

                        print("RESULT FROM GRAPH - SUMMARY:", result["final_decision"])
                        print("END OF SUMMARY")
                        logger.info(f"Ending Graph for Conversation between Agent {agent_id} and Agent {agent_id + 1}")

                        # In convo_type_2: only communication here; decisions come after ALL convo passes.
                        # Short-term memory is preserved in each agent node via the agent state.

                if agent_type != "convo_type_2":
                    if step_counter >= len(self.eval_envs.env_list[0].demand_list):
                        break

            # After all agent conversations: each agent makes its final decision for convo_type_2.
            if agent_type == "convo_type_2":
                for agent_id in range(self.num_agents):
                    all_final_decisions_current_agent = ""
                    all_final_summaries_current_agent = ""
                    for i in range(len(final_decisions_post_convo[agent_id])):
                        all_final_decisions_current_agent += final_decisions_post_convo[agent_id][i] + "; "
                        all_final_summaries_current_agent += str(final_summaries_post_convo[agent_id][i]) + "; "
                        logger.info(f"Agent {agent_id} final decisions after convo pass {i}: {final_decisions_post_convo[agent_id][i]}")
                        logger.info(f"Agent {agent_id} final summaries after convo pass {i}: {final_summaries_post_convo[agent_id][i]}")

                    decision_after_convo = self.agents[agent_id].act_after_convo_type_2(all_final_decisions_current_agent, all_final_summaries_current_agent, tentative_decision[agent_id])

                    actions.append(decision_after_convo)
                    number_of_tokens = int(number_of_tokens)

            # Once all agents decide order amounts, step the environment
            if step_counter >= len(self.eval_envs.env_list[0].demand_list):
                break

            observations, rewards, dones, info = self.eval_envs.step(actions)
            cumulative_global_costs.append(self.eval_envs.get_cumulative_global_cost())

            step_counter += 1
            if np.all(dones):
                break

        for agent_id in range(self.num_agents):
            number_of_tokens += self.agents[agent_id].number_of_tokens

        bullwhip_effects = self.eval_envs.env_list[0].get_eval_bw_res()
        overall_bw = 1
        for k, bw_effect in enumerate(bullwhip_effects):
            print(f"Bullwhip effect for Agent {k + 1} = {bw_effect}")
            logger.info(f"Bullwhip effect for Agent {k + 1} = {bw_effect}")
            overall_bw *= bw_effect

        logger.debug(f"Total cumulative global costs: {cumulative_global_costs[-1]}")
        print(f"Total cumulative global costs: {cumulative_global_costs[-1]}")
        logger.debug(f"Total bullwhip effect: {overall_bw}")
        print(f"Total bullwhip effect: {overall_bw}")
        print(f"Actions: {actions}")
        print(f"Total number of tokens END OF RUN: {number_of_tokens}")

        return cumulative_global_costs, overall_bw
