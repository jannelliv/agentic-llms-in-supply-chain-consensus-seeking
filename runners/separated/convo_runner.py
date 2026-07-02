    

import time

import requests

import json

import os

import numpy as np

from scipy.interpolate import interp1d

from itertools import chain

import torch

from typing import Annotated, Literal, TypedDict, Any, Set, Dict, List

from tensorboardX import SummaryWriter

from dotenv import load_dotenv

from utils.separated_buffer import SeparatedReplayBuffer

from utils.util import update_linear_schedule

from algorithms.HeuristicAgent import HeuristicAgent

from algorithms.LlmSimpleAgent import LlmSimpleAgent

from algorithms.SimpleConvoAgent import SimpleConvoAgent

from algorithms.LlmJsonAgent import LlmJsonAgent

from IPython.display import Image, display



import matplotlib

matplotlib.use('Agg')  

import matplotlib.pyplot as plt

import wandb

import logging

import time

from langgraph.checkpoint import MemorySaver

from langgraph.graph import END, StateGraph

from langgraph.prebuilt import ToolNode

from langgraph.graph.message import add_messages

from langchain_core.tools import tool

from langchain import hub

from langchain.agents import (AgentExecutor, create_react_agent)

import tiktoken

import backoff



encoding = tiktoken.get_encoding("cl100k_base") #encoding for gpt-4o



def num_tokens_from_string(string: str, encoding_name: str) -> int:

    """Returns the number of tokens in a text string."""

    encoding = tiktoken.get_encoding(encoding_name)

    num_tokens = len(encoding.encode(string))

    return num_tokens



load_dotenv()



logger = logging.getLogger('train_env_logger')



#Global Variables for distributed decision making frameworks:

num_iter = 3 #number of iterations for the conversation between agents

communication_boolean = True #whether agents communicate or not

share_tentative_decision_during_convo = True #Kept this fixed to TRUE during all experiments!

include_max_inventory_capacity = False #Kept this fixed to FALSE during all experiments!

#prev_demand_obs has strong impact on performance of EOQ tool measurement

#prev_demand_obs Should be set to a value higher that 10, otherwise bw > 1, which we don't want

prev_demand_obs = 30  

use_tool_llm = False #whether the LLM agent use the tool or not

bullwhip_boolean = False # If this is set to False, we focus on the global costs metric

#If bullwhip is set to True, then the objective is to minimize the bullwhip effect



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



convo_prompt_costs = """

        This is a conversation between two neighboring agents about the amount of inventory which they should each order in order to minimize the costs of the supply chain.

        Each agent represents a company in a sequential supply chain. The lower-number agent orders a certain amount from the higher-number agent.

        The downstream agent always has the name with the lower number, and the upstream agent has the name with the higher number, for example, a conversation between Agent0 and Agent1 means that Agent0 is downstream and Agent1 is upstream.

        Each agent has its own values for inventory, backlog, and orders, which are shared with the other agent.

        The objective of the conversation is for each agent to decide how much to order in order to minimize the overall costs in the supply chain.

        Keep in mind that it is also acceptable to not order any inventory at all.

        The order amount should be a number between 0 and {max_ordering_amount}, inclusive.

        Each agent has already made a tentative decision, made without considering the other agent's information. This tentative decision is shared with the other agent before the conversation starts.

        This tentative decision is not binding and can be changed based on the new information that the agent acquires.

        Here is the conversation so far:



"""



convo_prompt_bullwhip = """

        This is a conversation between two neighboring agents about the amount of inventory which they should each order.

        Your objective is to minimize your local bullwhip effect and the bullwhip effect in the

        entire sequential supply chain.

        Each agent represents a company in a sequential supply chain, indexing starts downstream and starts from 0.

        So agent 0 is the most downstream agent and ships directly to the consumer.

        Agent 0 orders from agent 1, agent 1 orders from agent 2, and so on.

        This supply chain has {num_agents} agents in total, and the agents are indexed from 0 to {max_agent_indexing}.

        The lower-number agent/company orders a certain amount from the higher-number agent/company.

        The bullwhip effect for each company/agent/tier/echelon is a measure of the variability in the orders placed by each agent in the supply chain.

        The formula for the company's/agent's local bullwhip effect is the ratio of the standard deviation to the mean of the order quantities:

        np.std(order_history)/np.mean(order_history).

        The higher the value of this ratio, the higher the bullwhip effect (undersirable).

        The global bullwhip effect in the supply chain is the product of the local bullwhip effects of each company/agent in the sequential supply chain.

        Each agent has its own values for inventory, backlog, and orders.

        The objective of the conversation is for each agent to decide how much to order in order to minimize the overall bullwhip effect.

        Keep in mind that it is also acceptable to not order any inventory at all.

        The order amount should be a number between 0 and {max_ordering_amount}, inclusive.

        Each agent has already made a tentative decision without considering the other agent's information.

        This tentative decision is shared with the other agent before the conversation starts.

        This tentative decision is not binding and can be changed based on the new information that the agent acquires.

        Here is the conversation so far:



"""

   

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

    if share_tentative_decision_during_convo:

        #Decide whether you want to share tentative decision with the agents before the conversation starts

        state['messages_simple'].append(f"Agent{state['aid']} has made a tentative decision on the order amount before sharing information with Agent{state['aid']+1}. This tentative decision is: {tentative_decision[state['aid']]}")

        state['messages_simple'].append(f"Agent{state['aid']+1} has made a tentative decision on the order amount before sharing information with Agent{state['aid']}. This tentative decision is: {tentative_decision[state['aid']+1]}")

    if state['communication_boolean']:

            if bullwhip_boolean:

                state['messages_simple'].append(f"Have a conversation about how much to order in order to minimize the overall bullwhip effect of the sequential supply chain.")

                state['messages_simple'].append(f"Use the Economic Order Quantites (EOQs) shared by each agent as upper and lower bound for the negotiation. Try to agree on the amount to order by the end of the conversation. By using your EOQs as upper and lower bounds for the negotiation, you will minimize the bullwhip effect in the supply chain.")

                state['messages_simple'].append(f"Agent{state['aid']}: My EOQ is {AGENT_MAPPING[state['aid']].eoq}; I am willing to negotiate how much to order in order to minimize the bullwhip effect.")

                state['messages_simple'].append(f"Agent{state['aid']+1}: My EOQ is {AGENT_MAPPING[state['aid']+1].eoq}; I am willing to negotiate how much to order in order to minimize the bullwhip effect.")

            else:            

                state['messages_simple'].append(f"Have a conversation about how much to order in order to minimize the overall global costs of the sequential supply chain.")

                state['messages_simple'].append(f"Use the Predicted Demand shared by each agent as upper and lower bound for the negotiation. Try to agree on the amount to order by the end of the conversation. By using your Predicted Demand as upper and lower bounds for the negotiation, you will minimize the global costs in the supply chain.")

                state['messages_simple'].append(f"Agent{state['aid']}: My Predicted Demand is {AGENT_MAPPING[state['aid']].tool_result}; I am willing to negotiate how much to order to minimize the global costs.")

                state['messages_simple'].append(f"Agent{state['aid']+1}: My Predicted Demand is {AGENT_MAPPING[state['aid']+1].tool_result}; I am willing to negotiate how much to order to minimize the global costs.")

    logger.info(f"Current messagesx info-share: {state['messages']}")

    logger.info(f"Current messages_simple info-share: {state['messages_simple']}")

    return state



def agent_initiates(state: AgentState) -> AgentState:

    logger.info(f"Agent {state['aid']} initiates conversation pass with Agent {state['aid']+1}\n")

    #This is the response of agent i to agent i+1

    convo_so_far = "".join([msg for msg in state['messages_simple']])

    agent = AGENT_MAPPING[state['aid']]

    logger.info(f"Prompt string length: {len(convo_so_far)}")

    logger.info(f"openai tokens prompt: {num_tokens_from_string(convo_so_far, 'cl100k_base')}") #for openai

    #time.sleep(5)

    #ADDED promptx

    promptx = convo_so_far + f"What is Agent{state['aid']}'s response to Agent{state['aid']+1}? Please provide only the response for Agent{state['aid']} in triple square brackets, e.g. [[[18]]]. Your response:"

    response = agent.invoke_convo_pass(promptx, state['messages_simple'][-1], summarize_or_convo=True)

    #response = model.invoke(state['messages'])

    state['messages_simple'].append(f"Agent{state['aid']}: {response}")

    logger.info(f"finished agent_initiates")

    return state



def agent_responds(state: AgentState) -> AgentState:

    logger.info(f"Agent {state['aid']+1} responds in this pass to Agent {state['aid']}\n")

    #This is the response of agent i+1 to agent i

    convo_so_far = "".join([msg for msg in state['messages_simple']])

    agent = AGENT_MAPPING[state['aid']+1]

    logger.info(f"PROMPTX: {len(convo_so_far)}")

    #ADDED promptx:

    promptx = convo_so_far + f"What is Agent{state['aid']+1}'s response to Agent{state['aid']}? Please provide only the response for Agent{state['aid']+1} in triple square brackets, e.g. [[[18]]]. Your response:"

    logger.info(f"openai tokens promptx: {num_tokens_from_string(convo_so_far, 'cl100k_base')}") #for openai

    response = agent.invoke_convo_pass(promptx, state['messages_simple'][-1], summarize_or_convo=True)

    #time.sleep(5)

    #response = model.invoke("".join(f"What's your response to agent{state['aid']}",state['messages']))

    state['messages_simple'].append(f"Agent{state['aid']+1}: {response}")

    logger.info(f"finished agent_responds")

    state['counter'] += 1

    return state



def agent_agreement(state: AgentState) -> AgentState:

    logger.info(f"Start of agent_agreement\n")

    conclusive_p_1 = f"Agent{state['aid']}, what is your final decision on the amount to order, given the shared information from the other agent? Provide only a number between 0 and {AGENT_MAPPING[state['aid']].max_ordering_capacity} as your answer. Provide your answer in triple square brackets, e.g. [[[18]]]. Your answer:"

    state['messages_simple'].append(conclusive_p_1)

    agent_downstream = AGENT_MAPPING[state['aid']]

    relevant_messages = [msg for msg in state['messages_simple']]

    conclusive_prompt_1 = f""

    conclusive_prompt_1 += "\n".join([

        f"Next msg: {msg}" for msg in relevant_messages

    ])

   

    final_prompt_1 = f"""You now represent agent {state['aid']}. You have had a conversation with agent {state['aid']+1} about the amount of inventory to order. Here is the conversation you had:\n"""

    if communication_boolean:

        final_prompt_1 += f"It is important that you agree on a common order amount with agent {state['aid']+1} in order to minimize the global costs in the supply chain. "

    else:

        final_prompt_1 += "Each agent should make an individual decision, not the same decision as the agent it is conversing with."

    final_prompt_1 += conclusive_prompt_1

    logger.info(f"openai tokens prompt: {num_tokens_from_string(final_prompt_1, 'cl100k_base')}") #for openai

    logger.info(f"Prompt zzzzz: {final_prompt_1}")

    response_downstream = agent_downstream.invoke_convo_pass(final_prompt_1, state['messages_simple'][-1], summarize_or_convo=False)

    final_response_1 = f"Agent{state['aid']} final decision: {response_downstream}"

    state['messages_simple'].append(f"{final_response_1}")

    #time.sleep(5)

    conclusive_p_2 = f"Agent{state['aid']+1}, what is your final decision on the amount to order, given the shared information from the other agent? Provide only a number between 0 and {AGENT_MAPPING[state['aid']].max_ordering_capacity} as your answer."

    state['messages_simple'].append(conclusive_p_2)

    agent_upstream = AGENT_MAPPING[state['aid']+1]

    relevant_messages = [msg for msg in state['messages_simple']]

    conclusive_prompt_2 = f""

    conclusive_prompt_2 += "\n".join([

        f"Next msg: {msg}" for msg in relevant_messages

    ])

    final_prompt_2 = f"""You now represent agent {state['aid']+1}. You have had a conversation with agent {state['aid']} about the amount of inventory to order. Here is the conversation you had:\n"""

    if communication_boolean:

        final_prompt_2 += f"It is important that you agree on a common order amount with agent {state['aid']} in order to minimize the global costs in the supply chain. "

    else:

        final_prompt_2 += "Each agent should make an individual decision, not the same decision as the agent it is conversing with."

    final_prompt_2 += conclusive_prompt_2

    logger.info(f"openai tokens prompt: {num_tokens_from_string(final_prompt_2, 'cl100k_base')}") #for openai

    response_upstream = agent_upstream.invoke_convo_pass(final_prompt_2, state['messages_simple'][-1], summarize_or_convo=False)

    final_response_2 = f"Agent{state['aid']+1} final decision: {response_upstream}"

    state['messages_simple'].append(f"{final_response_2}")

    final_response = f"Final decisions from conversation between Agent{state['aid']} and Agent{state['aid']+1}. Agent{state['aid']}'s final decision is to order {response_downstream}; Agent{state['aid']+1}'s final decision is to order {response_upstream}."

    state['final_decision'] = final_response

    logger.info(f"FINISHED agent_agreement; final_decision in agent_agreement: {final_response}")

    return state



def agent_summarizes(state: AgentState) -> AgentState:

    relevant_messages = [msg for msg in state['messages_simple']]

    logger.info(f"START agent_summarizes")

    logger.info(f"Relevant messages length: {len(relevant_messages)}")

    logger.info(f"messagesx length: {len(state['messages'])}")

    logger.info(f"messages_simple length: {len(state['messages_simple'])}")

    logger.info(f"messages_simple: {state['messages_simple']}")

    logger.info(f"messagesx: {state['messages']}")

    #Implement the code below that creates a prompt for an openai langchain agent to summarize the relevant_messages

     # Use the LLM to generate a summary of the relevant messages

    if relevant_messages:

        summary_prompt_1 = f"Summarize the following conversation between Agents {state['aid']} and {state['aid']+1}:\n"

        summary_prompt_1 += "\n".join([f"Next msg: {msg}" for msg in relevant_messages])

        summary_prompt_2 = summary_prompt_1 + "[EOS]"

        logger.info(f"SUMMARY PROMPT: {summary_prompt_2}")

        agent = AGENT_MAPPING[state['aid']]

        logger.info(f"END OF SUMMARY PROMPT \n")

        logger.info(f"Prompt string length: {len(summary_prompt_2)}")

        #time.sleep(5)

        logger.info(f"openai tokens prompt: {num_tokens_from_string(summary_prompt_2, 'cl100k_base')}") #for openai

        summary = agent.invoke_convo_pass(summary_prompt_2, state['messages_simple'][-1], summarize_or_convo=True)

        #summary_response = model.invoke([{"role": "system", "content": summary_prompt}])

    else:

        summary = f"Agent{state['aid']} did not have any significant conversation."  

    # Store the summary in the state

    #logger.info(f"SUMMARY INSIDE agent_summarizes: {summary}")

    if state['aid'] not in state['summaries']:

        state['summaries'][state['aid']] = summary

    logger.info(f"FINISHED agent_summarizes")

    return state



def should_continue_to_agreement(state: AgentState) -> Literal["agent_initiates", "agent_agreement"]:

    if state['counter'] == state['num_iter']:

        return "agent_agreement"

    return "agent_initiates"



def create_conversation_graph(n_agents: int, aid: int, actual_observations: list[list[int]], num_iter: int, communication_boolean: bool, messages_simple: list[str], summariesx: list[str]) -> StateGraph:

    workflow = StateGraph(AgentState)

    def initial_state(state: AgentState):

        return {

            "messagesx": [],

            "message_contents": set(),

            "num": 0,

            "agent_ids": [aid, aid+1],

            "info": [],

            "summaries": summariesx,

            "metadata": {},

            "aid": aid,

            "actual_observations": actual_observations,

            "communication_boolean": communication_boolean,

            "counter": 0,

            "num_iter": num_iter-1,

            "final_decision": None,

            "messages_simple": messages_simple



        }

    workflow.add_node("entry_point", initial_state)

    # Add nodes and edges for conversation

    workflow.add_node(f"agent_to_agent_info_sharing", agents_info_sharing_baseline)

    workflow.add_edge("entry_point", f"agent_to_agent_info_sharing")



    if communication_boolean:

        #below: start of communication (optional) -> can also be implem. with alternative function "agent_communication_optional"

        workflow.add_node(f"agent_initiates", agent_initiates)

        workflow.add_edge(f"agent_to_agent_info_sharing", f"agent_initiates")

        workflow.add_node(f"agent_responds", agent_responds)

        for _ in range(num_iter):  # Repeat conversation 5 times

            workflow.add_edge(f"agent_initiates", f"agent_responds")

            #workflow.add_edge(f"agent_responds", f"agent_initiates")

       

    # Add summarization nodes and edges

    workflow.add_node(f"agent_agreement", agent_agreement)

    workflow.add_node(f"agent_summarizes", agent_summarizes)

    if communication_boolean:

        #The condition here is that counter is equal to 5, which means that the convo has been done 5 times

        workflow.add_conditional_edges(f"agent_responds", should_continue_to_agreement) #Implementation Case 3 (see notebook)

        #Implementation Case 2: workflow.add_conditional_edges(f"agent{aid}_initiates", should_continue_to_summary)

        # Old implementation: workflow.add_edge(f"agent{aid}_initiates", f"agent{aid}_summarizes") #should be conditional on the convo being done

    else:

        workflow.add_edge(f"agent_to_agent_info_sharing", f"agent_agreement") #when convo is optional

   

    workflow.add_edge(f"agent_agreement", f"agent_summarizes")

    # Set entry and finish points

    workflow.set_entry_point("entry_point")

    #workflow.set_entry_point(f"agent{aid}_agent{aid+1}_info_sharing")

    #graph.set_finish_point(END)

    workflow.add_edge(f"agent_summarizes", END)

    memory = MemorySaver() #FIXME: understand if I can use this, this is usually used for streaming

    return workflow.compile(checkpointer=memory)



#From original Toronto paper:

def _t2n(x):

    return x.detach().cpu().numpy()



class Runner(object):

    def __init__(self, config, H, B, C, F_C, DISCOUNT, max_inventory_capacity, max_ordering_capacity):

        logger.info("Initializing Runner with config")

        self.all_args = config['all_args']

        global bullwhip_boolean
        bullwhip_boolean = self.all_args.bullwhip

        #self.envs = config['envs']

        self.eval_envs = config['eval_envs']

        self.device = config['device']

        self.num_agents = config['num_agents']

        #added:

        self.observation_cache = {i: [] for i in range(self.num_agents)}

        self.observation_directory = "/home/scail/Documents/GitHub/llm-powered-agent-network/"



        #To summarize the results of the conversation btw agent i and agent i+1

        self.last_state_summary = {i: "" for i in range(self.num_agents)}

        self.final_decisions = {i: "" for i in range(self.num_agents)}



        # parameters

        self.env_name = self.all_args.env_name

        self.algorithm_name = self.all_args.algorithm_name

        self.experiment_name = self.all_args.experiment_name

        self.use_centralized_V = self.all_args.use_centralized_V

        self.use_obs_instead_of_state = self.all_args.use_obs_instead_of_state

        self.num_env_steps = self.all_args.num_env_steps

        self.episode_length = self.all_args.episode_length

        self.n_rollout_threads = self.all_args.n_rollout_threads

        self.n_eval_rollout_threads = self.all_args.n_eval_rollout_threads

        self.use_linear_lr_decay = self.all_args.use_linear_lr_decay

        self.hidden_size = self.all_args.hidden_size

        self.use_render = self.all_args.use_render

        self.recurrent_N = self.all_args.recurrent_N

        self.use_single_network = self.all_args.use_single_network

        # interval

        self.save_interval = self.all_args.save_interval

        self.use_eval = self.all_args.use_eval

        self.eval_interval = self.all_args.eval_interval

        self.log_interval = self.all_args.log_interval

        self.n_warmup_evaluations = self.all_args.n_warmup_evaluations

        self.n_no_improvement_thres = self.all_args.n_no_improvement_thres

        # dir

        self.model_dir = self.all_args.model_dir        

        self.H = H

        self.B = B

        self.C = C

        self.F_C = F_C

        self.DISCOUNT = DISCOUNT

        self.max_inventory_capacity = max_inventory_capacity

        self.max_ordering_capacity = max_ordering_capacity



        #From original Toronto paper:

        if self.use_render:

            import imageio

            self.run_dir = config["run_dir"]

            self.gif_dir = str(self.run_dir / 'gifs')

            if not os.path.exists(self.gif_dir):

                os.makedirs(self.gif_dir)

        else:

            self.run_dir = config["run_dir"]

            self.log_dir = str(self.run_dir / 'logs')

            if not os.path.exists(self.log_dir):

                os.makedirs(self.log_dir)

            self.writter = SummaryWriter(self.log_dir)

            self.save_dir = str(self.run_dir / 'models')

            if not os.path.exists(self.save_dir):

                os.makedirs(self.save_dir)



    def initialize_agents(self, agent_type, shared_model):

        logger.info(f"Initializing agents of type {agent_type}")

        if agent_type == "heuristic" or agent_type == "heuristic_with_tool":

            self.agents = [HeuristicAgent(i, self.max_inventory_capacity[i]) for i in range(self.num_agents)]

        elif agent_type == "llm":

            self.agents = [LlmSimpleAgent(i, shared_model, self.max_inventory_capacity[i], "llm", include_max_inventory_capacity, self.max_ordering_capacity[i], use_tool_llm, bullwhip_boolean) for i in range(self.num_agents)]

        elif agent_type == "convo_type_2":

                    #inspired by AutoGen paper

                    #each note in the LangGraph is an agent

                self.agents = [LlmSimpleAgent(i, shared_model, self.max_inventory_capacity[i], "convo_type_2", include_max_inventory_capacity, self.max_ordering_capacity[i], use_tool_llm, bullwhip_boolean) for i in range(self.num_agents)]

                global AGENT_MAPPING

                AGENT_MAPPING = {i: self.agents[i] for i in range(self.num_agents)}

        else:

            logger.error(f"Agent type {agent_type} is not implemented")

            raise NotImplementedError



################################## Start of run() ################################################

################################################################################################

################################################################################################



    def run(self, shared_model):

        agent_types = ["llm"] #heuristic

        all_cumulative_global_costs = {}

        total_rewards = []



        for agent_type in agent_types:

            logger.info(f"Running simulation for agent type: {agent_type}")

            self.initialize_agents(agent_type, shared_model)

            cumulative_global_costs = self.run_single_agent(agent_type)

            all_cumulative_global_costs[agent_type] = cumulative_global_costs



        return np.mean(total_rewards), None #changed rewards to total_rewards



    def run_single_agent(self, agent_type):

        wandb.init(mode="disabled")

        global number_of_tokens

        number_of_tokens = 0

        #wandb.run.notes = "When comparing this run (llm-prompt-demand-per-agent-statio) with llm-prompt-added-demand-statio, we notice that they are basically identical. SO in the stationary demand, adding info about the demands at each echelon does not significantly increase performance."

        actions = []

        observations, _ = self.eval_envs.reset() #changed envs to eval_envs

        if observations is None:

            logger.error("Initial observations from environment are None.")

            raise ValueError("Initial observations from environment are None.")

       



        if isinstance(observations[0], np.ndarray):

            logger.debug(f"Shape of the numpy array in observations: {observations[0].shape}")

       

        step_counter = 0



        backlogs = [[] for _ in range(self.num_agents)]

        orders = [[] for _ in range(self.num_agents)]

        in_transit_orders = [[] for _ in range(self.num_agents)]



        cumulative_local_costs = [[] for _ in range(self.num_agents)]

        cumulative_global_costs = []



        #These lists of final decisions and summaries are passed as arguments to the final prompt,

        #they are used to ensure that, if an agent was involved in multiple conversations,

        #then all of the decisions and summaries are included in the final prompt

       

        while True:

            final_decisions_post_convo = [[] for i in range(self.num_agents)]

            final_summaries_post_convo = [[] for i in range(self.num_agents)]

            actions = [] # Reset actions at the beginning of each step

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

                #print(f"Storing observation for agent {agent_id} at step {step_counter}: {actual_observations[agent_id]}")

                if actual_observations[agent_id] is None:

                    logger.error("Received None observation for an agent.")

                    raise ValueError("Received None observation for an agent.")

               

                #self.store_observations(agent_id, step_counter, actual_observations[agent_id][0], actual_observations[agent_id][1], actual_observations[agent_id][2], self.observation_directory)

                if agent_type == "heuristic":

                    #print("Heur agent actual obs: ", actual_observations[agent_id])

                    actions.append(self.agents[agent_id].act(actual_observations[agent_id]))

                elif agent_type == "heuristic_with_tool":

                    demand_counter = step_counter + 1

                    if agent_id != 0:

                        demand = [o + b for o, b in zip(orders[agent_id-1][-prev_demand_obs:], backlogs[agent_id][-prev_demand_obs:])]
                        demand_chen = [d + b for d, b in zip(self.eval_envs.env_list[0].demand_list[:demand_counter][-prev_demand_obs:], backlogs[0][-prev_demand_obs:])]
                        
                    else:

                        demand = [d + b for d, b in zip(self.eval_envs.env_list[0].demand_list[:demand_counter][-prev_demand_obs:], backlogs[agent_id][-prev_demand_obs:])]
                        demand_chen = [d + b for d, b in zip(self.eval_envs.env_list[0].demand_list[:demand_counter][-prev_demand_obs:], backlogs[0][-prev_demand_obs:])]
                        
                    #actions.append(self.agents[agent_id].act_with_tool_2(demand, self.eval_envs.env_list[0].lead_time, actual_observations[agent_id]))

                    actions.append(self.agents[agent_id].act_with_tool_prediction_model(demand, actual_observations[agent_id], bullwhip_boolean))

                elif agent_type == "llm":

                    objective_function = (

                        "Minimize the total cost, where the total cost is the sum of:\n"

                        f"Holding cost: inventory level * ({self.eval_envs.env_list[0].H[agent_id + 1]})\n"

                        f"+ Backlog cost: backlog level * ({self.eval_envs.env_list[0].B[agent_id + 1]})\n"

                        f"+ Ordering cost: order quantity * ({self.eval_envs.env_list[0].C[agent_id + 1]})\n"

                        f"+ Fixed cost: a fixed cost (= {self.eval_envs.env_list[0].F_C}) if the order quantity is greater than zero")

                    current_cumulative_local_cost = self.eval_envs.env_list[0].cumulative_local_costs[agent_id]

                    demand_counter = step_counter + 1

                    #Here below we want the demand of the agents immediately downstream:

                    #total demand at time t for agent i = backlog of agent i at time t + quantity of orders placed by downstream actor i -1 at time t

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

                    wandb.log({f"Total amt tokens": number_of_tokens})

                elif agent_type == "convo_type_2":

                    print(f"Running conversing agent {agent_id} at step {step_counter}\n")

                    logger.debug(f"Running conversing agent {agent_id} at step {step_counter}\n")

                    global tentative_decision

                    tentative_decision = [0 for _ in range(self.num_agents)]

                    objective_function = ["" for _ in range(self.num_agents)]

                    current_cumulative_local_cost = [0 for _ in range(self.num_agents)]

                    if agent_id == 0: #All of the solo decisions are made before the conversation starts

                        for i in range(self.num_agents):

                            logger.info(f"Making tentative decision for agent {i} before conversation starts.")

                            objective_function[i] = (

                                "Minimize the total cost, where the total cost is the sum of:\n"

                                f"Holding cost: inventory level * ({self.eval_envs.env_list[0].H[i + 1]} = inventory holding cost for single item)\n"

                                f"+ Backlog cost: backlog level * ({self.eval_envs.env_list[0].B[i + 1]} = backlog cost for single item)\n"

                                f"+ Ordering cost: order quantity * ({self.eval_envs.env_list[0].C[i + 1]} = ordering cost for single item)\n"

                                f"+ Fixed cost: a fixed cost (= {self.eval_envs.env_list[0].F_C}) if the order quantity is greater than zero")

                            current_cumulative_local_cost[i] = self.eval_envs.env_list[0].cumulative_local_costs[i]

                            demand_counter = step_counter + 1

                           

                            #Here below we want the demand of the agents immediately downstream:

                            #total demand at time t for agent i = backlog of agent i at time t + quantity of orders placed by downstream actor i -1 at time t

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

                    #Now things change:

                    logger.info("NOW THINGS CHANGE.")

                    if agent_id < len(self.agents)-1:

                        config = {"configurable": {"thread_id": f"agent{agent_id}_agent{agent_id+1}"}}

                        n_agents = 3 #useless for now

                        messages_simple = []

                        summariesx = ["" for _ in range(self.num_agents)]

                        logger.info(f"Starting Graph for Conversation between Agent {agent_id} and Agent {agent_id + 1}")

                        app = create_conversation_graph(n_agents, agent_id, actual_observations.tolist(), num_iter, communication_boolean, messages_simple, summariesx)

                       

                        png_data = app.get_graph().draw_mermaid_png()

                        output_path = os.path.join(os.getcwd(), 'output_image.png')

                        try:

                            with open(output_path, 'wb') as f:

                                f.write(png_data)

                            print(f"Image saved at {output_path}")

   

                            os.system(f'code {output_path}')



                        except Exception as e:

                            print(f"An error occurred: {e}")

                       

                        initial_state = AgentState(metadata={}) #was: AgentState(messages=[], summaries={})

                        result = app.invoke(initial_state, config=config)

                        #Worse implementation, only considers the last conversation:

                        self.last_state_summary[agent_id] = result["summaries"][agent_id]

                        self.final_decisions[agent_id] = result["final_decision"]

                        #Better implementation, considers all conversations:

                        final_decisions_post_convo[agent_id].append(result["final_decision"])

                        final_decisions_post_convo[agent_id + 1].append(result["final_decision"])

                        final_summaries_post_convo[agent_id].append(result["summaries"][agent_id])

                        final_summaries_post_convo[agent_id + 1].append(result["summaries"][agent_id])  

                        print("RESULT FROM GRAPH - SUMMARY:", self.final_decisions[agent_id])

                        print("END OF SUMMARY")

                        logger.info(f"Ending Graph for Conversation between Agent {agent_id} and Agent {agent_id + 1}")

                        #Only communications in this case, no decision making

                        #In the case of convo_type_2, the decisions come after ALL the convo passes

                        #Short-term memory is preserved in each agent node via the agent state

                if agent_type != "convo_type_2":

                    if step_counter >= len(self.eval_envs.env_list[0].demand_list):

                        break

                    # Log inventory data to wandb

                    wandb.log({f"Agent {agent_id + 1} Inventory": actual_observations[agent_id][0],

                    "Step": step_counter,

                    f"Agent {agent_id + 1} Backlog": actual_observations[agent_id][1],

                    f"Agent {agent_id + 1} Actions": actions[agent_id],

                    "Cumulative Global Cost": self.eval_envs.get_cumulative_global_cost(),

                    f"Agent {agent_id + 1} Local cost": self.eval_envs.cumulative_local_costs[agent_id],

                    f"Demand": self.eval_envs.env_list[0].demand_list[step_counter],

                    f"Cumulative Local Cost Agent {agent_id + 1}": self.eval_envs.env_list[0].cumulative_local_costs[agent_id]})  

                #time.sleep(5)

            #Now the for loop has ended and we are at the "end" of each step

           

            if agent_type == "convo_type_2":

                for agent_id in range(self.num_agents):

                   #After all of the agents have had the conversation, each agent makes its final decision

                    #In the case of convo_type_2, the decisions come after ALL the convo passes

                    #We want to consider ALL the convo passes for each agent:

                    all_final_decisions_current_agent = ""

                    all_final_summaries_current_agent = ""

                    for i in range(len(final_decisions_post_convo[agent_id])):

                        all_final_decisions_current_agent += final_decisions_post_convo[agent_id][i] + "; "

                        all_final_summaries_current_agent += str(final_summaries_post_convo[agent_id][i]) + "; "

                        logger.info(f"Agent {agent_id} final decisions after convo pass {i}: {final_decisions_post_convo[agent_id][i]}")

                        logger.info(f"Agent {agent_id} final summaries after convo pass {i}: {final_summaries_post_convo[agent_id][i]}")

                   

                    #for xsa in range(len(final_summaries_post_convo[agent_id])):

                    if agent_id == 0:

                        decision_after_convo = self.agents[agent_id].act_after_convo_type_2(all_final_decisions_current_agent, all_final_summaries_current_agent, tentative_decision[agent_id], objective_function, current_inventory=actual_observations[agent_id][0], current_backlog=actual_observations[agent_id][1], latest_order=actual_observations[agent_id][2], current_cost = current_cumulative_local_cost, demand = demand_agent_0, history = self.agents[agent_id].short_history)

                    elif agent_id == len(self.agents)-1:  

                        decision_after_convo = self.agents[agent_id].act_after_convo_type_2(all_final_decisions_current_agent, all_final_summaries_current_agent, tentative_decision[agent_id], objective_function, current_inventory=actual_observations[agent_id][0], current_backlog=actual_observations[agent_id][1], latest_order=actual_observations[agent_id][2], current_cost = current_cumulative_local_cost, demand = demand_downstream_for_agents_after_0, history = self.agents[agent_id].short_history)

                    else:

                        decision_after_convo = self.agents[agent_id].act_after_convo_type_2(all_final_decisions_current_agent, all_final_summaries_current_agent, tentative_decision[agent_id], objective_function, current_inventory=actual_observations[agent_id][0], current_backlog=actual_observations[agent_id][1], latest_order=actual_observations[agent_id][2], current_cost = current_cumulative_local_cost, demand = demand_downstream_for_agents_after_0, history = self.agents[agent_id].short_history)

                    actions.append(decision_after_convo)

                    wandb.log({f"Agent {agent_id + 1} Inventory": actual_observations[agent_id][0],

                    "Step": step_counter,

                    f"Agent {agent_id + 1} Backlog": actual_observations[agent_id][1],

                    f"Agent {agent_id + 1} Actions": actions[agent_id],

                    "Cumulative Global Cost": self.eval_envs.get_cumulative_global_cost(),

                    f"Agent {agent_id + 1} Local cost": self.eval_envs.cumulative_local_costs[agent_id],

                    f"Demand": self.eval_envs.env_list[0].demand_list[step_counter],

                    f"Cumulative Local Cost Agent {agent_id + 1}": self.eval_envs.env_list[0].cumulative_local_costs[agent_id]})

                    number_of_tokens = int(number_of_tokens)

                    wandb.log({f"Total amt tokens": number_of_tokens})

            #Leave this below (step func) as it is:

            # Once all agents decide order amt (act), we step the environment

            if step_counter >= len(self.eval_envs.env_list[0].demand_list):

                break

            #At the end of each for loop (which considers all agents), we step the environment

            #THis means that we compute the new observtions, based on each agent's

            #actions (which are essentially each agent's orders)

            observations, rewards, dones, info = self.eval_envs.step(actions) #changed envs to eval_envs

            # Update cumulative costs

            self.eval_envs.update_cumulative_costs()

            cumulative_global_costs.append(self.eval_envs.get_cumulative_global_cost())

            for agent_id in range(self.num_agents):

                cumulative_local_costs[agent_id].append(self.eval_envs.get_cumulative_local_costs()[agent_id])

            #total_rewards.append(rewards)

            step_counter +=1

            if np.all(dones): #added "np."

                break

        #At step 200 (i.e. after 200 steps), the simulation ends

        #At this point, we want to retrieve the bullwhip effect results

        #Additionally, we want to log the results of the last simulation step to wandb

        for agent_id in range(self.num_agents):

            number_of_tokens += self.agents[agent_id].number_of_tokens

        bullwhip_effects = self.eval_envs.env_list[0].get_eval_bw_res()

        overall_bw = 1

        for k, bw_effect in enumerate(bullwhip_effects):

            print(f"Bullwhip effect for Agent {k + 1} = {bw_effect}")

            logger.info(f"Bullwhip effect for Agent {k + 1} = {bw_effect}")

            wandb.log({f"Bullwhip effect for Agent {k + 1}": bw_effect})

            overall_bw *= bw_effect

        logger.debug(f"Total cumulative global costs: {cumulative_global_costs[-1]}")

        print(f"Total cumulative global costs: {cumulative_global_costs[-1]}")

        logger.debug(f"Total bullwhip effect: {overall_bw}")

        print(f"Total bullwhip effect: {overall_bw}")

        wandb.log({f"Total bullwhip effect": overall_bw})

        print(f"Actions: {actions}")

        wandb.log({f"Agent {agent_id + 1} Inventory": actual_observations[agent_id][0],

                    "Step": step_counter,

                    f"Agent {agent_id + 1} Backlog": actual_observations[agent_id][1],

                    #f"Agent {agent_id + 1} Actions": actions[agent_id],

                    "Cumulative Global Cost": self.eval_envs.get_cumulative_global_cost(),

                    f"Agent {agent_id + 1} Local cost": self.eval_envs.cumulative_local_costs[agent_id],

                    f"Cumulative Local Cost Agent {agent_id + 1}": self.eval_envs.env_list[0].cumulative_local_costs[agent_id]})

        wandb.finish()

        print(f"Total number of tokens END OF RUN: {number_of_tokens}")    

        return cumulative_global_costs



       

   

################################## End of run() ################################################

################################################################################################

################################################################################################

   



    def clear_observation_files(self, directory):

        if not os.path.exists(directory):

            os.makedirs(directory)

        for agent_id in range(self.num_agents):

            filename = os.path.join(directory, f'agent_{agent_id}_observations.json')

            if os.path.isdir(filename):

                #print(f"Error: A directory exists with the same name as the file {filename}. Please remove the directory.")

                continue

            if not os.path.isfile(filename):

                open(filename, 'w').close()

            #filename_specific = f'agent_{agent_id}_observations.json'

            with open(filename, 'w') as file:

                file.truncate(0)  # Empty the file

                #print(f"Emptied observation file for agent {agent_id}")



    def warmup(self):

        raise NotImplementedError



    def collect(self, step):

        raise NotImplementedError



    def insert(self, data):

        raise NotImplementedError

   

    @torch.no_grad()

    def compute(self):

        for agent_id in range(self.num_agents):

            self.trainer[agent_id].prep_rollout()

            next_value = self.trainer[agent_id].policy.get_values(self.buffer[agent_id].share_obs[-1],

                                                                self.buffer[agent_id].rnn_states_critic[-1],

                                                                self.buffer[agent_id].masks[-1])

            next_value = _t2n(next_value)

            self.buffer[agent_id].compute_returns(next_value, self.trainer[agent_id].value_normalizer)



    def train(self):

        train_infos = []

        # random update order



        action_dim=self.buffer[0].actions.shape[-1]

        factor = np.ones((self.episode_length, self.n_rollout_threads, 1), dtype=np.float32)



        for agent_id in torch.randperm(self.num_agents):

            self.trainer[agent_id].prep_training()

            self.buffer[agent_id].update_factor(factor)

            available_actions = None if self.buffer[agent_id].available_actions is None \
                else self.buffer[agent_id].available_actions[:-1].reshape(-1, *self.buffer[agent_id].available_actions.shape[2:])

           

            old_actions_logprob, _ =self.trainer[agent_id].policy.actor.evaluate_actions(self.buffer[agent_id].obs[:-1].reshape(-1, *self.buffer[agent_id].obs.shape[2:]),

                                                            self.buffer[agent_id].rnn_states[0:1].reshape(-1, *self.buffer[agent_id].rnn_states.shape[2:]),

                                                            self.buffer[agent_id].actions.reshape(-1, *self.buffer[agent_id].actions.shape[2:]),

                                                            self.buffer[agent_id].masks[:-1].reshape(-1, *self.buffer[agent_id].masks.shape[2:]),

                                                            available_actions,

                                                            self.buffer[agent_id].active_masks[:-1].reshape(-1, *self.buffer[agent_id].active_masks.shape[2:]))

            train_info = self.trainer[agent_id].train(self.buffer[agent_id])



            new_actions_logprob, _ =self.trainer[agent_id].policy.actor.evaluate_actions(self.buffer[agent_id].obs[:-1].reshape(-1, *self.buffer[agent_id].obs.shape[2:]),

                                                            self.buffer[agent_id].rnn_states[0:1].reshape(-1, *self.buffer[agent_id].rnn_states.shape[2:]),

                                                            self.buffer[agent_id].actions.reshape(-1, *self.buffer[agent_id].actions.shape[2:]),

                                                            self.buffer[agent_id].masks[:-1].reshape(-1, *self.buffer[agent_id].masks.shape[2:]),

                                                            available_actions,

                                                            self.buffer[agent_id].active_masks[:-1].reshape(-1, *self.buffer[agent_id].active_masks.shape[2:]))



            factor = factor*_t2n(torch.prod(torch.exp(new_actions_logprob-old_actions_logprob),dim=-1).reshape(self.episode_length,self.n_rollout_threads,1))

            train_infos.append(train_info)      

            self.buffer[agent_id].after_update()



        return train_infos



    def save(self):

        for agent_id in range(self.num_agents):

            if self.use_single_network:

                policy_model = self.trainer[agent_id].policy.model

                torch.save(policy_model.state_dict(), str(self.save_dir) + "/model_agent" + str(agent_id) + ".pt")

            else:

                policy_actor = self.trainer[agent_id].policy.actor

                torch.save(policy_actor.state_dict(), str(self.save_dir) + "/actor_agent" + str(agent_id) + ".pt")

                policy_critic = self.trainer[agent_id].policy.critic

                torch.save(policy_critic.state_dict(), str(self.save_dir) + "/critic_agent" + str(agent_id) + ".pt")



    def restore(self):

        for agent_id in range(self.num_agents):

            if self.use_single_network:

                policy_model_state_dict = torch.load(str(self.model_dir) + '/model_agent' + str(agent_id) + '.pt')

                self.policy[agent_id].model.load_state_dict(policy_model_state_dict)

            else:

                policy_actor_state_dict = torch.load(str(self.model_dir) + '/actor_agent' + str(agent_id) + '.pt')

                self.policy[agent_id].actor.load_state_dict(policy_actor_state_dict)

                policy_critic_state_dict = torch.load(str(self.model_dir) + '/critic_agent' + str(agent_id) + '.pt')

                self.policy[agent_id].critic.load_state_dict(policy_critic_state_dict)



    def log_train(self, train_infos, total_num_steps):

        for agent_id in range(self.num_agents):

            for k, v in train_infos[agent_id].items():

                agent_k = "agent%i/" % agent_id + k

                self.writter.add_scalars(agent_k, {agent_k: v}, total_num_steps)



    def store_observations(self,agent_id, step, current_inventory, current_backlog, latest_order, directory):

        if not os.path.exists(directory):

            os.makedirs(directory)



        filename = os.path.join(directory, f'agent_{agent_id}_observations.json')

       

        observation = {

            "current_step": step,

            "current_inventory": int(current_inventory),

            "current_backlog": int(current_backlog),

            "latest_order": int(latest_order)

        }



        #print(f"Storing observation for agent {agent_id} at step {step}: {observation}")



        # Cache the observation in memory

        self.observation_cache[agent_id].append(observation)



        # Periodically write to file to minimize I/O operations

        if step % 10 == 0:  #was 100

            self.write_observations_to_file(agent_id, filename)



   

    def write_observations_to_file(self, agent_id, filename):

        # Check if the filename is a directory

        if os.path.isdir(filename):

            print(f"Error: A directory exists with the same name as the file {filename}. Please remove the directory.")

            return

        data = []



        if os.path.exists(filename):

            if os.path.getsize(filename) > 0:  # Check if the file is not empty

                try:

                    with open(filename, 'r') as file:

                        data = json.load(file)

                        if isinstance(data, dict):

                            data = [data]

                except json.JSONDecodeError as e:

                    print(f"JSON decoding error while reading {filename}: {e}")

            else:

                print(f"File {filename} is empty.")

   

        # Append the cached observations

        print(f"Writing observations to file for agent {agent_id}. Cache size: {len(self.observation_cache[agent_id])}")

        data.extend(self.observation_cache[agent_id])

        self.observation_cache[agent_id] = []



        # Write updated data back to the JSON file

        with open(filename, 'w') as file:

            json.dump(data, file, indent=4)

        #print(f"Successfully wrote observations to file for agent {agent_id}")



    def log_env(self, env_infos, total_num_steps):

        for k, v in env_infos.items():

            if len(v) > 0:

                self.writter.add_scalars(k, {k: np.mean(v)}, total_num_steps)






