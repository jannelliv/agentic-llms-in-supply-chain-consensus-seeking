import os
import re
import json
import numpy as np
import math
import logging
import time

from tools.forecasting_tools import DemandForecasting

from prompts.costs_prompts import prompts as cost_prompts
from prompts.bw_prompts import bw_prompts

from langchain.memory import ConversationBufferMemory
import tiktoken
from dotenv import load_dotenv

load_dotenv()


class GeminiModel:
    """Thin wrapper around the google-genai SDK with the generate_content(contents).text interface.
    Temperature 0.1, at most 90 output tokens. Thinking is off by default, otherwise it uses up the 90 tokens."""

    def __init__(self, model_name, thinking_budget=0):
        from google import genai
        from google.genai import types
        api_key = os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError("GOOGLE_API_KEY is not set. Copy .env.example to .env and add your key.")
        self._client = genai.Client(api_key=api_key)
        self._model_name = model_name
        # Models that cannot disable thinking (e.g. gemini-2.5-pro) do not fit in 90 tokens and are not supported.
        config = dict(temperature=0.1, max_output_tokens=90)
        if thinking_budget >= 0:
            config["thinking_config"] = types.ThinkingConfig(thinking_budget=thinking_budget)
        self._config = types.GenerateContentConfig(**config)

    def generate_content(self, contents):
        response = self._client.models.generate_content(model=self._model_name, contents=contents, config=self._config)
        if response.text is None:
            finish = response.candidates[0].finish_reason if response.candidates else None
            raise ValueError(f"Empty response from {self._model_name} (finish_reason={finish}). "
                             f"Models that cannot disable thinking are not supported.")
        return response


def num_tokens_from_string(string: str, encoding_name: str) -> int:
    """Returns the number of tokens in a text string."""
    encoding = tiktoken.get_encoding(encoding_name)
    num_tokens = len(encoding.encode(string))
    return num_tokens


logger = logging.getLogger('train_env_logger')


# Tool to calculate Economic Order Quantity (EOQ) based on demand rate, ordering cost, and holding cost
def econ_order_quant(demand_rate, ordering_cost, holding_cost):
    partial_result = np.sqrt((2 * demand_rate * ordering_cost) / holding_cost)
    if np.isnan(partial_result):
        return partial_result
    return math.floor(partial_result)


def act_with_tool_prediction_model(self, data, observation):
    if len(data) < self.look_back:
        return observation[3]  # too little history: order the next incoming shipment
    if self.fix_forecast_tool:
        return min(DemandForecasting.predict_next_linear_trend(data), self.max_ordering_capacity)
    model = DemandForecasting.train_model(data)
    X, _ = DemandForecasting.create_dataset(data)
    predictions = model.predict(X)
    return int(predictions[0])


class LlmSimpleAgent:

    def __init__(self, agent_id, max_inventory_capacity, max_ordering_capacity, use_tool, bullwhip_boolean, model_name='gemini-2.5-flash', thinking_budget=0, fix_forecast_tool=False):
        self.agent_id = agent_id
        self.model = GeminiModel(model_name, thinking_budget)
        self.max_inventory_capacity = max_inventory_capacity
        self.max_ordering_capacity = max_ordering_capacity
        logger.info(f"Agent {self.agent_id} - Max Inventory Capacity: {self.max_inventory_capacity}, Max Ordering Capacity: {self.max_ordering_capacity}")
        self.use_tool = use_tool
        self.bullwhip_boolean = bullwhip_boolean
        self.tool_result = None  # result from tool, either EOQ or demand forecasting
        if self.bullwhip_boolean:
            self.tool_name = "Economic Order Quantity (EOQ)"
        else:
            self.tool_name = "Demand Forecasting with Linear Regression"
        self.demand_rate = None  # avg demand, assigned in act()
        self.ordering_cost = 1
        self.holding_cost = 1
        self.eoq = None
        self.look_back = 9  # number of historical observations used by prediction tool
        self.fix_forecast_tool = fix_forecast_tool

        # Set in act() during tentative decision; reused in conversation and post-convo prompts.
        self.prompt_agent_info = None
        self.memory = ConversationBufferMemory(memory_key="history", return_messages=True)
        self.num_obs_memory = 10  # number of historical observations from memory we will take into prompt
        self.number_of_tokens = 0

    def act(self, observation, demand_list, current_cost, objective_function, latest_actions, lead_time, in_transit_orders):
        if observation is None:
            print("Received None as observation in act method")
            raise RuntimeError("Received None as observation in act method.")

        current_inventory = observation[0]
        current_backlog = observation[1]
        latest_order = latest_actions[-1] if latest_actions else None
        demand = demand_list

        print(f"Agent {self.agent_id} Observation - Inventory: {current_inventory}, Backlog: {current_backlog}, Latest Order: {latest_order}")

        self.update_memory(current_inventory, current_backlog, latest_order)
        self.debug_memory()

        # Mean demand for the EOQ tool. demand: up to the last 30 values, incl. backlog
        self.demand_rate = np.mean(demand)

        if self.bullwhip_boolean:
            # EOQ tool
            econ_order_quantity = econ_order_quant(self.demand_rate, self.ordering_cost, self.holding_cost)
            self.tool_result = econ_order_quantity
            if np.isnan(econ_order_quantity):
                self.eoq = econ_order_quantity
            else:
                self.eoq = round(econ_order_quantity)

            # Bullwhip prompts are sent as generated: without a tool the template already ends with the
            # question; with a tool the prompt ends with the tool hint and no question is appended.
            prompt = self.generate_prompt(current_inventory, current_backlog, latest_order, demand, current_cost, objective_function, lead_time, in_transit_orders, self.eoq, latest_actions)
        else:
            if self.use_tool:
                tool_output = act_with_tool_prediction_model(self, demand, observation)
            else:
                tool_output = None
            self.tool_result = tool_output
            prompt = self.generate_prompt(current_inventory, current_backlog, latest_order, demand, current_cost, objective_function, lead_time, in_transit_orders, tool_output, latest_actions)
            prompt += f"""\nGiven this context, what should be the next amount of inventory to order?
            Please provide only a number in the form of an integer value where integer value is a number from 0 to {self.max_ordering_capacity}.
            Enclose your numerical answer within triple brackets, for example: [[[2]]]. Give only a numerical answer,  no reasoning."""

        max_retries = 10
        for attempt in range(max_retries):
            try:
                logger.info(f"Printing prompt: {prompt}")
                response = self.model.generate_content(contents=prompt)
                response_after_answer = response.text
                logger.info(f"response after answer: {response_after_answer}")
                numerical_answer = re.search(r'\d+', response_after_answer)
                parsed_answer = int(numerical_answer.group())
                # Cap at max_ordering_capacity: LLM occasionally ignores the limit in the prompt.
                if parsed_answer > self.max_ordering_capacity:
                    logger.warning(f"Response {parsed_answer} exceeds the maximum limit, adjusting to {self.max_ordering_capacity}")
                    parsed_answer = self.max_ordering_capacity
                return parsed_answer
            except Exception as e:
                print(f"Error in act method: {e}")
                logger.info(f"Waiting for API to become available. {e}")
                time.sleep(10)
        logger.warning("All retries exhausted in act(), returning 0")
        return 0

    def invoke_convo_pass(self, convo_so_far, summarize_or_convo):
        # summarize_or_convo: True = summarize turn (returns text), False = agreement round (returns int order amount)
        self.number_of_tokens += num_tokens_from_string(convo_so_far, "cl100k_base")
        if not summarize_or_convo:
            convo_so_far += f"""\nGiven this information, what should be the next amount of inventory to order?
                Please provide only a number in the form of an integer value where integer value is a number from 0 to {self.max_ordering_capacity}.\n
                Enclose your numerical answer within triple brackets, for example: [[[2]]]. Give only a numerical answer,  no reasoning.
                Answer:"""
        response = None
        while response is None:
            try:
                response = self.model.generate_content(contents=convo_so_far)
            except Exception as e:
                print(f"Error in act method: {e}")
                logger.info(f"Waiting for API to become available. {e}")
                time.sleep(10)
                continue
        response_after_answer = response.text
        logger.info(f"response after answer: {response_after_answer}")

        if not summarize_or_convo:  # agreement stage
            counter = 8
            numerical_answer = None
            if len(response_after_answer.split("[[[")) > 1:
                temp_resp = response_after_answer.split("[[[")[1].strip()
                numerical_answer = re.search(r'\d+', temp_resp)
            new_prompt = convo_so_far
            while (numerical_answer is None or len(response_after_answer.split("[[[")) < 2) and counter < 18:
                print("ALERT")
                numerical_answer = None
                logger.info(f"No Numerical Answer -> {numerical_answer}")
                new_prompt = new_prompt + f"Given this info, what is the next amount of inventory to order. The answer should be higher than 0. Provide ONLY a numerical answer in triple square brackets, e.g. [[[{counter}]]]."
                try:
                    decision = self.model.generate_content(contents=new_prompt).text
                except ValueError:
                    decision = ""
                if len(decision.split("[[[")) > 1:
                    temp_resp = decision.split("[[[")[1].strip()
                    numerical_answer = re.search(r'\d+', temp_resp)
                    logger.info(f" Yes Numerical Answer: {numerical_answer}")
                if numerical_answer:
                    return int(numerical_answer.group())
                response_after_answer = decision
                counter += 1
            if numerical_answer is None:
                logger.warning("All retries exhausted in invoke_convo_pass(), returning 0")
                return 0
            return int(numerical_answer.group())
        else:
            return response_after_answer

    def call_llm_locally(self, prompt):
        response = None
        while response is None:
            try:
                logger.info(f"Printing prompt: {prompt}")
                response = self.model.generate_content(contents=prompt)
            except Exception as e:
                logger.info(f"Error in call_llm_locally method: {e}")
                time.sleep(10)
                continue

        logger.info(f"LLM response: {response.text}")
        parts = response.text.split("[[[")
        if len(parts) > 1:
            response_after_answer = parts[1].strip()
        else:
            numerical_answer = re.search(r'\d+', response.text)
            response_after_answer = str(numerical_answer.group()) if numerical_answer else "0"
        logger.info(f"response after answer: {response_after_answer}")
        return response_after_answer

    def generate_prompt(self, current_inventory, current_backlog, latest_order, demand, current_cost, objective_function, lead_time, in_transit_orders, tool_output, latest_actions):
        conversation_context = self.memory.load_memory_variables({})
        historical_observations = [msg.content for msg in conversation_context.get("history", []) if msg.content]
        selected_observations = historical_observations[-self.num_obs_memory:]
        truncated_observations = "".join(observation + "\n" for observation in selected_observations)

        prompts = bw_prompts if self.bullwhip_boolean else cost_prompts
        metric = "bullwhip effect" if self.bullwhip_boolean else "global costs"
        fields = dict(
            agent_id=self.agent_id,
            action_history=latest_actions,
            current_inventory=current_inventory,
            current_backlog=current_backlog,
            latest_order=latest_order,
            current_cost=current_cost,
            objective_function=objective_function,
            historical_observations=truncated_observations,
            len_demand=len(demand),
            demand_history=demand,
            lead_time=lead_time,
            num_obs_memory=self.num_obs_memory,
            in_transit_orders_string=in_transit_orders,
            max_ordering_capacity=self.max_ordering_capacity,
            tool_output=tool_output,
        )

        # With a tool, the shared "_no_question" prompt plus the tool hint is what the agent receives.
        if self.use_tool:
            logger.info(f"Using tool for {metric} metric")
            self.prompt_agent_info = prompts["llm_prompt_simple_with_tool_no_question"].format(**fields)
        else:
            logger.info(f"Without tool for {metric} metric")
            prompt = prompts["llm_prompt_simple"].format(**fields)
            self.prompt_agent_info = prompts["llm_prompt_simple_no_question"].format(**fields)
        self.prompt_agent_info += "\n To avoid demand amplification, please do not order values much higher than the demand from your client/direct downstream (lower-number) agent. In other words, pay a lot of attention to the [PREVIOUS DEMAND INFO]\n"

        if self.use_tool:
            tool_prompt = f"""The [{self.tool_name}] tool has been activated. The result obtained 
            from this tool is: [{self.tool_result}].\n"""
            hint = """Please give a lot of weight to this forecast in your decision-making process. Use it as an upper bound for the final output."""
            self.prompt_agent_info += tool_prompt
            self.prompt_agent_info += hint
            return self.prompt_agent_info
        return prompt

    def update_memory(self, current_inventory, current_backlog, latest_order):
        if latest_order is None:
            observation_text = {"current_inventory": int(current_inventory),"current_backlog": int(current_backlog),"latest_order": "Latest order not available."}
        else:
            observation_text = {"current_inventory": int(current_inventory),"current_backlog": int(current_backlog),"latest_order": int(latest_order)}
        observation_json = json.dumps(observation_text)
        self.memory.save_context({"input": observation_json}, {"output": ""})

    def debug_memory(self):
        conversation_context = self.memory.load_memory_variables({})
        historical_observations = conversation_context.get("history", [])
        for idx, observation in enumerate(historical_observations[-10:]):
            print(f"{idx+1}: {observation.content}")

    def generate_prompt_after_convo(self, conversation_decision, conversation_summary, tentative_decision):
        if not self.bullwhip_boolean:
            prompt_after_convo = """You are an agent representing the company/tier/echelon number {i} in a sequential supply chain 
                (lowest number company is most downstream in the supply chain).
                Your goal is to minimize the local cost of this agent/company by choosing the next order amount.
                By doing so, you contribute to minimizing the global cost of the entire supply chain.
                Remember that you have a maximum ordering capacity of {max_ordering_capacity} units.
                You will make a final decision based on the following steps:
                1. You have made a decision alone, based on information you can observe from the environment.
                2. You have had a conversation with a neighboring upstream (higher-number) or downstream (lower-number) agent in the supply chain.
                3. You will now make a decision based on the information you have gathered.""".format(i=self.agent_id, max_ordering_capacity=self.max_ordering_capacity)
        else:
            prompt_after_convo = """You are an agent representing the company/tier/echelon number {i} in a sequential supply chain
                (lowest number company is most downstream in the supply chain).
                Your goal is to minimize the local bullwhip effect of this agent/company by choosing the next order amount.
                By doing so, you contribute to minimizing the global bullwhip effect of the entire supply chain.
                Remember that you have a maximum ordering capacity of {max_ordering_capacity} units.
                You will make a final decision based on the following steps:
                1. You have made a decision alone, based on information you can observe from the environment.
                2. You have had a conversation with a neighboring upstream (higher-number) or downstream (lower-number) agent in the supply chain.
                3. You will now make a decision based on the information you have gathered.""".format(i=self.agent_id, max_ordering_capacity=self.max_ordering_capacity)
        # The rest is the same for both objectives
        prompt_after_convo += """Here is some information about the environment, based on your local point of view as agent {i}:""".format(i=self.agent_id)
        prompt_after_convo += self.prompt_agent_info
        prompt_after_convo += """Here is the tentative decision made by agent {i} before the conversation: {tentative_decision}""".format(i=self.agent_id, tentative_decision=tentative_decision)
        prompt_after_convo += """The final decisions of the conversations with the neighboring agents is as follows:\n
            {conversation_decision}\n. The final summary of the conversations is as follows: {conversation_summary}""".format(conversation_summary=conversation_summary, conversation_decision=conversation_decision)

        prompt_after_convo += f"""\nGiven this information, what should be the next amount of inventory to order?
            Please provide only a number in the form of an integer value where integer value is a number from 0 to {self.max_ordering_capacity}. The answer should be higher than 0.\n
            Enclose your numerical answer within triple brackets, for example: [[[2]]]. Give only a numerical answer,  no reasoning.
            Answer:"""
        logger.info(f"Full Prompt after conversation: {prompt_after_convo}")
        return prompt_after_convo

    def act_after_convo_type_2(self, conversation_decisions, conversation_summaries, tentative_decision):
        logger.info("ACT - After conversation type 2")
        logger.info(f"Agent {self.agent_id} - Conversation Decisions: {conversation_decisions}")
        prompt = self.generate_prompt_after_convo(conversation_decisions, conversation_summaries, tentative_decision)
        decision = self.call_llm_locally(prompt)
        logger.info(f"Agent {self.agent_id} after-convo LLM Response: {decision}")
        match = re.search(r'\b\d+\b', decision)
        print("LLM Match: ", match)
        logger.info(f"LLM Match: {match}")
        if not match:
            print("DECISION: ", decision)
            raise RuntimeError("Could not identify order amount in the response")
        order_amount = int(match.group())  # first integer in the response

        print(f"Agent {self.agent_id} Order Amount: {order_amount}")
        return order_amount
