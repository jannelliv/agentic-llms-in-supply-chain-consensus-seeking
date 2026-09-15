import os
import re
import json
import requests
import numpy as np
import math
import torch
import logging
import time
import backoff

from pydantic import BaseModel, ValidationError, conint

from tools.forecasting_tools import DemandForecasting

#Prompts focusing on minimizing global costs:
from prompts.costs_prompts import prompts as cost_prompts
from prompts.bw_prompts import bw_prompts


from langchain.memory import ConversationBufferMemory
from langchain import hub
from langchain_core.tools import tool
from langchain_google_genai import GoogleGenerativeAI
import tiktoken
import openai
import requests
from openai import OpenAI
from tenacity import (
    retry,
    stop_after_attempt,
    wait_random_exponential,
)  # for exponential backoff
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()
genai.configure(api_key=os.environ.get("GOOGLE_API_KEY"))

generation_config = genai.GenerationConfig(
  stop_sequences = None,
  temperature=0.1,
  max_output_tokens=1024,
)

MODEL="gpt-4o"
#$# client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
#GOOGLE_API_KEY = ['']
#openai.api_key = os.environ["OPENAI_API_KEY"]

encoding = tiktoken.get_encoding("cl100k_base") #encoding for gpt-4o

def num_tokens_from_string(string: str, encoding_name: str) -> int:
    """Returns the number of tokens in a text string."""
    encoding = tiktoken.get_encoding(encoding_name)
    num_tokens = len(encoding.encode(string))
    return num_tokens

logger = logging.getLogger('train_env_logger')

#Tool to calculate Economic Order Quantity (EOQ) based on demand rate, ordering cost, and holding cost
def econ_order_quant(demand_rate, ordering_cost, holding_cost):
    partial_result = np.sqrt((2 * demand_rate * ordering_cost) / holding_cost)
    if np.isnan(partial_result):
        return partial_result
    return math.floor(partial_result)

def act_with_tool_prediction_model(self, data, observation):
        print("len(data)", len(data))
        print("data", data)
        if len(data) < self.look_back: #+ self.look_forward:
            #print("Not enough data to train the model.")
            # Fallback to previous observation
            return observation[3] #return latest order amount
        model = DemandForecasting.train_model(data)
        X, y = DemandForecasting.create_dataset(data)
        predictions = model.predict(X)
        return int(predictions[0])


tools = []

initial_message_backup = """You are an agent representing the {i}th company in a sequential supply chain 
        simulation (lower-number company is more downstream in the supply chain).
        Your goal is to minimize the local cost of this agent/company by ordering the right amount of inventory.
        Additionally, you should aim to minimize the bullwhip effect, which is the phenomenon where small 
        fluctuations in demand at the downstream end (lower-number agents) of a supply chain can cause progressively 
        larger fluctuations in demand at the upstream end (higher-number agents) of the supply chain.
        You will make a final decision based on the following steps:
        1. You will make a decision alone, based on information you can observe from the 
        environment, and the general characteristics of the environment.
        2. You will have a conversation with a neighboring higher-number agent in the supply chain.
        3. Maybe, you will interact with a demand forecasting tool to get an estimate of future demand.
        4. You will make a final decision based on the information you have gathered.

        Now you will be asked a specific question, relating to one of the steps above.
        """
initial_message = """"""
initial_message_boolean = False #Whether or not we want an initial msg at start of each llm query, which would serve as "context"; never actually implemented so far

class LlmSimpleAgent:

    @retry(wait=wait_random_exponential(min=1, max=60), stop=stop_after_attempt(6))
    #draft method for generating response with OpenAI API
    def generate_response(self, prompt, agent_id):
        response = None
        while response is None:
            try:
                response = client.chat.completions.create(
                    model=MODEL,
                    messages=[
                        #Initial message no part of current implementation!!
                        #{"role": "system", "content": initial_message.format(i=agent_id, max_ordering_capacity=self.max_ordering_capacity)},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.0,
                    max_tokens=90,
                )
                
            except Exception as e:
                logger.error(f"Error generating response for agent {agent_id}: {e}")
                time.sleep(10)
                continue
        return response.choices[0].message.content
    

    def __init__(self, agent_id, shared_model, max_inventory_capacity, agent_type, include_max_inventory_capacity, max_ordering_capacity, use_tool, bullwhip_boolean):
                
        self.agent_id = agent_id
        self.tokenizer = shared_model['tokenizer'] or tiktoken.get_encoding("cl100k_base")
        self.device = shared_model['device']
        #For llama3 implementation:
        self.model = shared_model['model']
        #For google API
        #print("os.environ[GEMINI_API_KEY]", os.environ["GEMINI_API_KEY"])
        self.model = genai.GenerativeModel("gemini-2.5-flash") #("gemini-1.5-pro-latest") #or: gemini-1.5-flash
        self.max_inventory_capacity = max_inventory_capacity
        self.agent_type = agent_type
        self.max_ordering_capacity = max_ordering_capacity
        logger.info(f"Agent {self.agent_id} - Max Inventory Capacity: {self.max_inventory_capacity}, Max Ordering Capacity: {self.max_ordering_capacity}")
        self.use_tool = use_tool
        self.token_limit = 128000
        self.in_context_learning = False
        self.bullwhip_boolean = bullwhip_boolean
        self.tool_result = None #result from tool, either EOQ or demand forecasting
        if self.bullwhip_boolean:
            self.tool_name = "Economic Order Quantity (EOQ)"
        else:
            self.tool_name = "Demand Forecasting with Linear Regression"
        #IMPLEMENTING EOQ VALUE:
        #The economic order quantity represents the optimal order quantity that minimizes total inventory costs and bullwhip effect.
        self.demand_rate = None #value assigned in act(), demand_rate is also avg_demand
        self.st_dev_demand = None #Standard deviation of demand
        self.bullwhip_so_far = None #Bullwhip effect so far
        self.ordering_cost = 1
        self.holding_cost = 1
        # Economic order Quantity will be set in act() method:
        self.eoq = None 

        #USING PREDICTION MODEL AS TOOL:
        self.look_back = 9 #Number of historical observations to consider for prediction


        #NOTE: the following initial message is not currently being used:
        if (agent_type == "llm") & initial_message_boolean:
            initial_message = """You are an agent representing company number {i} in a sequential supply chain of {num_agents} companies.
                simulation (lowest number company is most downstream in the supply chain).
                Your goal is to minimize the local cost of this agent/company by ordering the right amount of inventory.
                Additionally, you should aim to minimize the bullwhip effect, which is the phenomenon where small 
                fluctuations in demand at the downstream end (lower-number agents) of a supply chain can cause progressively 
                larger fluctuations in demand at the upstream end (higher-number agents) of the supply chain.
                Remember that you have a maximum ordering capacity of {self.max_ordering_capacity} units.
                You will make a final decision based on the following steps:
                1. You will make a decision alone, based on information you can observe from the 
                environment, and the general characteristics of the environment."""
            if self.use_tool & initial_message_boolean:
                initial_message += """2. You will interact with a demand forecasting tool to get an estimate of future demand."""
            if include_max_inventory_capacity & initial_message_boolean:
                initial_message += f"""Please consider that the maximum inventory capacity for this agent
                is {self.max_inventory_capacity} units."""
            #ADD FINAL MESSAGE PROMPTS
        elif (agent_type == "convo_type_2") & initial_message_boolean:
            initial_message = """You are an agent representing the {i}th company in a sequential supply chain 
                simulation (lowest number company is most downstream in the supply chain).
                Your goal is to minimize the local cost of this agent/company by ordering the right amount of inventory.
                Remember that you have a maximum ordering capacity of {self.max_ordering_capacity} units.
                You will make a final decision based on the following steps:
                1. You will make a decision alone, based on information you can observe from the 
                environment, and the general characteristics of the environment.
                2. You will have a conversation with a neighboring higher-number agent in the supply chain.
                3. You will make a decision based on the information you have gathered."""
            if self.use_tool & initial_message_boolean:
                initial_message += """4. You will interact with a demand forecasting tool to get an estimate of future demand."""
            if include_max_inventory_capacity & initial_message_boolean:
                initial_message += f"""Please consider that the maximum inventory capacity for this agent
                is {self.max_inventory_capacity} units."""

        #Below: We save agent information information in self.prompt_agent_info to be used in the info sharing and in the conversation phase
        self.prompt_agent_info = None #This is the prompt used before the convo/info sharing phase, it is set during the tentative decision process
        self.memory = ConversationBufferMemory(memory_key="history", return_messages=True) 
        self.num_obs_memory = 10 #Number of historical observations from memory we will take into prompt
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
        if self.agent_id==0:
                print(f"Agent {self.agent_id} Observation - Inventory: {current_inventory}, Backlog: {current_backlog}, Latest Order: {latest_order}")

        self.update_memory(current_inventory, current_backlog, latest_order)
        self.debug_memory()

        #Calculation of bullwhip effect (variability of demand) per agent and economic order quantity:
        self.demand_rate = np.mean(demand)
        #Demand above is the list of previous 10 demands (or less) from downstream agent
        self.st_dev_demand = np.std(demand)
        self.bullwhip_so_far = self.st_dev_demand / self.demand_rate 

        if self.bullwhip_boolean:
            #"tool" usage to obtain economic order quantity:
            econ_order_quantity = econ_order_quant(self.demand_rate, self.ordering_cost, self.holding_cost)
            self.tool_result = econ_order_quantity
            if np.isnan(econ_order_quantity):
                self.eoq = econ_order_quantity
            else:
                self.eoq = round(econ_order_quantity)

            prompt = self.generate_prompt(current_inventory, current_backlog, latest_order, demand, current_cost, objective_function, lead_time, in_transit_orders, self.bullwhip_so_far, self.eoq, latest_actions)
            #for debugging convo_runner.py: return "4"
            prompt += f"""\nGiven this context, what should be the next amount of inventory to order?
            Please provide only a number in the form of an integer value where integer value is a number from 0 to {self.max_ordering_capacity}.
            Enclose your numerical answer within triple brackets, for example: [[[2]]]. Give only a numerical answer,  no reasoning."""
        else:
            if self.use_tool:
                tool_output = act_with_tool_prediction_model(self, demand, observation)
            else:
                tool_output = None
            self.tool_result = tool_output
            prompt = self.generate_prompt(current_inventory, current_backlog, latest_order, demand, current_cost, objective_function, lead_time, in_transit_orders, self.bullwhip_so_far, tool_output, latest_actions)
            prompt += f"""\nGiven this context, what should be the next amount of inventory to order?
            Please provide only a number in the form of an integer value where integer value is a number from 0 to {self.max_ordering_capacity}.
            Enclose your numerical answer within triple brackets, for example: [[[2]]]. Give only a numerical answer,  no reasoning."""

        max_retries = 10
        for attempt in range(max_retries):
            try:
                logger.info(f"Printing prompt: {prompt}")
                response = self.model.generate_content(contents =prompt, generation_config=generation_config, stream=False) #Google AI 2
                response_after_answer = response.text
                logger.info(f"response after answer: {response_after_answer}")
                numerical_answer = re.search(r'\d+', response_after_answer)
                parsed_answer = int(numerical_answer.group())
                #Sometimes the LLM-agent returns a response higher than self.max_ordering_capacity, even though self.max_ordering_capacity is specified in the prompt.
                #and does not budge from this recommendation. In these cases, we cap the response at max_ordering_capacity.
                #I tried asking for a new response, but the LLM-agent kept returning the same response above max_ordering_capacity.
                #If the parsed_answer exceeds the limit, cap it:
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


    def update(self, reward, done):
        # This agent does not update based on experiences
        pass   

    @backoff.on_exception(backoff.expo, openai.RateLimitError)
    def invoke_convo_pass(self, convo_so_far, last_message, summarize_or_convo):
        #for debugging convo_runner.py: return "4"
        #Last message is not currently being used, but was used in the previous implementation
        #to separate the last message from the rest of the conversation.

        
        total_prompt = convo_so_far #Excluded: initial_message.format(i=self.agent_id) + 
        self.number_of_tokens += num_tokens_from_string(total_prompt, "cl100k_base") 
        if not summarize_or_convo:
            convo_so_far += f"""\nGiven this information, what should be the next amount of inventory to order?
                Please provide only a number in the form of an integer value where integer value is a number from 0 to {self.max_ordering_capacity}.\n
                Enclose your numerical answer within triple brackets, for example: [[[2]]]. Give only a numerical answer,  no reasoning.
                Answer:"""
        response = None
        while response is None:
            try:
                response = self.model.generate_content(contents=convo_so_far, generation_config=generation_config, stream=False) #Google AI 2

                #$#response = self.generate_response(convo_so_far, self.agent_id) #OpenAI
                #With llama models:
                #inputs = self.tokenizer(convo_so_far, return_tensors="pt", max_length=self.token_limit, truncation=True).to(self.device)
                #outputs = self.model.module.generate(inputs['input_ids'], max_new_tokens=10, eos_token_id=self.tokenizer.eos_token_id, pad_token_id=self.tokenizer.eos_token_id)
                #response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            except Exception as e:
                print(f"Error in act method: {e}")
                logger.info(f"Waiting for API to become available. {e}")
                time.sleep(10)
                continue
        #For llama3 implementation:
        #response_after_answer = response.split(last_message)[1].strip()
        #For non - llama3 implementation:
        response_after_answer = response.text
        if not summarize_or_convo:
            #response_after_answer = response_after_answer.split("[[[")[1].strip() #for implementation with llama3
            #If not llama3 implementation, use the following line:
            response_after_answer =response.text#.split("[[[")[1].strip() #for implementation with gemini or openai
        logger.info(f"response after answer: {response_after_answer}")
        
        if not summarize_or_convo: #AKA if we are in the agreement stage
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
                resp = self.model.generate_content(contents=new_prompt, generation_config=generation_config, stream=False) #Google AI 2
                decision = resp.text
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
            return int(numerical_answer.group()) # instead of response_after_answer
        else:
            return response_after_answer
        
        
    def call_llm_locally(self, prompt):
        #For debugging convo_runner.py: return "4"
        

        #Currently not using total_prompt. Would be a way of introducing initial msg at start of each query to llm.
        #total_prompt = initial_message.format(i=self.agent_id) + prompt
        #self.number_of_tokens += num_tokens_from_string(total_prompt, "cl100k_base")
        response = None
        while response is None:
            try:

                logger.info(f"Printing prompt: {prompt}")
                response = self.model.generate_content(contents=prompt, generation_config=generation_config, stream=False) #Google AI 2
                response_after_answer = response.text
                #$#response = self.generate_response(prompt, self.agent_id) #OpenAI
                #Using old llama models:
                #inputs = self.tokenizer(prompt, return_tensors="pt", max_length=self.token_limit, truncation=True).to(self.device)
                #outputs = self.model.module.generate(inputs['input_ids'], max_new_tokens=10, eos_token_id=self.tokenizer.eos_token_id, pad_token_id=self.tokenizer.eos_token_id)
                #response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
                #self.current_key_index += 1
            except Exception as e:
                logger.info(f"Error in call_llm_locally method: {e}")
                time.sleep(10) 
                continue
        
        logger.info(f"LLM response: {response.text}") #@# .text 4 gemini-flash
        #response_after_answer = response #.split("]]].")[1].strip()
        #For llama3 implementation:
        #response_after_answer = (response.split("]]].")[1].strip()).split("[[[")[1].strip() #for implementation with llama3
        #If not llama3 implementation, use the following line:
        parts = response.text.split("[[[")
        if len(parts) > 1:
            response_after_answer = parts[1].strip()
        else:
            numerical_answer = re.search(r'\d+', response.text)
            response_after_answer = str(numerical_answer.group()) if numerical_answer else "0"
        logger.info(f"response after answer: {response_after_answer}")
        
        
        return response_after_answer

    
    def generate_prompt(self, current_inventory, current_backlog, latest_order, demand, current_cost, objective_function, lead_time, in_transit_orders, most_recent_bullwhip, tool_output, latest_actions):
        conversation_context = self.memory.load_memory_variables({})

        obs = (
            f"Start of prompt: Current observation: "
            f"Current inventory level: {current_inventory}\n"
            f"Current backlog: {current_backlog}\n"
            f"Latest order: {latest_order}\n\n"
            f"Current cumulative local cost for Agent #{self.agent_id}: {current_cost}\n"
            f"Objective function: {objective_function}\n\n"
            "Historical observations follow next:\n"
        )
    
        prompt_tokens = len(self.tokenizer.encode(obs))
        historical_observations = [msg.content for msg in conversation_context.get("history", []) if msg.content]        
        selected_observations = historical_observations[-self.num_obs_memory:]
        
        truncated_observations = ""
        for observation in selected_observations:  
            message_string = observation
            text_tokens = len(self.tokenizer.encode(message_string))
            if prompt_tokens + text_tokens > self.token_limit:
                break
            truncated_observations += message_string + "\n"
            prompt_tokens += text_tokens

        self.short_history = selected_observations
        len_demand = len(demand)

        

        if self.bullwhip_boolean:
            if self.use_tool:
                logger.info("Using tool for bullwhip effect metric")
                prompt_name = "llm_prompt_simple_with_tool" #Changes based on bw_prompts.py vs costs_prompts.py
                if prompt_name not in bw_prompts:
                    raise ValueError(f"Prompt name '{prompt_name}' not found in prompts dictionary.")
                prompt_template = bw_prompts[prompt_name]
                promt_info_sharing_template = bw_prompts["llm_prompt_simple_with_tool_no_question"]
            else:
                logger.info("Without tool for bullwhip effect metric")
                prompt_name = "llm_prompt_simple" #Changes based on bw_prompts.py vs costs_prompts.py
                if prompt_name not in bw_prompts:
                    raise ValueError(f"Prompt name '{prompt_name}' not found in prompts dictionary.")
                prompt_template = bw_prompts[prompt_name]
                promt_info_sharing_template = bw_prompts["llm_prompt_simple_no_question"]
        else:
            if self.use_tool:
                logger.info("Using tool for global costs metric")
                prompt_name = "llm_prompt_simple_with_tool" # -> This will be taken from costs_prompts.py
                if prompt_name not in cost_prompts:
                    raise ValueError(f"Prompt name '{prompt_name}' not found in prompts dictionary.")
                prompt_template = cost_prompts[prompt_name]
                promt_info_sharing_template = cost_prompts["llm_prompt_simple_with_tool_no_question"]
            else:
                logger.info("Without tool for global costs metric")
                prompt_name = "llm_prompt_simple" # -> This will be taken from costs_prompts.py
                if prompt_name not in cost_prompts:
                    raise ValueError(f"Prompt name '{prompt_name}' not found in prompts dictionary.")
                prompt_template = cost_prompts[prompt_name]
                promt_info_sharing_template = cost_prompts["llm_prompt_simple_no_question"] 
        
        prompt = prompt_template.format(
            agent_id = self.agent_id,
            action_history = latest_actions,
            current_inventory = current_inventory,
            current_backlog = current_backlog,
            latest_order = latest_order,
            current_cost = current_cost,
            objective_function = objective_function,
            historical_observations = truncated_observations,
            len_demand = len_demand,
            demand_history = demand,
            lead_time = lead_time,
            num_obs_memory = self.num_obs_memory,
            in_transit_orders_string = in_transit_orders,
            max_ordering_capacity = self.max_ordering_capacity,
            max_inventory_capacity = self.max_inventory_capacity,
            bullwhip_effect = most_recent_bullwhip,
            tool_output = tool_output
        )
 
        struct_prompt_info_sharing = promt_info_sharing_template.format(
            agent_id = self.agent_id,
            action_history = latest_actions,
            current_inventory = current_inventory,
            current_backlog = current_backlog,
            latest_order = latest_order,
            current_cost = current_cost,
            objective_function = objective_function,
            historical_observations = truncated_observations,
            len_demand = len_demand,
            demand_history = demand,
            lead_time = lead_time,
            num_obs_memory = self.num_obs_memory,
            in_transit_orders_string = in_transit_orders,
            max_ordering_capacity = self.max_ordering_capacity,
            max_inventory_capacity = self.max_inventory_capacity,
            bullwhip_effect = most_recent_bullwhip,
            tool_output = tool_output
        )
        
        #This is the prompt separated from final question, so it can be concatenated with other elements, like tools
        #We save this information in self.prompt_agent_info to be used in the info sharing and in the conversation
        self.prompt_agent_info = struct_prompt_info_sharing 
        #hint:
        self.prompt_agent_info += "\n To avoid demand amplification, please do not order values much higher than the demand from your client/direct downstream (lower-number) agent. In other words, pay a lot of attention to the [PREVIOUS DEMAND INFO]\n"
        
        if self.use_tool:
            tool_prompt = f"""The [{self.tool_name}] tool has been activated. The result obtained 
            from this tool is: [{self.tool_result}].\n"""
            #gemini-1.5-pro-latest: remove hints completely
            #hint = """Please give a lot of weight to this forecast in your decision-making process. Make sure the final solution is as close to the tool output as possible"""
            hint = """Please give a lot of weight to this forecast in your decision-making process. Use it as an upper bound for the final output."""

            #TRY THIS INSTEAD:
            #hint = """Please consider the output of this tool as one of the factors in your decision-making process."""
            #HINT 4 GEMINI PRO:
            #"the prediction obtained..."
            #hint = """This tool output could be considered an indicator of the optimal order quantity. Give it the same weight as the other information in your decision-making process.\n"""
            self.prompt_agent_info += tool_prompt
            #gemini-1.5-pro-latest: remove hints completely
            self.prompt_agent_info += hint
            #self.prompt_agent_info += f"""\nGiven this context, what should be the next amount of inventory to order?
            #Please provide only a number in the form of an integer value where integer value is a number from 0 to {self.max_ordering_capacity}.
            #Enclose your numerical answer within triple brackets, for example: [[[2]]]. Give only a numerical answer,  no reasoning."""

        if self.use_tool:
            return self.prompt_agent_info
        print("XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX")
        return prompt

    def update_memory(self, current_inventory, current_backlog, latest_order):
        if latest_order is None:
            observation_text = {"current_inventory": int(current_inventory),"current_backlog": int(current_backlog),"latest_order": "Latest order not available."}
        else:
            observation_text = {"current_inventory": int(current_inventory),"current_backlog": int(current_backlog),"latest_order": int(latest_order)}
        observation_json = json.dumps(observation_text)
        self.memory.save_context({"input": observation_json}, {"output": ""})

####################################################################################################
####################################################################################################
####################################################################################################
 
    def debug_memory(self):
        conversation_context = self.memory.load_memory_variables({})
        historical_observations = conversation_context.get("history", [])
        for idx, observation in enumerate(historical_observations[-10:]):
            print(f"{idx+1}: {observation.content}")

    def try2(self, prompt_initial, message):
        #Method used in old llama implementation, not currently used
        prompt = prompt_initial + message
        inputs = self.tokenizer(prompt, return_tensors="pt", max_length=self.token_limit, truncation=True).to(self.device)
        outputs = self.model.module.generate(inputs['input_ids'], max_new_tokens=10, eos_token_id=self.tokenizer.eos_token_id, pad_token_id=self.tokenizer.eos_token_id)
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        # Debug the response to understand what the model generates
        logger.info(f"LLM response: {response}")
        
        response_after_answer = response #.split("]]].")[1].strip()
        logger.info(f"response after answer: {response_after_answer}")

        numerical_answer = re.search(r'\d+', response_after_answer)
        while numerical_answer is None:
            logger.info(f"No Numerical Answer -> {numerical_answer}")
            decision = self.try2(prompt, "Only numbers are admitted. No \"?\", \".\", \"!\", \"??\", \"_\" or other symbols are allowed. Your numerical answer:")
            if decision is not None and not isinstance(decision, str):
                decision = str(decision)
            numerical_answer = re.search(r'\d+', decision)
            logger.info(f"Numerical Answer: {numerical_answer}")
            if numerical_answer:
                return int(numerical_answer.group())
        else:
            return int(numerical_answer.group())  

####################################################################################################################
####################################################################################################################
############ AFTER CONVO PROMPT GENERATION & PROCESSING: ###########################################################


    def generate_prompt_after_convo(self, conversation_decision, conversation_summary, tentative_decision, objective_function, current_inventory, current_cost, current_backlog, latest_order, demand, history):

        obs = (
            f"Start of prompt: Current observation: "
            f"Current inventory level: {current_inventory}\n"
            f"Current backlog: {current_backlog}\n"
            f"Latest order: {latest_order}\n\n"
            f"Current cumulative local cost (for this agent): {current_cost}\n"
            f"Objective function: {objective_function}\n\n")

        #not in use:
        new_prompt = (
            f"""Start of prompt:
            This agent has had a conversation with a neighboring agent in the supply chain. 
            The tentative decision from the solo agent (before the conversation) is to
            order the following amount of units: {tentative_decision}.\n\n"
            The summary of the conversation with the neighboring agent is as follows:\n
            {conversation_summary}\n\n"
            \nGiven this context, what should be the next amount of inventory to order? 
            Please provide only a number in the form of an integer value where integer value is a number from 0 to {self.max_ordering_capacity}.\n
            Answer:"""
        )
        #not in use:
        different_prompt = (
            f"""{obs} + "Historical observations: \n {str(history)} \n\n 
            The last 10 steps had a demand of: {str(demand)} from the previous agent.\n\n
            In this serial supply chain simulation, orders are processed one after the other in a sequential manner.
            Each step in the supply chain has its own processing time, leading to varying lead times for orders to be completed.
            This environment is designed to mimic real-world supply chain challenges, including the balancing act between maintaining
            sufficient inventory levels to meet demand and minimizing holding costs to keep overall costs low. 
            There is a very high cost associated with holding excess inventory, which can lead to significant financial losses.
            Penalties are incurred for unmet demand, representing lost sales or dissatisfied customers, which further complicates
            decision-making. The simulation also introduces random fluctuations in demand to simulate market variability,
            requiring adaptive strategies to efficiently manage inventory and order quantities.
            Remember: there is a very high cost associated with holding excess inventory, which can lead to significant financial losses.
            This agent has had a conversation with a neighboring agent that is more upstream in the supply chain (has a higher number).
            The tentative decision from the solo agent (before the conversation) is to
            order the following amount of units: {tentative_decision}.\n\n
            The final decisions of the conversations with the neighboring agents are as follows:\n
            {conversation_decision}\n\n
            
            \nGiven this context, and considering both current and historical data, what should be the next amount of inventory to order?
            Please provide only a number in the form of an integer value where integer value is a number from 0 to {self.max_ordering_capacity}.\n
            Enclose your numerical answer within triple brackets, for example: [[[7]]]. Give only a numerical answer,  no reasoning.
            Answer:"""
        )
        #currently in use prompt_after_convo:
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
        #The following gets added to the prompt irrespective of the bullwhip_boolean (aka bullwhip or global costs metric)
        prompt_after_convo += """Here is some information about the environment, based on your local point of view as agent {i}:""".format(i=self.agent_id)
        prompt_after_convo += self.prompt_agent_info
        prompt_after_convo += """Here is the tentative decision made by agent {i} before the conversation: {tentative_decision}""".format(i=self.agent_id, tentative_decision=tentative_decision)
        prompt_after_convo += """The final decisions of the conversations with the neighboring agents is as follows:\n
            {conversation_decision}\n. The final summary of the conversations is as follows: {conversation_summary}""".format(conversation_summary=conversation_summary, conversation_decision=conversation_decision)

        prompt_after_convo += f"""\nGiven this information, what should be the next amount of inventory to order?
            Please provide only a number in the form of an integer value where integer value is a number from 0 to {self.max_ordering_capacity}. The answer should be higher than 0.\n
            Enclose your numerical answer within triple brackets, for example: [[[2]]]. Give only a numerical answer,  no reasoning.
            Answer:"""
        #Alternative prompt:
        pac = f"""You are agent {self.agent_id}. You have had conversations with other agents in a supply chain to decide the amount of inventory to order.\nThe final decisions of the conversations with the neighboring agents is as follows:\n
            {conversation_decision}\n. The final summary of the conversations is as follows: {conversation_summary}""".format(conversation_summary=conversation_summary, conversation_decision=conversation_decision)
        pac += f"""\nGiven this information, what should be the next amount of inventory to order?
            Please provide only a number in the form of an integer value where integer value is a number from 0 to {self.max_ordering_capacity}.\n
            Enclose your numerical answer within triple brackets, for example: [[[2]]]. Give only a numerical answer,  no reasoning.
            Answer:"""
        logger.info(f"Full Prompt after conversation: {prompt_after_convo}")
        return prompt_after_convo
    
    def act_after_convo_type_2(self, conversation_decisions, conversation_summaries, tentative_decision, objective_function, current_inventory, current_cost, current_backlog, latest_order, demand, history):

        logger.info("ACT - After conversation type 2")
        logger.info(f"Agent {self.agent_id} - Conversation Decisions: {conversation_decisions}")
        prompt = self.generate_prompt_after_convo(conversation_decisions, conversation_summaries, tentative_decision, objective_function, current_inventory, current_cost, current_backlog, latest_order, demand, history)
        decision = self.call_llm_locally(prompt)
        logger.info(f"Agent {self.agent_id} after-convo LLM Response: {decision}")
        match = re.search(r'\b\d+\b', decision)
        print("LLM Match: ", match)
        logger.info(f"LLM Match: {match}")
        if match:
            order_amount = int(match.group()) # Extracts the first integer from the response
            self.previous_order_amount = order_amount
        else:
            print("DECISION: ", decision)
            match = re.search(r'\b(\d+)\b', decision)
            if match:
                order_amount = int(match.group(1))
            else:
                print("DECISION: ", decision)
                print("We have a problem with the order amount. We default to previous order amount.")
                raise RuntimeError("Could not identify order amount in the response")

        print(f"Agent {self.agent_id} Order Amount: {order_amount}")
        return order_amount
    

