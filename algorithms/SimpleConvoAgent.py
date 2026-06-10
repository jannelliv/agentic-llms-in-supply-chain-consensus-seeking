import os
import re
import json
import requests
import numpy as np
import torch
import logging
#api:
# local:
from transformers import AutoModelForCausalLM, AutoTokenizer
#pipeline:s
#from transformers import pipeline

from langchain.memory import ConversationBufferMemory
from langchain.memory import ConversationBufferWindowMemory
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain_core.messages.human import HumanMessage

logger = logging.getLogger('train_env_logger')

class SimpleConvoAgent:
    def __init__(self, agent_id, shared_model):
        self.agent_id = agent_id
        self.model = shared_model['model']
        self.tokenizer = shared_model['tokenizer']
        self.device = shared_model['device']

        
        #TODO: try k = 10
        self.memory = ConversationBufferMemory(memory_key="history", return_messages=True)
        self.convo_memory_downstream = ConversationBufferWindowMemory(memory_key="convo", k=5)
        self.convo_memory_upstream = ConversationBufferWindowMemory(memory_key="convo", k=5)
        self.token_limit = 8000  # Set a token limit slightly less than 8192
        #self.previous_order_amount = 0
        
    def generate_response(self, input_text):
        # Additional functionality for tool usage
        #tool_results = self.use_tool.search(input_text)
        #input_text += " " + tool_results
        
        #Unnecessary:
        #self.convo_memory.add(f"Neighboring agent response: {input_text}")
        buffer_text = self.memory.buffer if isinstance(self.memory.buffer, list) else [self.memory.buffer]
        inputs = self.tokenizer(self.memory.buffer, return_tensors="pt")
        outputs = self.model.generate(**inputs)
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        self.convo_memory.add(f"Agent {self.agent_id} response: {response}")
        return response

    def act(self, observation, demand_list, current_cost, objective_function):

        #LLM should make decision on how much to order (act) based on its personal history and the current observation

        if observation is None:
            print("Received None as observation in act method")
            raise RuntimeError("Received None as observation in act method.")
        
        current_inventory = observation[0]
        current_backlog = observation[1]
        latest_order = observation[2]
        demand = demand_list

        print(f"Agent {self.agent_id} Observation - Inventory: {current_inventory}, Backlog: {current_backlog}, Latest Order: {latest_order}")
        if self.agent_id==0:
                print(f"Agent {self.agent_id} Observation - Inventory: {current_inventory}, Backlog: {current_backlog}, Latest Order: {latest_order}")

        self.update_memory(current_inventory, current_backlog, latest_order)
        self.debug_memory()
        
        prompt, history = self.generate_prompt(current_inventory, current_backlog, latest_order, demand, current_cost, objective_function)


        decision = self.call_llm_locally(prompt)
        print(f"Agent {self.agent_id} LLM Response: {decision}")
        #print("LLM Response: ", decision)
        #lines = decision.splitlines()[:3]  # Consider the first 3 lines of the response
        #processed_decision = " ".join(lines)  # Join them into a single string        print("First Line: ", first_line)  # Debug print to see the first line

        # extract the first integer from the response
        match = re.search(r'\b\d+\b', decision)

        print("LLM Match: ", match)

        if match:
            order_amount = int(match.group()) # Extract the first integer from the response
            self.previous_order_amount = order_amount
        else:
            print("DECISION: ", decision)
            match = re.search(r'\b(\d+)\b', decision)
            if match:
                order_amount = int(match.group(1))
                #self.previous_order_amount = order_amount
            else:
                print("DECISION: ", decision)
                #order_amount =self.previous_order_amount
                print("We have a problem with the order amount. We default to previous order amount.")
                raise RuntimeError("Could not identify order amount in the response")

        print(f"Agent {self.agent_id} Order Amount: {order_amount}")
        return order_amount, history
        
    def send_message(self, message):
        # Store the message in the conversation memory
        self.convo_memory.save_context({"input": message}, {"output": ""})  
    
    def update(self, reward, done):
        # This agent does not update based on experiences
        pass    

    def call_llm_locally(self, prompt):
        print("Calling LLM locally")
        #pipeline:
        #response = self.generator(prompt, max_new_tokens=10)
        #generated_answer = response[0]['generated_text']

        #Using transformers library:
        inputs = self.tokenizer(prompt, return_tensors="pt", max_length=self.token_limit, truncation=True).to(self.device)

        outputs = self.model.module.generate(inputs['input_ids'], max_new_tokens=10, eos_token_id=self.tokenizer.eos_token_id)
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        # Debug the response to understand what the model generates
        #print("Raw Response:", response)
        ##response_parts = response.split("Answer:")
        response_parts = response.split("[[[")
        if len(response_parts) > 1:
            generated_answer = response_parts[1].split("]]]")[0].strip()
            print("Generated Answer: ", generated_answer)
        else:
            raise RuntimeError("Could not separate answer from prompt")
        '''
        if len(response_parts) > 1:
            generated_answer = response_parts[1].strip()
        else:
            raise RuntimeError("Could not separate answer from prompt")

        #print("Generated Answer: ", generated_answer)
        '''
        return generated_answer

    
    def generate_prompt(self, current_inventory, current_backlog, latest_order, demand, current_cost, objective_function):
        conversation_context = self.memory.load_memory_variables({})

        obs = (
            f"Start of prompt: Current observation: "
            f"Current inventory level: {current_inventory}\n"
            f"Current backlog: {current_backlog}\n"
            f"Latest order: {latest_order}\n\n"
            f"Current cumulative local cost (for this agent): {current_cost}\n"
            f"Objective function: {objective_function}\n\n"
            "Historical observations follow next:\n"
        )
    
        prompt_tokens = len(self.tokenizer.encode(obs))
        historical_observations = [msg.content for msg in conversation_context.get("history", []) if msg.content]        
        selected_observations = historical_observations[-10:]
        
        truncated_observations = ""
        for observation in selected_observations:  
            print(f"Type of observations: {type(observation)}")
            message_string = observation
            print(f"Memory-saved observation: {observation}")
            text_tokens = len(self.tokenizer.encode(message_string))#error
            if prompt_tokens + text_tokens > self.token_limit:
                break
            truncated_observations += message_string + "\n"
            prompt_tokens += text_tokens

        prompt = (
            obs + truncated_observations + 
            "The last 10 steps had a demand of: " + str(demand) + " from the previous agent.\n\n"
            "In this serial supply chain simulation, orders are processed one after the other in a sequential manner. "
            "Each step in the supply chain has its own processing time, leading to varying lead times for orders to be completed. "
            "This environment is designed to mimic real-world supply chain challenges, including the balancing act between maintaining "
            "sufficient inventory levels to meet demand and minimizing holding costs to keep overall costs low. "
            "There is a very high cost associated with holding excess inventory, which can lead to significant financial losses."
            "Penalties are incurred for unmet demand, representing lost sales or dissatisfied customers, which further complicates "
            "decision-making. The simulation also introduces random fluctuations in demand to simulate market variability, "
            "requiring adaptive strategies to efficiently manage inventory and order quantities. "
            "Remember: there is a very high cost associated with holding excess inventory, which can lead to significant financial losses."
            "\nGiven this context, and considering both current and historical data, what should be the next amount of inventory to order? "
            "Please provide only a number in the form of an integer value where integer value is a number from 0 to 20. \n"
            "Enclose your numerical answer within triple brackets, like this: [[[Your answer here]]].\n" #TODO test this new line solo agent
            "Answer:"
        )
        print("Full Prompt:", prompt)  # Debug print to see the full prompt
        logger.info(f"Full Prompt: {prompt}")

        return prompt, truncated_observations
    
    def update_memory(self, current_inventory, current_backlog, latest_order):
        
        observation_text = {
        "current_inventory": int(current_inventory),
        "current_backlog": int(current_backlog),
        "latest_order": int(latest_order)
        }
        observation_json = json.dumps(observation_text)
        self.memory.save_context({"input": observation_json}, {"output": ""})

    def get_historical_observations(self):
        filename = os.path.join(self.observation_directory, f'agent_{self.agent_id}_observations.json')
        
        if os.path.isfile(filename):
            if os.path.getsize(filename) > 0:  # Check if the file is not empty
                try:
                    with open(filename, 'r') as file:
                        data = json.load(file)
                        print(f"Historical observations loaded for agent {self.agent_id}. Total observations: {len(data)}")
                        return data[-10:]  # Return only the last 10 observations
                except json.JSONDecodeError as e:
                    print(f"JSON decoding error: {e}")
                    return []
            else:
                print(f"File {filename} is empty.")
                return []
        else:
            print(f"File {filename} does not exist.")
            return []
        
    def act_after_convo(self, conversation_summary, tentative_decision, objective_function, current_inventory, current_cost, current_backlog, latest_order, demand, history):

        
        prompt = self.generate_prompt_after_convo(conversation_summary, tentative_decision, objective_function, current_inventory, current_cost, current_backlog, latest_order, demand, history)


        decision = self.call_llm_locally(prompt)
        print(f"Agent {self.agent_id} after-convo-LLM Response: {decision}")
        #print("LLM Response: ", decision)
        #lines = decision.splitlines()[:3]  # Consider the first 3 lines of the response
        #processed_decision = " ".join(lines)  # Join them into a single string        print("First Line: ", first_line)  # Debug print to see the first line

        # extract the first integer from the response
        match = re.search(r'\b\d+\b', decision)

        print("LLM Match: ", match)

        if match:
            order_amount = int(match.group()) # Extract the first integer from the response
            self.previous_order_amount = order_amount
        else:
            print("DECISION: ", decision)
            match = re.search(r'\b(\d+)\b', decision)
            if match:
                order_amount = int(match.group(1))
                #self.previous_order_amount = order_amount
            else:
                print("DECISION: ", decision)
                #order_amount =self.previous_order_amount
                print("We have a problem with the order amount. We default to previous order amount.")
                raise RuntimeError("Could not identify order amount in the response")

        print(f"Agent {self.agent_id} Order Amount: {order_amount}")
        return order_amount

    def generate_prompt_after_convo(self, conversation_summary, tentative_decision, objective_function, current_inventory, current_cost, current_backlog, latest_order, demand, history):
        conversation_context = self.memory.load_memory_variables({})

        obs = (
            f"Start of prompt: Current observation: "
            f"Current inventory level: {current_inventory}\n"
            f"Current backlog: {current_backlog}\n"
            f"Latest order: {latest_order}\n\n"
            f"Current cumulative local cost (for this agent): {current_cost}\n"
            f"Objective function: {objective_function}\n\n")

        #omitting historical observations for now (TODO)
        old_prompt = (
            obs + history +
            "The last 10 steps had a demand of: " + str(demand) + " from the previous agent.\n\n"
            "In this serial supply chain simulation, orders are processed one after the other in a sequential manner. "
            "Each step in the supply chain has its own processing time, leading to varying lead times for orders to be completed. "
            "This environment is designed to mimic real-world supply chain challenges, including the balancing act between maintaining "
            "sufficient inventory levels to meet demand and minimizing holding costs to keep overall costs low. "
            "There is a very high cost associated with holding excess inventory, which can lead to significant financial losses."
            "Penalties are incurred for unmet demand, representing lost sales or dissatisfied customers, which further complicates "
            "decision-making. The simulation also introduces random fluctuations in demand to simulate market variability, "
            "requiring adaptive strategies to efficiently manage inventory and order quantities. "
            "Remember: there is a very high cost associated with holding excess inventory, which can lead to significant financial losses."
            
            f"This agent has had a conversation with a neighboring agent that is more upstream in the supply chain. "
            f"The tentative decision from the solo agent (before the conversation) is to"
            f"order the following amount of units: {tentative_decision}.\n\n"
            f"The summary of the conversation with the neighboring agent is as follows:\n"
            f"{conversation_summary}\n\n"
            
            "\nGiven this context, and considering both current and historical data, what should be the next amount of inventory to order? "
            "Please provide only a number in the form of an integer value where integer value is a number from 0 to 20.\n"
            "Answer:"
        )

        new_prompt = (
            f"Start of prompt:"
            f"This agent has had a conversation with a neighboring agent in the supply chain. "
            f"The tentative decision from the solo agent (before the conversation) is to"
            f"order the following amount of units: {tentative_decision}.\n\n"
            f"The summary of the conversation with the neighboring agent is as follows:\n"
            f"{conversation_summary}\n\n"
            "\nGiven this context, what should be the next amount of inventory to order? "
            "Please provide only a number in the form of an integer value where integer value is a number from 0 to 20.\n"
            "Answer:"
        )
    
        #prompt_tokens = len(self.tokenizer.encode(prompt))


        logger.info(f"Full Prompt after conversation: {old_prompt}")

        return old_prompt
####################################################################################################
####################################################################################################
####################################################################################################


    def test_llm_api(self, api_key):
        api_url = "https://api-inference.huggingface.co/models/meta-llama/Meta-Llama-3-8B-Instruct"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
        payload = {
            "inputs": "This is a test prompt. What is 2+2?",
            "parameters": {"max_length": 50}
        }
    
        response = requests.post(api_url, headers=headers, json=payload)
        if response.status_code != 200:
            print(f"Error response: {response.text}")  # Print the error response
        response.raise_for_status()  # Raise an error for unsuccessful requests
        print("RESPONSE")
        print(response.json())

    def call_llm_api(self, prompt):
        api_url = "https://api-inference.huggingface.co/models/meta-llama/Meta-Llama-3-8B-Instruct"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        payload = {
            "inputs": prompt,
            "parameters": {"max_length": 1000}
        }
        print("Calling LLM API")  

        response = requests.post(api_url, headers=headers, json=payload)
        print("RESPONSE:", response)
        if response.status_code != 200:
            print(f"Error response: {response.text}")  # Print the error response
        response.raise_for_status()  # Raise an error for unsuccessful requests
        return response.json()[0]['generated_text']
    
    def debug_memory(self):
        conversation_context = self.memory.load_memory_variables({})
        historical_observations = conversation_context.get("history", [])
        print(f"Agent {self.agent_id} Memory Content:")
        for idx, observation in enumerate(historical_observations[-10:]):
            print(f"{idx+1}: {observation.content}")  #????? .content?
