import os
import re
import json
import requests
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
#pipeline:
#from transformers import pipeline



class LlmJsonAgent:
    def __init__(self, agent_id, shared_model):
        self.agent_id = agent_id
        self.model = shared_model['model']
        self.tokenizer = shared_model['tokenizer']
        self.device = shared_model['device']
        self.observation_directory = "/home/scail/Documents/GitHub/llm-powered-agent-network/"
        # api stuff:
        #self.tokenizer = AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3-8B-Instruct", token=os.environ.get("HF_TOKEN"))
        
        #pipeline:
        #self.generator = pipeline('text-generation', model=self.model_name)
        #local:
        #self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        #self.model = AutoModelForCausalLM.from_pretrained(self.model_name)

        self.token_limit = 8000  # Set a token limit slightly less than 8192
        

    def act(self, observation):

        #tell the LLM what the current inventory level is
        #store it in the historical LLM file
        #LLM should make decision on how much to order (act) based on its personal files
        #NO COMMUNICATION HAPPENING YET

        if observation is None:
            print("Received None as observation in act method")
            raise RuntimeError("Received None as observation in act method.")
        
        current_inventory = observation[0]
        current_backlog = observation[1]
        latest_order = observation[2]

        prompt = self.generate_prompt(current_inventory, current_backlog, latest_order)

        #self.test_llm_api(self.api_key)

        decision = self.call_llm_locally(prompt)
        #print("LLM Response: ", decision)
        first_line = decision.splitlines()[0]  # Consider only the first line of the response
        print("First Line: ", first_line)  # Debug print to see the first line

        # extract the first integer from the response
        match = re.search(r'\b\d+\b', decision)

        print("LLM Match: ", match)

        if match:
            order_amount = int(match.group())
        else:
            print("DECISION: ", decision)
            raise RuntimeError("Could not identify order amount in the response")

        
        return order_amount
        
        
    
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
        print("FULL RESPONSE", response)
        
        response_parts = response.split(prompt)
        if len(response_parts) > 1:
            generated_answer = response_parts[1].strip()
        else:
            raise RuntimeError("Could not separate answer from prompt")

        print("Generated Answer: ", generated_answer)
        return generated_answer


    def generate_prompt(self, current_inventory, current_backlog, latest_order):
        historical_observations = self.get_historical_observations()
        #conversation_context = self.memory.get(agent_id=self.agent_id)

        obs = (
            f"Current inventory level: {current_inventory}\n"
            f"Current backlog: {current_backlog}\n"
            f"Latest order: {latest_order}\n\n"
            "Historical observations:\n"
        )
        prompt_tokens = len(self.tokenizer.encode(obs))
        max_tokens = self.token_limit - prompt_tokens

        observation_texts = []
        for observation in historical_observations: 
            observation_text = (
                f"Step: {observation['current_step']}, "
                f"Inventory: {observation['current_inventory']}, "  
                f"Backlog: {observation['current_backlog']}, "
                f"Order: {observation['latest_order']}\n"
            )
            observation_texts.append(observation_text)
        
        truncated_observations = ""
        for text in observation_texts:  
            text_tokens = len(self.tokenizer.encode(text))
            if prompt_tokens + text_tokens > self.token_limit:
                break
            truncated_observations += text
            prompt_tokens += text_tokens

        prompt = truncated_observations
        prompt += "\nBased on the current and historical data, what should be the next amount of inventory to order? Please provide only one number as answer.\nAnswer:"
        return prompt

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


