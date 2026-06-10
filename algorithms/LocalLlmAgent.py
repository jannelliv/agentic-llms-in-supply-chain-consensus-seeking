import os
import re
import json
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from langchain.memory import ConversationBufferMemory
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain_core.messages.human import HumanMessage


class LocalLlmAgent:
    def __init__(self, agent_id):
        self.agent_id = agent_id
        #self.model_name = "microsoft/phi-1_5"
        self.model_name = "meta-llama/Meta-Llama-3-8B-Instruct"
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, token=os.environ.get('HF_TOKEN'))
        self.model = AutoModelForCausalLM.from_pretrained(self.model_name)
        self.memory = ConversationBufferMemory(memory_key="history", return_messages=True)
        self.token_limit = 8000  # Set a token limit slightly less than 8192


    def act(self, observation):

        #LLM should make decision on how much to order (act) based on its personal history and the current observation
        #NO COMMUNICATION HAPPENING YET

        if observation is None:
            print("Received None as observation in act method")
            raise RuntimeError("Received None as observation in act method.")

        current_inventory = observation[0]
        current_backlog = observation[1]
        latest_order = observation[2]

        self.update_memory(current_inventory, current_backlog, latest_order)
        prompt = self.generate_prompt(current_inventory, current_backlog, latest_order)



        decision = self.call_llm_locally(prompt)
        lines = decision.splitlines()[:3]  # Consider the first 3 lines of the response
        processed_decision = " ".join(lines)  # Join them into a single string

        # extract the first integer from the response
        match = re.search(r'\b\d+\b', processed_decision)

        print("LLM Match: ", match)

        if match:
            order_amount = int(match.group())
        else:
            print("DECISION: ", decision)
            match = re.search(r'\b(\d+)\b', processed_decision)
            if match:
                order_amount = int(match.group(1))
            else:
                print("DECISION: ", decision)
                order_amount =13
                print("We have a problem with the order amount. Using default value of 13")


        return order_amount



    def update(self, reward, done):
        # This agent does not update based on experiences
        pass

    def call_llm_locally(self, prompt):
        print("Calling LLM locally")

        #Using transformers library:
        inputs = self.tokenizer(prompt, return_tensors="pt", max_length=self.token_limit, truncation=True)

        outputs = self.model.generate(**inputs, max_new_tokens=10, eos_token_id=self.tokenizer.eos_token_id)
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        # Debug the response to understand what the model generates
        print("Raw Response:", response)
        response_parts = response.split("Answer:")
        if len(response_parts) > 1:
            generated_answer = response_parts[1].strip()
        else:
            raise RuntimeError("Could not separate answer from prompt")

        print("Generated Answer: ", generated_answer)
        return generated_answer


    def generate_prompt(self, current_inventory, current_backlog, latest_order):
        conversation_context = self.memory.load_memory_variables({})

        obs = (
            f"Start of prompt: Current observation: Current inventory level: {current_inventory}\n"
            f"Current backlog: {current_backlog}\n"
            f"Latest order: {latest_order}\n\n"
            "Historical observations follow next:\n"
        )

        prompt_tokens = len(self.tokenizer.encode(obs))
        historical_observations = conversation_context.get("history", [])
        print(f"Type of historical_observations: {type(historical_observations)}")

        selected_observations = historical_observations[-10:]

        truncated_observations = ""
        for observation in selected_observations:
            print(f"ERROR: Type of observations: {type(observation)}")
            message_string = observation.content
            text_tokens = len(self.tokenizer.encode(message_string))
            if prompt_tokens + text_tokens > self.token_limit:
                break
            truncated_observations += message_string + "\n"
            prompt_tokens += text_tokens

        prompt = (
            obs + truncated_observations +
            "\nBased on the current and historical data, what should be the next amount of inventory to order? "
            "Please provide only one number as answer.\n"
            "Answer:"
        )
        print("Full Prompt:", prompt)  # Debug print to see the full prompt
        return prompt

    def update_memory(self, current_inventory, current_backlog, latest_order):

        observation_text = {
        "current_inventory": int(current_inventory),
        "current_backlog": int(current_backlog),
        "latest_order": int(latest_order)
        }
        observation_json = json.dumps(observation_text)
        print(f"Type of observation_json: {type(observation_json)}")
        self.memory.save_context({"input": observation_json}, {"output": ""})
