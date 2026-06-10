import numpy as np
import math
import logging
from langchain_core.tools import tool



logger = logging.getLogger('train_env_logger')

def econ_order_quant(demand_rate, ordering_cost, holding_cost):
    partial_result = np.sqrt((2 * demand_rate * ordering_cost) / holding_cost)
    if np.isnan(partial_result):
        return partial_result
    return math.floor(partial_result)


class HeuristicAgent:
    def __init__(self, agent_id, max_inventory_capacity):
        self.reorder_threshold = 60 #was 60, 5; this is little s in the (s, S) policy
        #small s in (s, S) policy _ as soon as below s, elevate to big S
        self.big_s = 100 #was: 80, 15; this is big S in the (s, S) policy
        #Above: big S is same as upper threshold for llm-powered agents

        #USING PREDICTION MODEL AS TOOL:
        self.look_back = 9
        self.agent_id = agent_id
        self.max_inventory_capacity = max_inventory_capacity
        self.number_of_tokens = 0
        self.demand_variability_threshold = 10  #was: 5; Threshold to determine high demand variability

        #Necessary for EOQ calculation:
        self.ordering_cost = 1
        self.holding_cost = 1
        self.demand_rate = 0

    
    def act_with_tool_prediction_model(self, data, observation, bullwhip_boolean):
        #The agent's demand list (prev. 10 demands) is called "data" in this method.
        if not bullwhip_boolean:
            from tools.forecasting_tools import DemandForecasting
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
        else:
            #Implementation with EOQ:
            #print(f"Heuristic agent 4 bullwhip effect - baseline")
            self.demand_rate = np.mean(data)
            return econ_order_quant(self.demand_rate, self.ordering_cost, self.holding_cost)
            
            #Implementation with Chen 2000 benchmark:
            #if len(data) < 30:
                #print(f"Previous 30 demands (or less): {data}")
                #print(f"Mean of prev demands: {np.mean(data)}")
            #return np.mean(data)
    


    def act(self, observation):
        #Original act() method based on (s,S) policy
        if observation is None:
            #print("Received None as observation in act method")
            raise RuntimeError("Received None as observation in act method.")
               
        # Simple heuristic: Reorder if inventory below threshold
        current_inventory = observation[0]
        order_amount = 0

        #if current_inventory is string (aka "unbounded", for the LLM propmts), set to a very large number
        if isinstance(self.max_inventory_capacity, str):
            #current inventory is set to a very large number
            self.max_inventory_capacity = 10**10
        if ((current_inventory < self.reorder_threshold) & (current_inventory < self.max_inventory_capacity)):
            order_amount = (self.big_s - current_inventory)
        #print("Ordering", str(self.agent_id), str(order_amount))
        logger.debug(f"Heuristic Agent {str(self.agent_id)} ordering amount: {str(order_amount)}")
        return order_amount
   
    def update(self, reward, done):
        # This agent does not update based on experiences
        pass

