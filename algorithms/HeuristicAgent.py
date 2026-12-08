import numpy as np
import math
import logging

logger = logging.getLogger('train_env_logger')


def econ_order_quant(demand_rate, ordering_cost, holding_cost):
    partial_result = np.sqrt((2 * demand_rate * ordering_cost) / holding_cost)
    if np.isnan(partial_result):
        return partial_result
    return math.floor(partial_result)


class HeuristicAgent:
    def __init__(self, agent_id, max_inventory_capacity, fix_forecast_tool=False, max_ordering_capacity=100):
        self.reorder_threshold = 60  # little s in (s, S) policy: reorder when inventory drops below s
        self.big_s = 100  # big S in (s, S) policy, same as the LLM agents' max_ordering_capacity
        self.look_back = 9
        self.agent_id = agent_id
        self.fix_forecast_tool = fix_forecast_tool
        self.max_ordering_capacity = max_ordering_capacity
        self.max_inventory_capacity = max_inventory_capacity
        self.number_of_tokens = 0

        #Necessary for EOQ calculation:
        self.ordering_cost = 1
        self.holding_cost = 1
        self.demand_rate = 0

    def act_with_tool_prediction_model(self, data, observation, bullwhip_boolean):
        # data: demand of the last 30 steps, incl. backlog
        if not bullwhip_boolean:
            from tools.forecasting_tools import DemandForecasting
            if len(data) < self.look_back:
                return observation[3]  # too little history: order the next incoming shipment
            if self.fix_forecast_tool:
                return min(DemandForecasting.predict_next_linear_trend(data), self.max_ordering_capacity)
            model = DemandForecasting.train_model(data)
            X, _ = DemandForecasting.create_dataset(data)
            predictions = model.predict(X)
            return int(predictions[0])
        else:
            self.demand_rate = np.mean(data)
            return econ_order_quant(self.demand_rate, self.ordering_cost, self.holding_cost)

    def act_chen(self, data):
        # Chen et al. (2000) centralised demand benchmark: order the mean of observed demand.
        if len(data) == 0:
            return 0
        return int(round(np.mean(data)))

    def act(self, observation):
        # (s, S) policy: reorder up to S whenever inventory drops below s
        if observation is None:
            raise RuntimeError("Received None as observation in act method.")

        current_inventory = observation[0]
        order_amount = 0

        # max_inventory_capacity may be "unbounded" string when no cap is set
        if isinstance(self.max_inventory_capacity, str):
            self.max_inventory_capacity = 10**10
        if ((current_inventory < self.reorder_threshold) & (current_inventory < self.max_inventory_capacity)):
            order_amount = (self.big_s - current_inventory)
        logger.debug(f"Heuristic Agent {str(self.agent_id)} ordering amount: {str(order_amount)}")
        return order_amount
