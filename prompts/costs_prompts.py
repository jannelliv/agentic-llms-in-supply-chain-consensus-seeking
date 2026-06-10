

prompts = {
    "basic_prompt": """
    Current inventory level: {current_inventory}
    Current backlog: {current_backlog}
    Latest order: {latest_order}
    
    Current cumulative local cost (for this agent): {current_cost}
    Objective function: {objective_function}
    
    Historical observations follow next:
    {historical_observations}

    The last {len_demand} step(s) had a demand of {demand} from the previous agent.

    In this serial supply chain simulation, orders are processed one after the other in a sequential manner.
    Each step in the supply chain has its own processing time, leading to varying lead times for orders to be completed.
    This environment is designed to mimic real-world supply chain challenges, including the balancing act between maintaining
    sufficient inventory levels to meet demand and minimizing holding costs to keep overall costs low.
    There is a very high cost associated with holding excess inventory, which can lead to significant financial losses.
    Penalties are incurred for unmet demand, representing lost sales or dissatisfied customers, which further complicates
    decision-making. The simulation also introduces random fluctuations in demand to simulate market variability,
    requiring adaptive strategies to efficiently manage inventory and order quantities.
    Remember: there is a very high cost associated with holding excess inventory, which can lead to significant financial losses.
    
    Given this context, and considering both current and historical data, what should be the next amount of inventory to order?
    Please provide only a number in the form of an integer value where integer value is a number from 0 to 20.
    Enclose your numerical answer within triple brackets, for example: [[[7]]]. Give only a numerical answer,  no reasoning.
    """
    ,

    "structured_prompt": """
    Scenario Description:
    This simulation of a serial supply chain processes orders in a sequential manner.
    The main challenge is to balance inventory levels to meet demand while minimizing holding costs.
    Holding excess inventory is very costly and can lead to financial losses.
    There are penalties for unmet demand, simulating lost sales or unhappy customers, adding complexity to decision-making.
    Random demand fluctuations are included to simulate market changes, necessitating adaptive inventory and order management strategies.
    High holding costs for excess inventory can lead to significant financial losses.
    In this scenario, the agent has to decide on the next amount of inventory to order.

    The fixed factor to consider is the objective function to achieve: {objective_function}

    To make this decision, there are also some variable factors to consider:
    Here are the current observations for this agent:
    Inventory level: {current_inventory}
    Backlog: {current_backlog}
    Latest order: {latest_order}
    
    Total cost for this agent so far: {current_cost}
    
    Here are the variable observations for the last 10 time steps:
    {historical_observations}

    Last {len_demand} steps showed a demand of {demand} from the prior agent.

    
    Given this context, and considering both current and historical data, what should be the next amount of inventory to order?
    Please provide only a number in the form of an integer value where integer value is a number from 0 to 20.
    Enclose your numerical answer within triple brackets, for example: [[[7]]]. Give only a numerical answer,  no reasoning.
    """

    ,
    #below: changed 'unmet demand' to 'backlog' -> very bad performance
    "structured_prompt_2": """
    Scenario Description:
    This simulation of a serial supply chain processes orders in a sequential manner.
    The main challenge is to balance inventory levels to meet demand while minimizing holding costs.
    Holding excess inventory is very costly and can lead to financial losses.
    There are penalties for backlog, simulating lost sales or unhappy customers, adding complexity to decision-making.
    Random demand fluctuations are included to simulate market changes, necessitating adaptive inventory and order management strategies.
    High holding costs for excess inventory can lead to significant financial losses.
    In this scenario, the agent has to decide on the next amount of inventory to order.

    The fixed factor to consider is the objective function to achieve: {objective_function}

    To make this decision, there are also some variable factors to consider:
    Here are the current observations for this agent:
    Inventory level: {current_inventory}
    Backlog: {current_backlog}
    Latest order: {latest_order}
    
    Total cost for this agent so far: {current_cost}
    
    Here are the variable observations for the last 10 time steps:
    {historical_observations}

    Last {len_demand} steps showed a demand of {demand} from the prior agent.

    The action (amount ordered) will arrive in {lead_time} time steps.

    Given this context, and considering both current and historical data, what should be the next amount of inventory to order?
    Please provide only a number in the form of an integer value where integer value is a number from 0 to 20.
    Enclose your numerical answer within triple brackets, for example: [[[7]]]. Give only a numerical answer,  no reasoning.
    """
    #SKIP TO structured_prompt_7

    ,
    #structured_prompt_3: changed 'unmet demand' to 'backlog' -> very bad performance
    "structured_prompt_3": """ 
    Scenario Description:
    This simulation of a serial supply chain processes orders in a sequential manner.
    The main challenge is to balance inventory levels to meet demand while minimizing holding costs.
    Holding excess inventory is very costly and can lead to financial losses.
    There are penalties for unmet demand, simulating lost sales or unhappy customers.
    Random demand fluctuations are included to simulate market changes, necessitating adaptive inventory and order management strategies.
    High holding costs for excess inventory can lead to significant financial losses.
    In this scenario, the agent has to decide on the next amount of inventory to order.

    The fixed factor to consider is the objective function to achieve: {objective_function}

    To make this decision, there are also some variable factors to consider:
    Here are the current observations for this agent:
    Inventory level: {current_inventory}
    Backlog: {current_backlog}
    Latest order: {latest_order}
    
    Total cost for this agent so far: {current_cost}
    
    Here are the variable observations for the last 10 time steps:
    {historical_observations}

    Last {len_demand} steps showed a demand of {demand} from the prior agent.

    
    Given this context, and considering both current and historical data, what should be the next amount of inventory to order?
    Please provide only a number in the form of an integer value where integer value is a number from 0 to {max_ordering_capacity}.
    Enclose your numerical answer within triple brackets, for example: [[[7]]]. Give only a numerical answer,  no reasoning.
    """

    , 


    "structured_prompt_4": """
    Scenario Description:
    This simulation of a serial supply chain processes orders in a sequential manner.
    The main challenge is to balance inventory levels to meet demand while minimizing holding costs.
    Holding excess inventory is very costly and can lead to financial losses.
    There are penalties for unmet demand, simulating lost sales or unhappy customers.
    Random demand fluctuations are included to simulate market changes, necessitating adaptive inventory and order management strategies.
    High holding costs for excess inventory can lead to significant financial losses.
    In this scenario, the agent has to decide on the next amount of inventory to order.

    The fixed factor to consider is the objective function to achieve: {objective_function}

    To make this decision, there are also some variable factors to consider:
    Here are the current observations for this agent:
    Inventory level: {current_inventory}
    Backlog: {current_backlog}
    Latest order: {latest_order}
    
    Total cost for this agent so far: {current_cost}
    
    Here are the variable observations for the last 10 time steps:
    {historical_observations}

    Last {len_demand} steps showed a demand of {demand} from the prior agent.

    
    Given this context, and considering both current and historical data, what should be the next amount of inventory to order?
    Please provide only a number in the form of an integer value where integer value is a number from 0 to {max_ordering_capacity}.
    Enclose your numerical answer within triple brackets, for example: [[[7]]]. Give only a numerical answer,  no reasoning.

    Example Input:

    Scenario Description:
    This simulation of a serial supply chain processes orders in a sequential manner.
    The main challenge is to balance inventory levels to meet demand while minimizing holding costs.
    Holding excess inventory is very costly and can lead to financial losses.
    There are penalties for unmet demand, simulating lost sales or unhappy customers.
    Random demand fluctuations are included to simulate market changes, necessitating adaptive inventory and order management strategies.
    High holding costs for excess inventory can lead to significant financial losses.
    In this scenario, the agent has to decide on the next amount of inventory to order.

    The fixed factor to consider is the objective function to achieve: Minimize the total cost, where the total cost is the sum of:
    - Holding cost: inventory level * (holding cost coefficient = 1)
    - Backlog cost: backlog level * (backlog cost coefficient = 1)
    - Ordering cost: order quantity * (ordering cost coefficient = 1)
    - Fixed cost: a fixed cost (= 1) if the order quantity is greater than zero

    To make this decision, there are also some variable factors to consider:
    Here are the current observations for this agent:
    Inventory level: 10
    Backlog: 0
    Latest order: 10
    
    Total cost for this agent so far: 0
    
    Here are the variable observations for the last 10 time steps:
    {{"current_inventory": 10, "current_backlog": 0, "latest_order": 10}}


    Last 1 steps showed a demand of [8] from the prior agent.

    
    Given this context, and considering both current and historical data, what should be the next amount of inventory to order?
    Please provide only a number in the form of an integer value where integer value is a number from 0 to {max_ordering_capacity}.
    Enclose your numerical answer within triple brackets, for example: [[[7]]]. Give only a numerical answer,  no reasoning.


    Example Output:
     [[[5]]] 
    """

    ,

    "structured_prompt_5": """
    Scenario Description:
    This simulation of a serial supply chain processes orders in a sequential manner.
    The main challenge is to balance inventory levels to meet demand while minimizing holding costs.
    Holding excess inventory is very costly and can lead to financial losses.
    There are penalties for unmet demand, simulating lost sales or unhappy customers.
    Random demand fluctuations are included to simulate market changes, necessitating adaptive inventory and order management strategies.
    High holding costs for excess inventory can lead to significant financial losses.
    In this scenario, the agent has to decide on the next amount of inventory to order.

    The fixed factor to consider is the objective function to achieve: {objective_function}

    To make this decision, there are also some variable factors to consider:
    Here are the current observations for this agent:
    Inventory level: {current_inventory}
    Backlog: {current_backlog}
    Latest order: {latest_order}
    
    Total cost for this agent so far: {current_cost}
    
    Here are the variable observations for the last 10 time steps:
    {historical_observations}

    Last {len_demand} steps showed a demand of {demand} from the prior agent.

    
    Given this context, and considering both current and historical data, what should be the next amount of inventory to order?
    Please provide only a number in the form of an integer value where integer value is a number from 0 to {max_ordering_capacity}.
    Enclose your numerical answer within triple brackets, for example: [[[7]]]. Give only a numerical answer,  no reasoning.

    Example Input:

    Scenario Description:
    This simulation of a serial supply chain processes orders in a sequential manner.
    The main challenge is to balance inventory levels to meet demand while minimizing holding costs.
    Holding excess inventory is very costly and can lead to financial losses.
    There are penalties for unmet demand, simulating lost sales or unhappy customers.
    Random demand fluctuations are included to simulate market changes, necessitating adaptive inventory and order management strategies.
    High holding costs for excess inventory can lead to significant financial losses.
    In this scenario, the agent has to decide on the next amount of inventory to order.

    The fixed factor to consider is the objective function to achieve: Minimize the total cost, where the total cost is the sum of:
    - Holding cost: inventory level * (holding cost coefficient = 1)
    - Backlog cost: backlog level * (backlog cost coefficient = 1)
    - Ordering cost: order quantity * (ordering cost coefficient = 1)
    - Fixed cost: a fixed cost (= 1) if the order quantity is greater than zero

    To make this decision, there are also some variable factors to consider:
    Here are the current observations for this agent:
    Inventory level: 10
    Backlog: 0
    Latest order: 10
    
    Total cost for this agent so far: 0
    
    Here are the variable observations for the last 10 time steps:
    {{"current_inventory": 10, "current_backlog": 0, "latest_order": 10}}


    Last 1 steps showed a demand of [8] from the prior agent.

    
    Given this context, and considering both current and historical data, what should be the next amount of inventory to order?
    Please provide only a number in the form of an integer value where integer value is a number from 0 to {max_ordering_capacity}.
    Enclose your numerical answer within triple brackets, for example: [[[7]]]. Give only a numerical answer,  no reasoning.


    Example Output:
    [[[5]]] 


    Example Input:
    Scenario Description:
    This simulation of a serial supply chain processes orders in a sequential manner.
    The main challenge is to balance inventory levels to meet demand while minimizing holding costs.
    Holding excess inventory is very costly and can lead to financial losses.
    There are penalties for unmet demand, simulating lost sales or unhappy customers.
    Random demand fluctuations are included to simulate market changes, necessitating adaptive inventory and order management strategies.
    High holding costs for excess inventory can lead to significant financial losses.
    In this scenario, the agent has to decide on the next amount of inventory to order.

    The fixed factor to consider is the objective function to achieve: Minimize the total cost, where the total cost is the sum of:
    - Holding cost: inventory level * (holding cost coefficient = 1)
    - Backlog cost: backlog level * (backlog cost coefficient = 1)
    - Ordering cost: order quantity * (ordering cost coefficient = 1)
    - Fixed cost: a fixed cost (= 1) if the order quantity is greater than zero

    To make this decision, there are also some variable factors to consider:
    Here are the current observations for this agent:
    Inventory level: 22
    Backlog: 0
    Latest order: 7
    
    Total cost for this agent so far: 1000
    
    Here are the variable observations for the last 10 time steps:
    {{"current_inventory": 22, "current_backlog": 0, "latest_order": 7}}
    {{"current_inventory": 22, "current_backlog": 0, "latest_order": 7}}
    {{"current_inventory": 22, "current_backlog": 2, "latest_order": 7}}
    {{"current_inventory": 22, "current_backlog": 0, "latest_order": 7}}
    {{"current_inventory": 22, "current_backlog": 0, "latest_order": 7}}
    {{"current_inventory": 22, "current_backlog": 5, "latest_order": 7}}
    {{"current_inventory": 22, "current_backlog": 0, "latest_order": 7}}
    {{"current_inventory": 22, "current_backlog": 0, "latest_order": 7}}
    {{"current_inventory": 22, "current_backlog": 6, "latest_order": 7}}
    {{"current_inventory": 22, "current_backlog": 5, "latest_order": 7}}


    Last 10 steps showed a demand of [7, 7, 7, 7, 7, 7, 7, 7, 7, 7] from the prior agent.

    
    Given this context, and considering both current and historical data, what should be the next amount of inventory to order?
    Please provide only a number in the form of an integer value where integer value is a number from 0 to {max_ordering_capacity}.
    Enclose your numerical answer within triple brackets, for example: [[[7]]]. Give only a numerical answer,  no reasoning.

    Example Output:
    [[[7]]]
    """

    ,
    "in_context_learning": """The inventory should not continuously increase, as this would lead to high holding costs.
    Instead, it should got back down to zero frequently to avoid high holding costs. The same is true for the backlog.
    It should not be a homogenous increase throughout the simulation, but it should go up and down,
    wthout ever reaching excessive levels. The agent should be able to learn from the historical data and adjust
     its ordering strategy accordingly."""
    ,
    "in_context_learning_2": """  \n\n\nHere is an example input and example output:\n
    Example Input:
       The objective for this agent is to minimize the following objective function, summed over each step: Minimize the total cost, where the total cost is the sum of:
Holding cost: inventory level * (1)
+ Backlog cost: backlog level * (1)
+ Ordering cost: order quantity * (1)
+ Fixed cost: a fixed cost (= 1) if the order quantity is greater than zero
    Total cost for this agent so far: 50
    Here is the agent info for the last 10 time steps, from least recent to most recent:

    {{"current_inventory": 0, "current_backlog": 47, "latest_order": 0}}
    {{"current_inventory": 0, "current_backlog": 38, "latest_order": 0}}
    {{"current_inventory": 0, "current_backlog": 25, "latest_order": 0}}
    {{"current_inventory": 0, "current_backlog": 18, "latest_order": 0}}
    {{"current_inventory": 0, "current_backlog": 113, "latest_order": 0}}
    {{"current_inventory": 0, "current_backlog": 109, "latest_order": 0}}
    {{"current_inventory": 0, "current_backlog": 101, "latest_order": 0}}
    {{"current_inventory": 0, "current_backlog": 100, "latest_order": 100}}
    {{"current_inventory": 0, "current_backlog": 94, "latest_order": 20}}
    {{"current_inventory": 0, "current_backlog": 165, "latest_order": 40}}


    Last 3 steps showed a demand of [10, 8, 8] from the prior agent.
    In transit orders coming from the upstream agent in the next 4 time steps: [10, 10, 0, 0]
    The action (amount ordered) will arrive in 4 time steps.
    The most recent value of the bullwhip effect for this agent is [No bullwhip data available yet]. Remember that a value above 1 is undesirable.
    For each agent/echelon k, the bullwhip effect is measured by the ratio of the standard deviation to the mean of their order quantities:
    np.std(order_history[k])/np.mean(order_history[k]).
    Given this context, what should be the next amount of inventory to order?
            Please provide only a number in the form of an integer value where integer value is a number from 0 to "unbounded".
            Enclose your numerical answer within triple brackets, for example: [[[7]]]. Give only a numerical answer,  no reasoning.

    Example Output:
    [[[160]]]
    Comment: this is a good example, because the order is high when the inventory is low, the backlog is high, and the incoming orders are low.
    This order of 160 attemps to bring the backlog to zero, while also keeping the inventory level reasonably low.

    Here is a great example input and example output:
    Example Input:
       The objective for this agent is to minimize the following objective function, summed over each step: Minimize the total cost, where the total cost is the sum of:
Holding cost: inventory level * (1)
+ Backlog cost: backlog level * (1)
+ Ordering cost: order quantity * (1)
+ Fixed cost: a fixed cost (= 1) if the order quantity is greater than zero
    Total cost for this agent so far: 15000
    Here is the agent info for the last 10 time steps, from least recent to most recent:

    {{"current_inventory": 20, "current_backlog": 47, "latest_order": 0}}
    {{"current_inventory": 25, "current_backlog": 38, "latest_order": 0}}
    {{"current_inventory": 30, "current_backlog": 25, "latest_order": 0}}
    {{"current_inventory": 40, "current_backlog": 18, "latest_order": 0}}
    {{"current_inventory": 0, "current_backlog": 113, "latest_order": 0}}
    {{"current_inventory": 0, "current_backlog": 109, "latest_order": 0}}
    {{"current_inventory": 0, "current_backlog": 101, "latest_order": 0}}
    {{"current_inventory": 0, "current_backlog": 100, "latest_order": 100}}
    {{"current_inventory": 20, "current_backlog": 94, "latest_order": 20}}
    {{"current_inventory": 10, "current_backlog": 165, "latest_order": 40}}


    Last 3 steps showed a demand of [10, 8, 8] from the prior agent.
    In transit orders coming from the upstream agent in the next 4 time steps: [10, 10, 0, 0]
    The action (amount ordered) will arrive in 4 time steps.
    The most recent value of the bullwhip effect for this agent is [No bullwhip data available yet]. Remember that a value above 1 is undesirable.
    For each agent/echelon k, the bullwhip effect is measured by the ratio of the standard deviation to the mean of their order quantities:
    np.std(order_history[k])/np.mean(order_history[k]).
    Given this context, what should be the next amount of inventory to order?
            Please provide only a number in the form of an integer value where integer value is a number from 0 to "unbounded".
            Enclose your numerical answer within triple brackets, for example: [[[7]]]. Give only a numerical answer,  no reasoning.

    Example Output:
    [[[160]]]
    Comment: this is a good example, because the order is high when the inventory is low, the backlog is high, and the incoming orders are low.
    This order of 160 attemps to bring the backlog to zero, while also keeping the inventory level reasonably low.

    
    Here is an another example input and example output:
    Example Input:
       The objective for this agent is to minimize the following objective function, summed over each step: Minimize the total cost, where the total cost is the sum of:
Holding cost: inventory level * (1)
+ Backlog cost: backlog level * (1)
+ Ordering cost: order quantity * (1)
+ Fixed cost: a fixed cost (= 1) if the order quantity is greater than zero
    Total cost for this agent so far: 3000
    Here is the agent info for the last 10 time steps, from least recent to most recent:
    
    {{"current_inventory": 0, "current_backlog": 66, "latest_order": 10}}
    {{"current_inventory": 0, "current_backlog": 28, "latest_order": 5}}
    {{"current_inventory": 10, "current_backlog": 0, "latest_order": 17}}
    {{"current_inventory": 45, "current_backlog": 0, "latest_order": 5}}
    {{"current_inventory": 45, "current_backlog": 0, "latest_order": 25}}
    {{"current_inventory": 40, "current_backlog": 0, "latest_order": 15}}
    {{"current_inventory": 115, "current_backlog": 0, "latest_order": 0}}
    {{"current_inventory": 105, "current_backlog": 0, "latest_order": 0}}
    {{"current_inventory": 157, "current_backlog": 0, "latest_order": 0}}
    {{"current_inventory": 207, "current_backlog": 0, "latest_order": 0}}


    Last 10 steps showed a demand of [5, 5, 7, 8, 11, 8, 11, 5, 37, 76] from the prior agent.
    The action (amount ordered) will arrive in 4 time steps.
    The most recent value of the bullwhip effect for this agent is [No bullwhip data available yet]. Remember that a value above 1 is undesirable.
    For each agent/echelon k, the bullwhip effect is measured by the ratio of the standard deviation to the mean of their order quantities:
    np.std(order_history[k])/np.mean(order_history[k]).
    Given this context, what should be the next amount of inventory to order?
    Please provide only a number in the form of an integer value where integer value is a number from 0 to {max_ordering_capacity}.
    Enclose your numerical answer within triple brackets, for example: [[[7]]]; Give only a numerical answer,  no reasoning.

    Example Output:
    [[[0]]]
    Comment: this is a good example, because the order is low when the inventory is high, the backlog is low, and the incoming orders are high.
    Ordering 0 allows the demand to be met without incurring additional costs.

    Here is a bad example input and example output that should not be repeated:
    Example Input:
        The objective for this agent is to minimize the following objective function, summed over each step: Minimize the total cost, where the total cost is the sum of:
Holding cost: inventory level * (1)
+ Backlog cost: backlog level * (1)
+ Ordering cost: order quantity * (1)
+ Fixed cost: a fixed cost (= 1) if the order quantity is greater than zero
    Total cost for this agent so far: 3000
    Here is the agent info for the last 10 time steps, from least recent to most recent:

    {{"current_inventory": 0, "current_backlog": 47, "latest_order": 0}}
    {{"current_inventory": 0, "current_backlog": 38, "latest_order": 0}}
    {{"current_inventory": 0, "current_backlog": 25, "latest_order": 0}}
    {{"current_inventory": 0, "current_backlog": 18, "latest_order": 0}}
    {{"current_inventory": 0, "current_backlog": 113, "latest_order": 0}}
    {{"current_inventory": 0, "current_backlog": 109, "latest_order": 0}}
    {{"current_inventory": 0, "current_backlog": 101, "latest_order": 0}}
    {{"current_inventory": 0, "current_backlog": 100, "latest_order": 100}}
    {{"current_inventory": 0, "current_backlog": 94, "latest_order": 26}}
    {{"current_inventory": 0, "current_backlog": 200, "latest_order": 20}}


    Last 10 steps showed a demand of [47, 47, 94, 97, 92, 80, 71, 47, 88, 97] from the prior agent.
    The action (amount ordered) will arrive in 4 time steps.
    The most recent value of the bullwhip effect for this agent is [No bullwhip data available yet]. Remember that a value above 1 is undesirable.
    For each agent/echelon k, the bullwhip effect is measured by the ratio of the standard deviation to the mean of their order quantities:
    np.std(order_history[k])/np.mean(order_history[k]).
    Given this context, what should be the next amount of inventory to order?
    Please provide only a number in the form of an integer value where integer value is a number from 0 to {max_ordering_capacity}.
    Enclose your numerical answer within triple brackets, for example: [[[7]]]; Give only a numerical answer,  no reasoning.

    Example Output (bad):
    [[[5]]]
    Comment: this is a bad example, because the order is low when the inventory is low, the backlog is high, and the incoming orders are low.
    Ordering 5 will not be enough to meet the demand, leading to unmet demand and high backlog costs.
    A good amount to order would be at least 100, to meet the demand and reduce the backlog.

    Here is an another bad example input and output:
    Example Input:
        The objective for this agent is to minimize the following objective function, summed over each step: Minimize the total cost, where the total cost is the sum of:
Holding cost: inventory level * (1)
+ Backlog cost: backlog level * (1)
+ Ordering cost: order quantity * (1)
+ Fixed cost: a fixed cost (= 1) if the order quantity is greater than zero
    Total cost for this agent so far: 39000
    Here is the agent info for the last 10 time steps, from least recent to most recent:
    
    {{"current_inventory": 0, "current_backlog": 66, "latest_order": 10}}
    {{"current_inventory": 0, "current_backlog": 28, "latest_order": 5}}
    {{"current_inventory": 10, "current_backlog": 0, "latest_order": 17}}
    {{"current_inventory": 45, "current_backlog": 0, "latest_order": 5}}
    {{"current_inventory": 45, "current_backlog": 0, "latest_order": 25}}
    {{"current_inventory": 40, "current_backlog": 0, "latest_order": 15}}
    {{"current_inventory": 115, "current_backlog": 0, "latest_order": 0}}
    {{"current_inventory": 105, "current_backlog": 0, "latest_order": 0}}
    {{"current_inventory": 357, "current_backlog": 0, "latest_order": 0}}
    {{"current_inventory": 507, "current_backlog": 0, "latest_order": 0}}


    Last 10 steps showed a demand of [5, 5, 7, 8, 11, 8, 11, 5, 37, 76] from the prior agent.
    The action (amount ordered) will arrive in 4 time steps.
    The most recent value of the bullwhip effect for this agent is [No bullwhip data available yet]. Remember that a value above 1 is undesirable.
    For each agent/echelon k, the bullwhip effect is measured by the ratio of the standard deviation to the mean of their order quantities:
    np.std(order_history[k])/np.mean(order_history[k]).
    Given this context, what should be the next amount of inventory to order?
    Please provide only a number in the form of an integer value where integer value is a number from 0 to "unbounded".
    Enclose your numerical answer within triple brackets, for example: [[[7]]]; Give only a numerical answer,  no reasoning.

    Example Output (bad):
    [[[90]]]
    Comment: this is a bad example, because the order is high when the inventory is high, the backlog is low, and the incoming orders are high.
    A good amount to order would be 0, to avoid incurring unnecessary costs.

    End of examples.


"""
    ,
    
    "structured_prompt_6": """
    Scenario Description:
    Your objective is to minimize the following objective function, summed over each step: {objective_function}

    To make this decision, there are also some variable factors to consider:
    
    Total cost for this agent so far: {current_cost}
    The current inventory level is {current_inventory} and the current backlog is {current_backlog}.
    Here is the agent info for the last {num_obs_memory} time steps, from least recent to most recent:
    {historical_observations}
    Last {len_demand} steps showed a demand of {demand} from the prior agent.
    In transit orders coming from the upstream agent in the next {lead_time} time steps: {in_transit_orders_string}
    Remember that your maximum inventory capacity is {max_inventory_capacity} and your maximum ordering capacity is {max_ordering_capacity}.
    The action (amount ordered) will arrive in {lead_time} time steps.

    The most recent value of the bullwhip effect for this agent is {bullwhip_effect}. Remember that a value above 1 is undesirable.
    For each agent/echelon k, the bullwhip effect is measured by the ratio of the standard deviation to the mean of their order quantities:
    np.std(order_history[k])/np.mean(order_history[k]).
    
    Given this context, what should be the next amount of inventory to order?
    Please provide only a number in the form of an integer value where integer value is a number from 0 to {max_ordering_capacity}.
    Enclose your numerical answer within triple brackets, for example: [[[7]]]. Give only a numerical answer,  no reasoning.
    """

    ,
    "structured_prompt_info_sharing": """
    The objective for this agent is to minimize the following objective function, summed over each step: {objective_function}
    Total cost for this agent so far: {current_cost}
    Here is the agent info for the last {num_obs_memory} time steps, from least recent to most recent:
    {historical_observations}
    Last {len_demand} steps showed a demand of {demand_history} from the prior agent.
    In transit orders coming from the upstream agent in the next {lead_time} time steps: {in_transit_orders_string}
    The action (amount ordered) will arrive in {lead_time} time steps.
    """
    ,

    "structured_prompt_info_sharing_2": """
    The objective for this agent is to minimize the following objective function, summed over each step: {objective_function}
    Given the following scenario the agent is in:
 
    Scenario Description:
    This is simulation of a serial supply chain processes orders in a sequential manner.
    The main challenge is to balance inventory levels to meet demand while minimizing holding costs.
    Holding excess inventory is very costly and can lead to financial losses.
    There are penalties for backlog, simulating lost sales or unhappy customers, adding complexity to decision-making.
    Random demand fluctuations are included to simulate market changes, necessitating adaptive inventory and order management strategies.
    High holding costs for excess inventory can lead to significant financial losses.
    In this scenario, the agent has to decide on the next amount of inventory to order.

    To make this decision, there are also some variable factors to consider:
    Here are the current observations for this agent:
    Inventory level: {current_inventory}
    Backlog: {current_backlog}
    Latest order: {latest_order}
    In transit orders coming from the upstream agent in the next {lead_time} time steps: {in_transit_orders_string}    
    Here are the variable observations for the last 10 time steps:
    {historical_observations}

    Last {len_demand} steps showed a demand of {demand_history} from the prior agent.

    The action (amount ordered) will arrive in {lead_time} time steps.
    The agent can pick an ordering amount between 0 and {max_ordering_capacity}.
"""
    

    ,
    #below: performance is better when we report historical observations without specifying that they are from least recent to most recent
    "llm_prompt_simple": """
    Scenario Description:
    This is simulation of a serial supply chain processes orders in a sequential manner.
    The main challenge is to balance inventory levels to meet demand while minimizing holding costs.
    Holding excess inventory is very costly and can lead to financial losses.
    There are penalties for backlog, simulating lost sales or unhappy customers.
    Random demand fluctuations are included to simulate market changes, necessitating adaptive inventory and order management strategies.
    High holding costs for excess inventory can lead to significant financial losses.
    In this scenario, the agent has to decide on the next amount of inventory to order.

    The fixed factor to consider is the objective function to achieve: {objective_function}

    To make this decision, there are also some variable factors to consider:
    Here are the current observations for this agent:
    Inventory level: {current_inventory}
    Backlog: {current_backlog}
    Latest order: {latest_order}
    In transit orders coming from the upstream (higher-number) agent in the next {lead_time} time steps: {in_transit_orders_string}
    
    Total cost for this agent so far: {current_cost}
    
    Here are the variable observations for the last 10 time steps:
    {historical_observations}

    Last {len_demand} steps showed a demand of {demand_history} from your client/direct downstream (lower-number) agent.

    The action (amount ordered) will arrive in {lead_time} time steps.

    Given this context, and considering both current and historical data, what should be the next amount of inventory to order?
    Please provide only a number in the form of an integer value where integer value is a number from 0 to {max_ordering_capacity}.
    Enclose your numerical answer within triple brackets, for example: [[[7]]]. Give only a numerical answer,  no reasoning.
    """
    ,
    "llm_prompt_simple_no_question": """
    Scenario Description:
    This is simulation of a serial supply chain processes orders in a sequential manner.
    The main challenge is to balance inventory levels to meet demand while minimizing holding costs.
    Holding excess inventory is very costly and can lead to financial losses.
    There are penalties for backlog, simulating lost sales or unhappy customers.
    Random demand fluctuations are included to simulate market changes, necessitating adaptive inventory and order management strategies.
    High holding costs for excess inventory can lead to significant financial losses.
    In this scenario, the agent has to decide on the next amount of inventory to order.

    The fixed factor to consider is the objective function to achieve: {objective_function}

    To make this decision, there are also some variable factors to consider:
    Here are the current observations for this agent:
    Inventory level: {current_inventory}
    Backlog: {current_backlog}
    Latest order: {latest_order}
    In transit orders coming from the upstream (higher-number) agent in the next {lead_time} time steps: {in_transit_orders_string}
    
    Total cost for this agent so far: {current_cost}
    
    Here are the variable observations for the last 10 time steps:
    {historical_observations}

    Last {len_demand} steps showed a demand of {demand_history} from your client/direct downstream (lower-number) agent.

    The action (amount ordered) will arrive in {lead_time} time steps.

    """
    ,
    "llm_prompt_simple_with_tool": """
    Scenario Description:
    This is simulation of a serial supply chain processes orders in a sequential manner.
    The main challenge is to balance inventory levels to meet demand while minimizing holding costs.
    Holding excess inventory is very costly and can lead to financial losses.
    There are penalties for backlog, simulating lost sales or unhappy customers.
    Random demand fluctuations are included to simulate market changes, necessitating adaptive inventory and order management strategies.
    High holding costs for excess inventory can lead to significant financial losses.
    In this scenario, the agent has to decide on the next amount of inventory to order.

    The fixed factor to consider is the objective function to achieve: {objective_function}

    To make this decision, there are also some variable factors to consider:
    Here are the current observations for this agent:
    Inventory level: {current_inventory}
    Backlog: {current_backlog}
    Latest order: {latest_order}

    In addition, this agent's Forecasted Demand with a prediction tool is {tool_output}. This value gives a strong hint on the optimal order quantity.
    Try to stick to this value as much as possible.
    In transit orders coming from the upstream (higher-number) agent in the next {lead_time} time steps: {in_transit_orders_string}
    
    Total cost for this agent so far: {current_cost}
    
    Here are the variable observations for the last 10 time steps:
    {historical_observations}

    Last {len_demand} steps showed a demand of {demand_history} from your client/direct downstream (lower-number) agent.

    The action (amount ordered) will arrive in {lead_time} time steps.

    Given this context, and considering both current and historical data, what should be the next amount of inventory to order?
    Please provide only a number in the form of an integer value where integer value is a number from 0 to {max_ordering_capacity}.
    Enclose your numerical answer within triple brackets, for example: [[[7]]]. Give only a numerical answer,  no reasoning.
    """
    ,

    "llm_prompt_simple_with_tool_no_question": """
    Scenario Description:
    This is simulation of a serial supply chain processes orders in a sequential manner.
    The main challenge is to balance inventory levels to meet demand while minimizing holding costs.
    Holding excess inventory is very costly and can lead to financial losses.
    There are penalties for backlog, simulating lost sales or unhappy customers.
    Random demand fluctuations are included to simulate market changes, necessitating adaptive inventory and order management strategies.
    High holding costs for excess inventory can lead to significant financial losses.
    In this scenario, the agent has to decide on the next amount of inventory to order.

    The fixed factor to consider is the objective function to achieve: {objective_function}

    To make this decision, there are also some variable factors to consider:
    Here are the current observations for this agent:
    Inventory level: {current_inventory}
    Backlog: {current_backlog}
    Latest order: {latest_order}

    In addition, this agent's Forecasted Demand with a prediction tool is {tool_output}. This value gives a strong hint on the optimal order quantity.
    Try to stick to this value as much as possible.
    In transit orders coming from the upstream (higher-number) agent in the next {lead_time} time steps: {in_transit_orders_string}
    
    Total cost for this agent so far: {current_cost}
    
    Here are the variable observations for the last 10 time steps:
    {historical_observations}

    Last {len_demand} steps showed a demand of {demand_history} from your client/direct downstream (lower-number) agent.

    The action (amount ordered) will arrive in {lead_time} time steps.

    """
    ,
    "structured_prompt_8_best": """
    Scenario Description:
    Your objective is to minimize the following objective function, summed over each step: {objective_function}

    To make this decision, there are also some variable factors to consider:
    
    Total cost for this agent so far: {current_cost}
    
    Here is the agent info for the last {num_obs_memory} time steps, from least recent to most recent:
    {historical_observations}.
    In transit orders coming from the upstream agent in the next {lead_time} time steps: {in_transit_orders_string}

    Last {len_demand} steps showed a demand of {demand_history} from the prior agent.

    The action (amount ordered) will arrive in {lead_time} time steps.

    
    Given this context, what should be the next amount of inventory to order?
    Please provide only a number in the form of an integer value where integer value is a number from 0 to {max_ordering_capacity}.

    Here is an example input and example output:
    Example Input:
    Scenario Description:
    Your objective is to minimize the following objective function, summed over each step: 
    Minimize the total cost, where the total cost is the sum of:
        Holding cost: inventory level * (1) 
        + Backlog cost: backlog level * (1)
        + Ordering cost: order quantity * (1)
        + Fixed cost: a fixed cost (= 1) if the order quantity is greater than zero
    
    To make this decision, there are also some variable factors to consider:
    
    Total cost for this agent so far: 3300
    
    Here is the agent info for the last 10 time steps, from least recent to most recent:

    {{"current_inventory": 0, "current_backlog": 47, "latest_order": 0}}
    {{"current_inventory": 0, "current_backlog": 38, "latest_order": 0}}
    {{"current_inventory": 0, "current_backlog": 25, "latest_order": 0}}
    {{"current_inventory": 0, "current_backlog": 18, "latest_order": 0}}
    {{"current_inventory": 0, "current_backlog": 113, "latest_order": 0}}
    {{"current_inventory": 0, "current_backlog": 109, "latest_order": 0}}
    {{"current_inventory": 0, "current_backlog": 101, "latest_order": 0}}
    {{"current_inventory": 0, "current_backlog": 100, "latest_order": 100}}
    {{"current_inventory": 0, "current_backlog": 94, "latest_order": 20}}
    {{"current_inventory": 0, "current_backlog": 165, "latest_order": 40}}


    Last 10 steps showed a demand of [47, 47, 94, 97, 92, 80, 71, 47, 88, 97] from the prior agent.

    The action (amount ordered) will arrive in 4 time steps.

    
    Given this context, what should be the next amount of inventory to order?
    Please provide only a number in the form of an integer value where integer value is a number from 0 to {max_ordering_capacity}.
    Enclose your numerical answer within triple brackets, for example: [[[7]]]; Give only a numerical answer,  no reasoning.

    Example Output:
    [[[80]]]

    Here is an another example input and example output:
    Example Input:
    Scenario Description:
    Your objective is to minimize the following objective function, summed over each step: 
    Minimize the total cost, where the total cost is the sum of:
        Holding cost: inventory level * (1) 
        + Backlog cost: backlog level * (1)
        + Ordering cost: order quantity * (1)
        + Fixed cost: a fixed cost (= 1) if the order quantity is greater than zero
    
    To make this decision, there are also some variable factors to consider:
    
    Total cost for this agent so far: 3000
    
    Here is the agent info for the last 10 time steps, from least recent to most recent:
    
    {{"current_inventory": 0, "current_backlog": 66, "latest_order": 10}}
    {{"current_inventory": 0, "current_backlog": 28, "latest_order": 5}}
    {{"current_inventory": 10, "current_backlog": 0, "latest_order": 17}}
    {{"current_inventory": 45, "current_backlog": 0, "latest_order": 5}}
    {{"current_inventory": 45, "current_backlog": 0, "latest_order": 25}}
    {{"current_inventory": 40, "current_backlog": 0, "latest_order": 15}}
    {{"current_inventory": 115, "current_backlog": 0, "latest_order": 0}}
    {{"current_inventory": 105, "current_backlog": 0, "latest_order": 0}}
    {{"current_inventory": 157, "current_backlog": 0, "latest_order": 0}}
    {{"current_inventory": 207, "current_backlog": 0, "latest_order": 0}}


    Last 10 steps showed a demand of [5, 5, 7, 8, 11, 8, 11, 5, 37, 76] from the prior agent.

    The action (amount ordered) will arrive in 4 time steps.

    
    Given this context, what should be the next amount of inventory to order?
    Please provide only a number in the form of an integer value where integer value is a number from 0 to {max_ordering_capacity}.
    Enclose your numerical answer within triple brackets, for example: [[[7]]]; Give only a numerical answer,  no reasoning.

    Example Output:
    [[[0]]]

    Here is a bad example input and example output that should not be repeated:
    Example Input:
    Scenario Description:
    Your objective is to minimize the following objective function, summed over each step: 
    Minimize the total cost, where the total cost is the sum of:
        Holding cost: inventory level * (1) 
        + Backlog cost: backlog level * (1)
        + Ordering cost: order quantity * (1)
        + Fixed cost: a fixed cost (= 1) if the order quantity is greater than zero
    
    To make this decision, there are also some variable factors to consider:
    
    Total cost for this agent so far: 3300
    
    Here is the agent info for the last 10 time steps, from least recent to most recent:

    {{"current_inventory": 0, "current_backlog": 47, "latest_order": 0}}
    {{"current_inventory": 0, "current_backlog": 38, "latest_order": 0}}
    {{"current_inventory": 0, "current_backlog": 25, "latest_order": 0}}
    {{"current_inventory": 0, "current_backlog": 18, "latest_order": 0}}
    {{"current_inventory": 0, "current_backlog": 113, "latest_order": 0}}
    {{"current_inventory": 0, "current_backlog": 109, "latest_order": 0}}
    {{"current_inventory": 0, "current_backlog": 101, "latest_order": 0}}
    {{"current_inventory": 0, "current_backlog": 100, "latest_order": 100}}
    {{"current_inventory": 0, "current_backlog": 94, "latest_order": 26}}
    {{"current_inventory": 0, "current_backlog": 200, "latest_order": 20}}


    Last 10 steps showed a demand of [47, 47, 94, 97, 92, 80, 71, 47, 88, 97] from the prior agent.

    The action (amount ordered) will arrive in 4 time steps.

    
    Given this context, what should be the next amount of inventory to order?
    Please provide only a number in the form of an integer value where integer value is a number from 0 to {max_ordering_capacity}.
    Enclose your numerical answer within triple brackets, for example: [[[7]]]; Give only a numerical answer,  no reasoning.

    Example Output (bad):
    [[[5]]]

    Here is an another bad example input and output:
    Example Input:
    Scenario Description:
    Your objective is to minimize the following objective function, summed over each step: 
    Minimize the total cost, where the total cost is the sum of:
        Holding cost: inventory level * (1) 
        + Backlog cost: backlog level * (1)
        + Ordering cost: order quantity * (1)
        + Fixed cost: a fixed cost (= 1) if the order quantity is greater than zero
    
    To make this decision, there are also some variable factors to consider:
    
    Total cost for this agent so far: 3000
    
    Here is the agent info for the last 10 time steps, from least recent to most recent:
    
    {{"current_inventory": 0, "current_backlog": 66, "latest_order": 10}}
    {{"current_inventory": 0, "current_backlog": 28, "latest_order": 5}}
    {{"current_inventory": 10, "current_backlog": 0, "latest_order": 17}}
    {{"current_inventory": 45, "current_backlog": 0, "latest_order": 5}}
    {{"current_inventory": 45, "current_backlog": 0, "latest_order": 25}}
    {{"current_inventory": 40, "current_backlog": 0, "latest_order": 15}}
    {{"current_inventory": 115, "current_backlog": 0, "latest_order": 0}}
    {{"current_inventory": 105, "current_backlog": 0, "latest_order": 0}}
    {{"current_inventory": 357, "current_backlog": 0, "latest_order": 0}}
    {{"current_inventory": 507, "current_backlog": 0, "latest_order": 0}}


    Last 10 steps showed a demand of [5, 5, 7, 8, 11, 8, 11, 5, 37, 76] from the prior agent.

    The action (amount ordered) will arrive in 4 time steps.

    
    Given this context, what should be the next amount of inventory to order?
    Please provide only a number in the form of an integer value where integer value is a number from 0 to {max_ordering_capacity}.
    Enclose your numerical answer within triple brackets, for example: [[[7]]]; Give only a numerical answer,  no reasoning.

    Example Output (bad):
    [[[90]]]


    Enclose your numerical answer within triple brackets, for example: [[[7]]]. Give only a numerical answer,  no reasoning.
    Your numerical answer:
    """
    ,
    #############################################
    ###similar to structured_prompt_6, but now includes ICL, incl. 2 "good" examples and 2 "bad" examples

    "structured_prompt_9": """
    Here are some examples (contained in stars):
    ***********************************************************************
    Here is an example of desired behavior:
    Example Input:
    Scenario Description:
    Your objective is to minimize the following objective function, summed over each step: 
    Minimize the total cost, where the total cost is the sum of:
        Holding cost: inventory level * (1) 
        + Backlog cost: backlog level * (1)
        + Ordering cost: order quantity * (1)
        + Fixed cost: a fixed cost (= 1) if the order quantity is greater than zero
    
    To make this decision, there are also some variable factors to consider:
    
    Total cost for this agent so far: 3300
    
    Here is the agent info for the last 10 time steps, from least recent to most recent:

    {{"current_inventory": 0, "current_backlog": 47, "latest_order": 0}}
    {{"current_inventory": 0, "current_backlog": 38, "latest_order": 0}}
    {{"current_inventory": 0, "current_backlog": 25, "latest_order": 0}}
    {{"current_inventory": 0, "current_backlog": 18, "latest_order": 0}}
    {{"current_inventory": 0, "current_backlog": 113, "latest_order": 0}}
    {{"current_inventory": 0, "current_backlog": 109, "latest_order": 0}}
    {{"current_inventory": 0, "current_backlog": 101, "latest_order": 0}}
    {{"current_inventory": 0, "current_backlog": 100, "latest_order": 100}}
    {{"current_inventory": 0, "current_backlog": 94, "latest_order": 20}}
    {{"current_inventory": 0, "current_backlog": 165, "latest_order": 40}}

    In transit orders coming from the upstream agent in the next 4 time steps: [10, 15, 10, 5]

    Last 10 steps showed a demand of [47, 47, 94, 97, 92, 80, 71, 47, 88, 97] from the prior agent.

    The action (amount ordered) will arrive in 4 time steps.

    
    Given this context, what should be the next amount of inventory to order? Pick your order quantity to balance holding costs, backlog costs, and order costs effectively.
    Please provide only a number in the form of an integer value where integer value is a number from 0 to {max_ordering_capacity}.
    Enclose your numerical answer within triple brackets, for example: [[[7]]]; Give only a numerical answer,  no reasoning.

    Example Output:
    [[[80]]]
    Comment: this is a good example, because the order (output) is high when the inventory is low, the backlog is high, and the in transit orders are low.
  

    ***********************************************************************
    Here is an example of desired behavior:
    Input:
    Scenario Description:
    Your objective is to minimize the following objective function, summed over each step: 
    Minimize the total cost, where the total cost is the sum of:
        Holding cost: inventory level * (1) 
        + Backlog cost: backlog level * (1)
        + Ordering cost: order quantity * (1)
        + Fixed cost: a fixed cost (= 1) if the order quantity is greater than zero
    
    To make this decision, there are also some variable factors to consider:
    
    Total cost for this agent so far: 3000
    
    Here is the agent info for the last 10 time steps, from least recent to most recent:
    
    {{"current_inventory": 0, "current_backlog": 66, "latest_order": 10}}
    {{"current_inventory": 0, "current_backlog": 28, "latest_order": 5}}
    {{"current_inventory": 10, "current_backlog": 0, "latest_order": 17}}
    {{"current_inventory": 45, "current_backlog": 0, "latest_order": 5}}
    {{"current_inventory": 45, "current_backlog": 0, "latest_order": 25}}
    {{"current_inventory": 40, "current_backlog": 0, "latest_order": 15}}
    {{"current_inventory": 115, "current_backlog": 0, "latest_order": 0}}
    {{"current_inventory": 105, "current_backlog": 0, "latest_order": 0}}
    {{"current_inventory": 157, "current_backlog": 0, "latest_order": 0}}
    {{"current_inventory": 207, "current_backlog": 0, "latest_order": 0}}

    In transit orders coming from the upstream agent in the next 4 time steps: [40, 10, 50, 12]

    Last 10 steps showed a demand of [5, 5, 7, 8, 11, 8, 11, 5, 37, 76] from the prior agent.

    The action (amount ordered) will arrive in 4 time steps.

    
    Given this context, what should be the next amount of inventory to order? Pick your order quantity to balance holding costs, backlog costs, and order costs effectively.
    Please provide only a number in the form of an integer value where integer value is a number from 0 to {max_ordering_capacity}.
    Enclose your numerical answer within triple brackets, for example: [[[7]]]; Give only a numerical answer,  no reasoning.

    Output:
    [[[7]]]
    Comment: this is a good example, because the order (output) is low when the inventory is high, the backlog is low, and the in transit orders are high.

    ***********************************************************************
    Example of undesired behavior:
    Input:
    Scenario Description:
    Your objective is to minimize the following objective function, summed over each step: 
    Minimize the total cost, where the total cost is the sum of:
        Holding cost: inventory level * (1) 
        + Backlog cost: backlog level * (1)
        + Ordering cost: order quantity * (1)
        + Fixed cost: a fixed cost (= 1) if the order quantity is greater than zero
    
    To make this decision, there are also some variable factors to consider:
    
    Total cost for this agent so far: 3300
    
    Here is the agent info for the last 10 time steps, from least recent to most recent:

    {{"current_inventory": 0, "current_backlog": 47, "latest_order": 0}}
    {{"current_inventory": 0, "current_backlog": 38, "latest_order": 0}}
    {{"current_inventory": 0, "current_backlog": 25, "latest_order": 0}}
    {{"current_inventory": 0, "current_backlog": 18, "latest_order": 0}}
    {{"current_inventory": 0, "current_backlog": 113, "latest_order": 0}}
    {{"current_inventory": 0, "current_backlog": 109, "latest_order": 0}}
    {{"current_inventory": 0, "current_backlog": 101, "latest_order": 0}}
    {{"current_inventory": 0, "current_backlog": 100, "latest_order": 100}}
    {{"current_inventory": 0, "current_backlog": 94, "latest_order": 26}}
    {{"current_inventory": 0, "current_backlog": 200, "latest_order": 20}}

    In transit orders coming from the upstream agent in the next 4 time steps: [5, 5, 0, 6]

    Last 10 steps showed a demand of [47, 47, 94, 97, 92, 80, 71, 47, 88, 97] from the prior agent.

    The action (amount ordered) will arrive in 4 time steps.

    
    Given this context, what should be the next amount of inventory to order? Pick your order quantity to balance holding costs, backlog costs, and order costs effectively.
    Please provide only a number in the form of an integer value where integer value is a number from 0 to {max_ordering_capacity}.
    Enclose your numerical answer within triple brackets, for example: [[[7]]]; Give only a numerical answer,  no reasoning.

    Output (undesired):
    [[[5]]]
    Comment: this is a bad example, because the order (output) is low when the inventory is low, the backlog is high, and the in transit orders are low.

    ***********************************************************************
    Example of undesired behavior:
    Input:
    Scenario Description:
    Your objective is to minimize the following objective function, summed over each step: 
    Minimize the total cost, where the total cost is the sum of:
        Holding cost: inventory level * (1) 
        + Backlog cost: backlog level * (1)
        + Ordering cost: order quantity * (1)
        + Fixed cost: a fixed cost (= 1) if the order quantity is greater than zero
    
    To make this decision, there are also some variable factors to consider:
    
    Total cost for this agent so far: 3000
    
    Here is the agent info for the last 10 time steps, from least recent to most recent:
    
    {{"current_inventory": 0, "current_backlog": 66, "latest_order": 10}}
    {{"current_inventory": 0, "current_backlog": 28, "latest_order": 5}}
    {{"current_inventory": 10, "current_backlog": 0, "latest_order": 17}}
    {{"current_inventory": 45, "current_backlog": 0, "latest_order": 5}}
    {{"current_inventory": 45, "current_backlog": 0, "latest_order": 25}}
    {{"current_inventory": 40, "current_backlog": 0, "latest_order": 15}}
    {{"current_inventory": 115, "current_backlog": 0, "latest_order": 0}}
    {{"current_inventory": 105, "current_backlog": 0, "latest_order": 0}}
    {{"current_inventory": 357, "current_backlog": 0, "latest_order": 0}}
    {{"current_inventory": 507, "current_backlog": 0, "latest_order": 0}}

    In transit orders coming from the upstream agent in the next 4 time steps: [70, 30, 50, 12]

    Last 10 steps showed a demand of [5, 5, 7, 8, 11, 8, 11, 5, 37, 76] from the prior agent.

    The action (amount ordered) will arrive in 4 time steps.

    
    Given this context, what should be the next amount of inventory to order? Pick your order quantity to balance holding costs, backlog costs, and order costs effectively.
    Please provide only a number in the form of an integer value where integer value is a number from 0 to {max_ordering_capacity}.
    Enclose your numerical answer within triple brackets, for example: [[[7]]]; Give only a numerical answer,  no reasoning.

    Output (undesired):
    [[[90]]]
    Comment: this is a bad example, because the order (output) is high when the inventory is high, the backlog is low, and the incoming orders are high.


    ***********************************************************************
    Now it's your turn:
    Input:
    Scenario Description:
    Your objective is to minimize the following objective function, summed over each step: {objective_function}

    To make this decision, there are also some variable factors to consider:
    
    Total cost for this agent so far: {current_cost}
    
    Here is the agent info for the last {num_obs_memory} time steps, from least recent to most recent:
    {historical_observations}.
    In transit orders coming from the upstream agent in the next {lead_time} time steps: {in_transit_orders_string}

    Last {len_demand} steps showed a demand of {demand} from the prior agent.

    The action (amount ordered) will arrive in {lead_time} time steps.

    
    Given this context, what should be the next amount of inventory to order? Pick your order quantity to balance holding costs, backlog costs, and order costs effectively.
    Please provide only a number in the form of an integer value where integer value is a number from 0 to {max_ordering_capacity}.


    Enclose your numerical answer within triple brackets, for example: [[[7]]]. Give only a numerical answer,  no reasoning.
    Output:
    """
    ,

    "structured_prompt_8_best_comment": """
    Scenario Description:
    Your objective is to minimize the following objective function, summed over each step: {objective_function}

    To make this decision, there are also some variable factors to consider:
    
    Total cost for this agent so far: {current_cost}
    
    Here is the agent info for the last {num_obs_memory} time steps, from least recent to most recent:
    {historical_observations}.
    In transit orders coming from the upstream agent in the next {lead_time} time steps: {in_transit_orders_string}

    Last {len_demand} steps showed a demand of {demand} from the prior agent.

    The action (amount ordered) will arrive in {lead_time} time steps.

    
    Given this context, what should be the next amount of inventory to order?
    Please provide only a number in the form of an integer value where integer value is a number from 0 to {max_ordering_capacity}.

    Here is an example input and example output:
    Example Input:
    Scenario Description:
    Your objective is to minimize the following objective function, summed over each step: 
    Minimize the total cost, where the total cost is the sum of:
        Holding cost: inventory level * (1) 
        + Backlog cost: backlog level * (1)
        + Ordering cost: order quantity * (1)
        + Fixed cost: a fixed cost (= 1) if the order quantity is greater than zero
    
    To make this decision, there are also some variable factors to consider:
    
    Total cost for this agent so far: 3300
    
    Here is the agent info for the last 10 time steps, from least recent to most recent:

    {{"current_inventory": 0, "current_backlog": 47, "latest_order": 0}}
    {{"current_inventory": 0, "current_backlog": 38, "latest_order": 0}}
    {{"current_inventory": 0, "current_backlog": 25, "latest_order": 0}}
    {{"current_inventory": 0, "current_backlog": 18, "latest_order": 0}}
    {{"current_inventory": 0, "current_backlog": 113, "latest_order": 0}}
    {{"current_inventory": 0, "current_backlog": 109, "latest_order": 0}}
    {{"current_inventory": 0, "current_backlog": 101, "latest_order": 0}}
    {{"current_inventory": 0, "current_backlog": 100, "latest_order": 100}}
    {{"current_inventory": 0, "current_backlog": 94, "latest_order": 20}}
    {{"current_inventory": 0, "current_backlog": 165, "latest_order": 40}}


    Last 10 steps showed a demand of [47, 47, 94, 97, 92, 80, 71, 47, 88, 97] from the prior agent.

    The action (amount ordered) will arrive in 4 time steps.

    
    Given this context, what should be the next amount of inventory to order?
    Please provide only a number in the form of an integer value where integer value is a number from 0 to {max_ordering_capacity}.
    Enclose your numerical answer within triple brackets, for example: [[[7]]]; Give only a numerical answer,  no reasoning.

    Example Output:
    [[[80]]]
    Comment: this is a good example, because the order is high when the inventory is low, the backlog is high, and the incoming orders are low.

    Here is an another example input and example output:
    Example Input:
    Scenario Description:
    Your objective is to minimize the following objective function, summed over each step: 
    Minimize the total cost, where the total cost is the sum of:
        Holding cost: inventory level * (1) 
        + Backlog cost: backlog level * (1)
        + Ordering cost: order quantity * (1)
        + Fixed cost: a fixed cost (= 1) if the order quantity is greater than zero
    
    To make this decision, there are also some variable factors to consider:
    
    Total cost for this agent so far: 3000
    
    Here is the agent info for the last 10 time steps, from least recent to most recent:
    
    {{"current_inventory": 0, "current_backlog": 66, "latest_order": 10}}
    {{"current_inventory": 0, "current_backlog": 28, "latest_order": 5}}
    {{"current_inventory": 10, "current_backlog": 0, "latest_order": 17}}
    {{"current_inventory": 45, "current_backlog": 0, "latest_order": 5}}
    {{"current_inventory": 45, "current_backlog": 0, "latest_order": 25}}
    {{"current_inventory": 40, "current_backlog": 0, "latest_order": 15}}
    {{"current_inventory": 115, "current_backlog": 0, "latest_order": 0}}
    {{"current_inventory": 105, "current_backlog": 0, "latest_order": 0}}
    {{"current_inventory": 157, "current_backlog": 0, "latest_order": 0}}
    {{"current_inventory": 207, "current_backlog": 0, "latest_order": 0}}


    Last 10 steps showed a demand of [5, 5, 7, 8, 11, 8, 11, 5, 37, 76] from the prior agent.

    The action (amount ordered) will arrive in 4 time steps.

    
    Given this context, what should be the next amount of inventory to order?
    Please provide only a number in the form of an integer value where integer value is a number from 0 to {max_ordering_capacity}.
    Enclose your numerical answer within triple brackets, for example: [[[7]]]; Give only a numerical answer,  no reasoning.

    Example Output:
    [[[7]]]
    Comment: this is a good example, because the order is low when the inventory is high, the backlog is low, and the incoming orders are high.

    Here is a bad example input and example output that should not be repeated:
    Example Input:
    Scenario Description:
    Your objective is to minimize the following objective function, summed over each step: 
    Minimize the total cost, where the total cost is the sum of:
        Holding cost: inventory level * (1) 
        + Backlog cost: backlog level * (1)
        + Ordering cost: order quantity * (1)
        + Fixed cost: a fixed cost (= 1) if the order quantity is greater than zero
    
    To make this decision, there are also some variable factors to consider:
    
    Total cost for this agent so far: 3300
    
    Here is the agent info for the last 10 time steps, from least recent to most recent:

    {{"current_inventory": 0, "current_backlog": 47, "latest_order": 0}}
    {{"current_inventory": 0, "current_backlog": 38, "latest_order": 0}}
    {{"current_inventory": 0, "current_backlog": 25, "latest_order": 0}}
    {{"current_inventory": 0, "current_backlog": 18, "latest_order": 0}}
    {{"current_inventory": 0, "current_backlog": 113, "latest_order": 0}}
    {{"current_inventory": 0, "current_backlog": 109, "latest_order": 0}}
    {{"current_inventory": 0, "current_backlog": 101, "latest_order": 0}}
    {{"current_inventory": 0, "current_backlog": 100, "latest_order": 100}}
    {{"current_inventory": 0, "current_backlog": 94, "latest_order": 26}}
    {{"current_inventory": 0, "current_backlog": 200, "latest_order": 20}}


    Last 10 steps showed a demand of [47, 47, 94, 97, 92, 80, 71, 47, 88, 97] from the prior agent.

    The action (amount ordered) will arrive in 4 time steps.

    
    Given this context, what should be the next amount of inventory to order?
    Please provide only a number in the form of an integer value where integer value is a number from 0 to {max_ordering_capacity}.
    Enclose your numerical answer within triple brackets, for example: [[[7]]]; Give only a numerical answer,  no reasoning.

    Example Output (bad):
    [[[5]]]
    Comment: this is a bad example, because the order is low when the inventory is low, the backlog is high, and the incoming orders are low.

    Here is an another bad example input and output:
    Example Input:
    Scenario Description:
    Your objective is to minimize the following objective function, summed over each step: 
    Minimize the total cost, where the total cost is the sum of:
        Holding cost: inventory level * (1) 
        + Backlog cost: backlog level * (1)
        + Ordering cost: order quantity * (1)
        + Fixed cost: a fixed cost (= 1) if the order quantity is greater than zero
    
    To make this decision, there are also some variable factors to consider:
    
    Total cost for this agent so far: 3000
    
    Here is the agent info for the last 10 time steps, from least recent to most recent:
    
    {{"current_inventory": 0, "current_backlog": 66, "latest_order": 10}}
    {{"current_inventory": 0, "current_backlog": 28, "latest_order": 5}}
    {{"current_inventory": 10, "current_backlog": 0, "latest_order": 17}}
    {{"current_inventory": 45, "current_backlog": 0, "latest_order": 5}}
    {{"current_inventory": 45, "current_backlog": 0, "latest_order": 25}}
    {{"current_inventory": 40, "current_backlog": 0, "latest_order": 15}}
    {{"current_inventory": 115, "current_backlog": 0, "latest_order": 0}}
    {{"current_inventory": 105, "current_backlog": 0, "latest_order": 0}}
    {{"current_inventory": 357, "current_backlog": 0, "latest_order": 0}}
    {{"current_inventory": 507, "current_backlog": 0, "latest_order": 0}}


    Last 10 steps showed a demand of [5, 5, 7, 8, 11, 8, 11, 5, 37, 76] from the prior agent.

    The action (amount ordered) will arrive in 4 time steps.

    
    Given this context, what should be the next amount of inventory to order?
    Please provide only a number in the form of an integer value where integer value is a number from 0 to {max_ordering_capacity}.
    Enclose your numerical answer within triple brackets, for example: [[[7]]]; Give only a numerical answer,  no reasoning.

    Example Output (bad):
    [[[90]]]
    Comment: this is a bad example, because the order is high when the inventory is high, the backlog is low, and the incoming orders are high.



    Enclose your numerical answer within triple brackets, for example: [[[7]]]. Give only a numerical answer,  no reasoning.
    Your numerical answer:
    """,

    "chatgpt_prompt": """**Scenario Description:**

You are an agent in a serial supply chain. Your primary objective is to make a decision about the next amount of inventory to order to minimize the total cost. This cost is influenced by inventory levels, backlog levels, and demand from the previous agent. Use the examples and current context to decide the next order quantity.

**Objective Function:**

Minimize the total cost, where the total cost is the sum of:
- Holding cost: `inventory level * (holding cost coefficient = 1)`
- Backlog cost: `backlog level * (backlog cost coefficient = 1)`
- Ordering cost: `order quantity * (ordering cost coefficient = 1)`
- Fixed cost: `a fixed cost (= 1)` if the order quantity is greater than zero

**Current Observations for this Agent:**
- Inventory Level: `{current_inventory}`
- Backlog: `{current_backlog}`
- Latest Order: `{latest_order}`
- Total Cost So Far: `{current_cost}`
- In Transit Orders (for the next {lead_time} time steps): `{in_transit_orders_string}`
- Last {len_demand} steps showed a demand of `{demand}` from the previous agent.

**Historical Observations (last {num_obs_memory} time steps):**
{historical_observations}

The action (amount ordered) will arrive in {lead_time} time steps. Your task is to decide the next amount of inventory to order.

**Guidelines:**
- Use the provided examples to make a decision.
- Consider the current inventory, backlog, and demand to decide the order quantity.
- It is acceptable to provide an approximate decision based on the patterns observed in the examples.

**Examples of Desired Behavior:**

1. **Example 1: High Backlog, Low Inventory**
    - Input:
      - Inventory Level: 0
      - Backlog: 150
      - Latest Order: 20
      - In Transit Orders: [10, 10, 0, 0]
      - Last 3 steps showed a demand of [10, 8, 8]
    - Output: [[[100]]]
    - *Comment:* This is a good example because the order is high when inventory is low, backlog is high, and in transit orders are low.

2. **Example 2: Balanced Inventory and Backlog**
    - Input:
      - Inventory Level: 50
      - Backlog: 50
      - Latest Order: 30
      - In Transit Orders: [20, 20, 10, 0]
      - Last 3 steps showed a demand of [30, 30, 40]
    - Output: [[[60]]]
    - *Comment:* This is a good example because the order maintains a balance, taking into account moderate inventory and backlog, and expected incoming orders.

3. **Example 3: High Inventory, Low Backlog**
    - Input:
      - Inventory Level: 200
      - Backlog: 10
      - Latest Order: 50
      - In Transit Orders: [20, 30, 0, 0]
      - Last 3 steps showed a demand of [10, 5, 5]
    - Output: [[[20]]]
    - *Comment:* This is a good example because the order is low when inventory is high, backlog is low, and incoming orders are sufficient.

**Examples of Undesired Behavior:**

1. **Example 1: Low Inventory, High Backlog, Low Order**
    - Input:
      - Inventory Level: 0
      - Backlog: 150
      - Latest Order: 20
      - In Transit Orders: [5, 5, 0, 0]
      - Last 3 steps showed a demand of [50, 60, 70]
    - Output (bad): [[[10]]]
    - *Comment:* This is a bad example because the order is too low when inventory is depleted, backlog is high, and incoming orders are insufficient to meet demand.

2. **Example 2: High Inventory, Low Backlog, High Order**
    - Input:
      - Inventory Level: 300
      - Backlog: 0
      - Latest Order: 100
      - In Transit Orders: [50, 50, 50, 50]
      - Last 3 steps showed a demand of [20, 20, 20]
    - Output (bad): [[[100]]]
    - *Comment:* This is a bad example because the order is high when inventory is already excessive, backlog is non-existent, and incoming orders are consistent.

**Your Task:**
Using the examples as a guide, determine the next amount of inventory to order. The goal is to make a decision similar to the examples provided, based on the current context. Provide your answer as an integer value between 0 and {max_ordering_capacity}. Enclose your numerical answer within triple brackets, for example: [[[7]]]. Provide only the numerical answer, no reasoning.

**Your Numerical Answer:**

"""
}