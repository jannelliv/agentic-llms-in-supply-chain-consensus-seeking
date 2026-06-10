#This file contains the prompts for minimizing the bullwhip effect in the supply chain.
bw_prompts = {
    #prompt for solo/standalone agents:
    #prompt should contain info about past actions, EOQ and the bullwhip effect
    "llm_prompt_simple": """
    Scenario Description:
    You represent a company/agent in a sequential supply chain, in particular company/agent 
    number {agent_id}, starting indexing downstream and indexing from zero.
    Your objective is to minimize your local bullwhip effect and the bullwhip effect in the 
    entire sequential supply chain. 
    The bullwhip effect for each company/agent/tier/echelon is a measure of the variability
    in the orders placed by each agent in the supply chain.
    The formula for the company's/agent's local bullwhip effect is the ratio of the standard deviation to the mean 
    of the order quantities:
    np.std(order_history)/np.mean(order_history).
    The higher the value of this ratio, the higher the bullwhip effect (undersirable).
    To minimize the bullwhip effect, you should minimize the numerator and maximize the denominator.
    Here are the values of the order history so far: {action_history}. 
    The global bullwhip effect in the supply chain is the product of the bullwhip 
    effects of each company/agent in the sequential supply chain.

    The demand history (last {len_demand} steps) from this agent's downstream (lower-number) neighbor/client is {demand_history}.

    Some other information about this agent to consider:	
    The current inventory level for this agent/company is {current_inventory} and the current backlog is {current_backlog}.
    Here is the agent info for the last {num_obs_memory} time steps, from least recent to most recent:
    {historical_observations}
    In transit orders coming from the upstream (higher-number) agent in the next {lead_time} time steps: {in_transit_orders_string}
    Remember that your maximum ordering capacity is {max_ordering_capacity}.
    Your action (i.e. amount ordered) will arrive in {lead_time} time steps.
    
    Given this context, what should be the next amount of inventory to order?
    Please provide only a number in the form of an integer value where integer value is a number from 0 to {max_ordering_capacity}.
    Enclose your numerical answer within triple brackets, for example: [[[7]]]. Give only a numerical answer,  no reasoning.
    """,

    #prompt to be used before the tool is invoked
    #The following string is concatenated to the "tool" string and to the final "question" string
    #The prompt below is used whenever we need the information used to make the solo agent (tentative) decision,
    #and we don't want to include the question in the prompt because we need to concatenate
    #the tool string to the original prompt string.
    "llm_prompt_simple_no_question": """
    Scenario Description:
    You represent a company/agent in a sequential supply chain, in particular company/agent 
    number {agent_id}, starting indexing downstream and indexing from zero.
    Your objective is to minimize your local bullwhip effect and the bullwhip effect in the 
    entire sequential supply chain. 
    The bullwhip effect for each company/agent/tier/echelon is a measure of the variability
    in the orders placed by each agent in the supply chain.
    The formula for the company's/agent's local bullwhip effect is the ratio of the standard deviation to the mean 
    of the order quantities:
    np.std(order_history)/np.mean(order_history).
    The higher the value of this ratio, the higher the bullwhip effect (undersirable).
    To minimize the bullwhip effect, you should minimize the numerator and maximize the denominator.
    Here are the values of the order history so far: {action_history}. 
    The global bullwhip effect in the supply chain is the product of the bullwhip 
    effects of each company/agent in the sequential supply chain.

    The demand history (last {len_demand} steps) from this agent's downstream (lower-number) neighbor/client is {demand_history}.

    Some other information about this agent to consider:	
    The current inventory level for this agent/company is {current_inventory} and the current backlog is {current_backlog}.
    Here is the agent info for the last {num_obs_memory} time steps, from least recent to most recent:
    {historical_observations}
    In transit orders coming from the upstream (higher-number) agent in the next {lead_time} time steps: {in_transit_orders_string}
    Remember that your maximum ordering capacity is {max_ordering_capacity}.
    Your action (i.e. amount ordered) will arrive in {lead_time} time steps.
    """
    ,
    "llm_prompt_simple_with_tool": """
    Scenario Description:
    You represent a company/agent in a sequential supply chain, in particular company/agent 
    number {agent_id}, starting indexing downstream and indexing from zero.
    Your objective is to minimize your local bullwhip effect and the bullwhip effect in the 
    entire sequential supply chain. 
    The bullwhip effect for each company/agent/tier/echelon is a measure of the variability
    in the orders placed by each agent in the supply chain.
    The formula for the company's/agent's local bullwhip effect is the ratio of the standard deviation to the mean 
    of the order quantities:
    np.std(order_history)/np.mean(order_history).
    The higher the value of this ratio, the higher the bullwhip effect (undersirable).
    To minimize the bullwhip effect, you should minimize the numerator and maximize the denominator.
    Here are the values of the order history so far: {action_history}. 
    The global bullwhip effect in the supply chain is the product of the bullwhip 
    effects of each company/agent in the sequential supply chain.

    In addition, this agent's Economic Order Quantity (EOQ) is {tool_output}. This value gives a strong hint on the optimal order quantity.
    Try to stick to this value as much as possible.
    The demand history (last {len_demand} steps) from this agent's downstream (lower-number) neighbor/client is {demand_history}.

    Some other information about this agent to consider:	
    The current inventory level for this agent/company is {current_inventory} and the current backlog is {current_backlog}.
    Here is the agent info for the last {num_obs_memory} time steps, from least recent to most recent:
    {historical_observations}
    In transit orders coming from the upstream (higher-number) agent in the next {lead_time} time steps: {in_transit_orders_string}
    Remember that your maximum ordering capacity is {max_ordering_capacity}.
    Your action (i.e. amount ordered) will arrive in {lead_time} time steps.
    
    Given this context, what should be the next amount of inventory to order?
    Please provide only a number in the form of an integer value where integer value is a number from 0 to {max_ordering_capacity}.
    Enclose your numerical answer within triple brackets, for example: [[[7]]]. Give only a numerical answer,  no reasoning.
    """,

    #prompt to be used before the tool is invoked
    #The following string is concatenated to the "tool" string and to the final "question" string
    #The prompt below is used whenever we need the information used to make the solo agent (tentative) decision,
    #and we don't want to include the question in the prompt because we need to concatenate
    #the tool string to the original prompt string.
    "llm_prompt_simple_with_tool_no_question": """
    Scenario Description:
    You represent a company/agent in a sequential supply chain, in particular company/agent 
    number {agent_id}, starting indexing downstream (lower-number) and indexing from zero.
    Your objective is to minimize your local bullwhip effect and the bullwhip effect in the 
    entire sequential supply chain. 
    The bullwhip effect for each company/agent/tier/echelon is a measure of the variability
    in the orders placed by each agent in the supply chain.
    The formula for the company's/agent's local bullwhip effect is the ratio of the standard deviation to the mean 
    of the order quantities:
    np.std(order_history)/np.mean(order_history).
    The higher the value of this ratio, the higher the bullwhip effect (undersirable).
    To minimize the bullwhip effect, you should minimize the numerator and maximize the denominator.
    Here are the values of the order history so far: {action_history}. 
    The global bullwhip effect in the supply chain is the product of the bullwhip 
    effects of each company/agent in the sequential supply chain.

    In addition, this agent's Economic Order Quantity (EOQ) is {tool_output}. This value gives a strong hint on the optimal order quantity.
    Try to stick to this value as much as possible.
    The demand history (last {len_demand} steps) from this agent's downstream (lower-number) neighbor/client is {demand_history}.

    Some other information about this agent to consider:	
    The current inventory level for this agent/company is {current_inventory} and the current backlog is {current_backlog}.
    Here is the agent info for the last {num_obs_memory} time steps, from least recent to most recent:
    {historical_observations}
    In transit orders coming from the upstream (higher-number) agent in the next {lead_time} time steps: {in_transit_orders_string}
    Remember that your maximum ordering capacity is {max_ordering_capacity}.
    Your action (i.e. amount ordered) will arrive in {lead_time} time steps.
    """
}