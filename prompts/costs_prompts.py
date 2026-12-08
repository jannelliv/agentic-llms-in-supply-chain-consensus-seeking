# Prompts for minimizing the global costs.
# One string per line so trailing spaces stay visible. They are part of the prompts, so don't let an editor strip them.
# Without a tool, "llm_prompt_simple" already ends with the question, and LlmSimpleAgent.act() appends it once more.
# The "_no_question" variants are used with the tool and are what agents share with their neighbours.

_no_tool_body = "\n".join([
    '',
    '    Scenario Description:',
    '    This is simulation of a serial supply chain processes orders in a sequential manner.',
    '    The main challenge is to balance inventory levels to meet demand while minimizing holding costs.',
    '    Holding excess inventory is very costly and can lead to financial losses.',
    '    There are penalties for backlog, simulating lost sales or unhappy customers.',
    '    Random demand fluctuations are included to simulate market changes, necessitating adaptive inventory and order management strategies.',
    '    High holding costs for excess inventory can lead to significant financial losses.',
    '    In this scenario, the agent has to decide on the next amount of inventory to order.',
    '',
    '    The fixed factor to consider is the objective function to achieve: {objective_function}',
    '',
    '    To make this decision, there are also some variable factors to consider:',
    '    Here are the current observations for this agent:',
    '    Inventory level: {current_inventory}',
    '    Backlog: {current_backlog}',
    '    Latest order: {latest_order}',
    '    In transit orders coming from the upstream (higher-number) agent in the next {lead_time} time steps: {in_transit_orders_string}',
    "    In addition, this agent's Forecasted Demand with a prediction tool is {tool_output}",
    '    Total cost for this agent so far: {current_cost}',
    '    ',
    '    Here are the variable observations for the last 10 time steps:',
    '    {historical_observations}',
    '',
    '    Last {len_demand} steps showed a demand of {demand_history} from your client/direct downstream (lower-number) agent.',
    '',
    '    The action (amount ordered) will arrive in {lead_time} time steps.',
    '',
])

_tool_body = "\n".join([
    '',
    '    Scenario Description:',
    '    This is simulation of a serial supply chain processes orders in a sequential manner.',
    '    The main challenge is to balance inventory levels to meet demand while minimizing holding costs.',
    '    Holding excess inventory is very costly and can lead to financial losses.',
    '    There are penalties for backlog, simulating lost sales or unhappy customers.',
    '    Random demand fluctuations are included to simulate market changes, necessitating adaptive inventory and order management strategies.',
    '    High holding costs for excess inventory can lead to significant financial losses.',
    '    In this scenario, the agent has to decide on the next amount of inventory to order.',
    '',
    '    The fixed factor to consider is the objective function to achieve: {objective_function}',
    '',
    '    To make this decision, there are also some variable factors to consider:',
    '    Here are the current observations for this agent:',
    '    Inventory level: {current_inventory}',
    '    Backlog: {current_backlog}',
    '    Latest order: {latest_order}',
    '    ',
    '    Inventory level is the amount that the agent has in stock, whereas in transit orders are the orders that are on their way to the agent in the next steps.',
    '    In transit orders coming from the upstream (higher-number) agent in the next {lead_time} time steps: {in_transit_orders_string}',
    '    ',
    '    Total cost for this agent so far: {current_cost}',
    '    ',
    '    Here are the variable observations for the last 10 time steps:',
    '    {historical_observations}',
    '',
    '    Last {len_demand} steps showed a demand of {demand_history} from your client/direct downstream (lower-number) agent.',
    '',
    '    The action (amount ordered) will arrive in {lead_time} time steps.',
    '',
])

_question = "\n".join([
    '    Given this context, and considering both current and historical data, what should be the next amount of inventory to order?',
    '    Please provide only a number in the form of an integer value where integer value is a number from 0 to {max_ordering_capacity}.',
    '    Enclose your numerical answer within triple brackets, for example: [[[7]]]. Give only a numerical answer,  no reasoning.',
    '    ',
])

prompts = {
    "llm_prompt_simple": _no_tool_body + "\n" + _question,
    "llm_prompt_simple_no_question": _no_tool_body + "\n" + "    ",
    "llm_prompt_simple_with_tool_no_question": _tool_body + "\n" + "    ",
}
