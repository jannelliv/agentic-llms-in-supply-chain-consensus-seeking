import argparse


def get_config():
    """Command-line options for train_env.py."""
    parser = argparse.ArgumentParser(description='LLM-based consensus-seeking in a serial supply chain', formatter_class=argparse.RawDescriptionHelpFormatter)

    parser.add_argument("--algorithm_name", type=str,
                        default='heuristic', choices=["heuristic", "heuristic_ss", "heuristic_chen", "llm", "communication"],
                        help="heuristic = tool output used directly as the order (hard baseline); heuristic_ss = (S,s) policy (soft baseline); "
                             "heuristic_chen = Chen et al. (2000) benchmark; llm = standalone LLM agents; communication = communicating LLM agents "
                             "(negotiation by default, information sharing with --info_sharing)")
    parser.add_argument('--scenario_name', type=str,
                        default='Inventory Management', help="Which scenario to run on")
    parser.add_argument('--num_agents', type=int,
                        default=3, help="number of players")
    parser.add_argument("--experiment_name", type=str,
                        default="check", help="an identifier to distinguish different experiment.")
    parser.add_argument("--seed", type=int,
                        default=0, help="Only used to label the seed_results.txt line. It does not affect the run.")
    parser.add_argument('--bullwhip', action='store_true', default=False,
                        help='Optimize for bullwhip effect reduction; if not set, optimizes for global costs')
    parser.add_argument('--use_tool', action='store_true', default=False,
                        help='Enable tool usage for LLM agents')
    parser.add_argument('--info_sharing', action='store_true', default=False,
                        help='With --algorithm_name communication: agents only share information and then decide. '
                             'Without it, agents negotiate.')
    parser.add_argument('--num_iter', type=int, default=3,
                        help='Negotiation loops per agent pair: N-1 LLM exchanges after the information sharing. Must be >= 2.')
    parser.add_argument('--model_name', type=str, default='gemini-2.5-flash',
                        help='Gemini model name. The model must allow disabling thinking (see README).')
    parser.add_argument('--fix_forecast_tool', action='store_true', default=False,
                        help='Forecasting tool fits a line to the last 30 demand values and extrapolates one step, '
                             'as described in the paper. Without it, the regression is fit on one sample and returns '
                             'the last observed demand.')
    parser.add_argument('--fix_tentative_decisions', action='store_true', default=False,
                        help='Pass the real tentative decisions to both pair conversations and the final prompts. '
                             'Without it, all but the first pair see 0.')
    parser.add_argument('--fix_agreement_wording', action='store_true', default=False,
                        help='In negotiation runs with --bullwhip, the agreement prompt says "the bullwhip effect" '
                             'instead of "the global costs". Without it, it always says "the global costs".')
    parser.add_argument('--thinking_budget', type=int, default=0,
                        help='Gemini thinking budget. 0 disables thinking so the 90-token cap is not consumed by hidden reasoning; '
                             '-1 leaves the API default.')

    # env parameters
    parser.add_argument("--env_name", type=str,
                        default='MyEnv', help="specify the name of environment")
    parser.add_argument("--episode_length", type=int,
                        default=200, help="Max length for any episode")
    parser.add_argument("--log_file", type=str,
                        default=None, help="Path for the run log file. If not set, defaults to run_logs/<experiment_name>-<timestamp>.log. Will NOT overwrite an existing file.")

    return parser
