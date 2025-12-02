import random
import argparse
import importlib
import types

def parse_args():
    """
    Parse command line arguments for aggregation and local method.
    """
    parser = argparse.ArgumentParser(description="Federated LoRA training")
    parser.add_argument("--device", default="0", type=str)
    parser.add_argument(
        "--aggregation",
        choices=["fedavg", "router_avg", "diff_rank", "global_avg", "fedsa", "only_B_avg","only_rank","only_important"
                 ,"router_rank","reweightA_rank","reweightB_rank","cluster_rank","aggA_fig","aggB_fig"],
        default="router_avg",
        help="Server aggregation method to use (module under aggregation/ expected).",
    )
    parser.add_argument(
        "--local_method",
        choices=["fedlease", "fedalt", "single-lora", "feddpa", "ffa"],
        default="fedlease",
        help="Local training method: 'fedlease' (clustered multi-LoRA), "
             "'fedalt' (dual-LoRA), 'single-lora' (single LoRA).",
    )
    parser.add_argument(
        "--round_warmup",
        type=int,
        default=5,
        help="Number of warmup rounds (overridden to 1999 for fedalt/single-lora).",
    )
    parser.add_argument(
        "--local_epochs",
        type=int,
        default=2,
        help="Number of local training epochs per round.",
    )
    parser.add_argument(
        "--global_rounds",
        type=int,
        default=None,
        help="Global_rounds.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="Learning rate for local training.",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=0.5,
        help="Non iid partition",
    )
    parser.add_argument(
        "--task_nums",
        type=int,
        default=6,
        help="List of tasks assigned to clients.",
    )
    #-------------- setting for Diff-Rank Averaging --------------
    parser.add_argument(
        "--subspace_rank",
        type=int,
        default=7,
        help="Rank of the weakly correlated subspace for Diff-Rank Averaging.",
    )
    parser.add_argument(
        "--diff_lambda",
        type=float,
        default=0.1,
        help="Difference amplification factor for Diff-Rank Averaging.",
    )
    parser.add_argument(
        "--topk",
        type=int,
        default=2,
        help="Difference amplification factor for Diff-Rank Averaging.",
    )
    return parser.parse_args()