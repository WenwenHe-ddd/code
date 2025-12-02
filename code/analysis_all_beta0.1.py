import json
import numpy as np
import pandas as pd
from pathlib import Path
import re

# ==========================
# 输入路径配置
# ==========================
# paths = {
#     "fedavg": "/data1/hewenwen/code/output-new-qqp-mrpc-qnli-sst/roberta_large_multi_task_federated16/router_avg/single-lora_5/proposed_m2/training_history.json",
#     "fedsa": "/data1/hewenwen/code/output-new/roberta_large_multi_task_federated16/fedsa/single-lora_5_lr0.001/proposed_m2/training_history.json",
#     "ffa-lora": "/data1/hewenwen/code/output-new/roberta_large_multi_task_federated16/only_B_avg/ffa_5_lr0.001/proposed_m2/training_history.json",
#     "feddpa": "/data1/hewenwen/code/output-new/roberta_large_multi_task_federated16/router_avg/feddpa_10_lr0.003/proposed_m2/training_history.json",
#     "fedlease": "/data1/hewenwen/code/output-new/roberta_large_multi_task_federated16/router_avg/fedlease_5_lr0.001/proposed_m2/training_history.json",
#     "onlyB_avg": "/data1/hewenwen/code/output-new/roberta_large_multi_task_federated16/only_B_avg/single-lora_5_lr0.001/proposed_m2/training_history.json",
#     # "lambda0.5_rank1": "/data1/hewenwen/code/output-new/roberta_large_multi_task_federated16/diff_rank/single-lora_5_lr0.001/diff_lambda0.5_subspace_rank1/proposed_m2/training_history.json",
#     # "lambda0.5_rank2": "/data1/hewenwen/code/output-new/roberta_large_multi_task_federated16/diff_rank/single-lora_5_lr0.001/diff_lambda1.0_subspace_rank2/proposed_m2/training_history.json",
#     "lambda0.1_rank1": "/data1/hewenwen/code/output-new/roberta_large_multi_task_federated16/diff_rank/single-lora_5_lr0.001/diff_lambda0.1_subspace_rank1/proposed_m2/training_history.json"
# }

# paths = {
#     "fedavg": "/data1/hewenwen/code/output-new/roberta_large_multi_task_federated16/router_avg/single-lora_5_lr0.003/proposed_m2/training_history.json",
#     "fedsa": "/data1/hewenwen/code/output-new/roberta_large_multi_task_federated16/fedsa/single-lora_5_lr0.001/proposed_m2/training_history.json",
#     "ffa-lora": "/data1/hewenwen/code/output-new/roberta_large_multi_task_federated16/only_B_avg/ffa_5_lr0.001/proposed_m2/training_history.json",
#     "feddpa": "/data1/hewenwen/code/output-new/roberta_large_multi_task_federated16/router_avg/feddpa_10_lr0.003/proposed_m2/training_history.json",
#     "fedlease": "/data1/hewenwen/code/output-new/roberta_large_multi_task_federated16/router_avg/fedlease_5_lr0.001/proposed_m2/training_history.json",
#     "onlyB_avg": "/data1/hewenwen/code/output-new/roberta_large_multi_task_federated16/only_B_avg/single-lora_5_lr0.001/proposed_m2/training_history.json",
#     # "lambda0.5_rank1": "/data1/hewenwen/code/output-new/roberta_large_multi_task_federated16/diff_rank/single-lora_5_lr0.001/diff_lambda0.5_subspace_rank1/proposed_m2/training_history.json",
#     # "lambda0.5_rank2": "/data1/hewenwen/code/output-new/roberta_large_multi_task_federated16/diff_rank/single-lora_5_lr0.001/diff_lambda1.0_subspace_rank2/proposed_m2/training_history.json",
#     # "lambda0.1_rank1": "/data1/hewenwen/code/output-new/roberta_large_multi_task_federated16/diff_rank/single-lora_5_lr0.001/diff_lambda0.1_subspace_rank1/proposed_m2/training_history.json",
#     # "lambda0.1_rank3": "/data1/hewenwen/code/output-new/roberta_large_multi_task_federated16/diff_rank/single-lora_5_lr0.001/diff_lambda0.1_subspace_rank3/proposed_m2/training_history.json",
#     # "lambda0.1_rank4": "/data1/hewenwen/code/output-new/roberta_large_multi_task_federated16/diff_rank/single-lora_5_lr0.001/diff_lambda0.1_subspace_rank4/proposed_m2/training_history.json",
#     "lambda0.1_rank7": "/data1/hewenwen/code/output-new/roberta_large_multi_task_federated16/diff_rank/single-lora_5_lr0.001/diff_lambda0.1_subspace_rank7/proposed_m2/training_history.json"
# }

paths = {
    # "cluster_rank": "/data1/hewenwen/code/output/roberta_large_multi_task_federated12/cluster_rank/single-lora_5_lr0.001/proposed_m2/training_history.json",
    # "only_B": "/data1/hewenwen/code/output-new/roberta_large_multi_task_federated12/only_B_avg/single-lora_5_lr0.001/proposed_m2/training_history.json",
    # "only_rank": "/data1/hewenwen/code/output/roberta_large_multi_task_federated12/only_rank/single-lora_5_lr0.001/diff_lambda0.1_subspace_rank7/proposed_m2/training_history.json",
    # "0.1_rank6": "/data1/hewenwen/code/output/roberta_large_multi_task_federated12/only_rank/single-lora_5_lr0.001/diff_lambda0.1_subspace_rank6/proposed_m2/training_history.json",
    "0.1_rank5": "/data1/hewenwen/code/output/roberta_large_multi_task_federated12/only_rank/single-lora_5_lr0.001_epochs25_beta0.1/diff_lambda0.1_subspace_rank5/proposed_m2/training_history.json",
    # "0.1_rank4": "/data1/hewenwen/code/output/roberta_large_multi_task_federated12/only_rank/single-lora_5_lr0.001/diff_lambda0.1_subspace_rank4/proposed_m2/training_history.json",
    # "0.05_rank6": "/data1/hewenwen/code/output/roberta_large_multi_task_federated12/only_rank/single-lora_5_lr0.001/diff_lambda0.05_subspace_rank6/proposed_m2/training_history.json",
    # "0.5_rank6": "/data1/hewenwen/code/output/roberta_large_multi_task_federated12/only_rank/single-lora_5_lr0.001/diff_lambda0.5_subspace_rank6/proposed_m2/training_history.json",
    "fedavg": "/data1/hewenwen/code/output/roberta_large_multi_task_federated12/router_avg/single-lora_5_lr0.001_epochs25_beta0.1/proposed_m2/training_history.json",
    "fedlease": "/data1/hewenwen/code/output/roberta_large_multi_task_federated12/router_avg/fedlease_5_lr0.001_epochs25_beta0.1/proposed_m2/training_history.json",
    # "feddpa": "/data1/hewenwen/code/output-new/roberta_large_multi_task_federated12/global_avg/feddpa_10_lr0.001/proposed_m2/training_history.json",
    "fedsa": "/data1/hewenwen/code/output/roberta_large_multi_task_federated12/fedsa/single-lora_5_lr0.001_epochs25_beta0.1/proposed_m2/training_history.json",
    "ffa": "/data1/hewenwen/code/output/roberta_large_multi_task_federated12/only_B_avg/ffa_5_lr0.001_epochs25_beta0.1/proposed_m2/training_history.json",
    "feddpa": "/data1/hewenwen/code/output/roberta_large_multi_task_federated12/global_avg/feddpa_10_lr0.001_epochs50_beta0.1/proposed_m2/training_history.json"
}

task_name_list = [
    "sst2", "sst2",
    "qnli", "qnli",
    "mrpc", "mrpc",
    "qqp", "qqp",
    "rte", "rte",
    "mnli", "mnli"
]


# ==========================
# 辅助函数
# ==========================

def load_json_metrics(path):
    """读取 json 文件，返回 {client_id: [eval_accuracy, ...]}"""
    with open(path, 'r') as f:
        data = json.load(f)
    client_scores = data.get("client_scores", {})
    result = {}
    for cid, rounds in client_scores.items():
        accs = [r.get("eval_accuracy", None) for r in rounds if "eval_accuracy" in r]
        result[int(cid)] = accs
    return result


def compute_last5_mean(metrics_dict):
    """计算每个 client 最后5轮平均精度"""
    avg_dict = {}
    for cid, accs in metrics_dict.items():
        if len(accs) == 0:
            avg_dict[cid] = np.nan
        else:
            avg_dict[cid] = float(np.mean(accs[21:25]))  # 保证是 float
    return avg_dict


def group_by_task(avg_dict, task_list):
    """按任务分组计算均值和标准差"""
    # 若任务数少于 client 数，循环取模匹配（防止越界）
    task_for_clients = [task_list[i % len(task_list)] for i in range(len(avg_dict))]

    df = pd.DataFrame({
        "client_id": list(avg_dict.keys()),
        "avg_acc": list(avg_dict.values()),
        "task": task_for_clients
    })
    grouped = df.groupby("task", sort=False)["avg_acc"].agg(["mean", "std"])
    return grouped

# ==========================
# 主分析流程
# ==========================

summary = {}

for method, path in paths.items():
    path_obj = Path(path)
    if not path_obj.exists():
        print(f"⚠️ 文件不存在：{path}")
        continue

    print(f"🔍 处理方法：{method}")
    metrics = load_json_metrics(path)
    avg_last5 = compute_last5_mean(metrics)
    grouped = group_by_task(avg_last5, task_name_list)
    summary[method] = grouped

# ==========================
# 输出结果汇总
# ==========================

final_df = pd.concat(summary, names=["method", "task"])
final_df = final_df.fillna(0)  # 防止 NaN 导致格式化出错

final_df["formatted"] = final_df.apply(
    lambda x: f"{x['mean']*100:.2f} ± {x['std']*100:.2f}", axis=1
)

# ==========================
# 计算总体平均
# ==========================
overall = (
    final_df.groupby(level="method")[["mean", "std"]]
    .agg({
        "mean": "mean",   # 各任务均值的平均
        "std": "mean"     # 各任务std的平均（表示总体波动水平）
    })
    .assign(task="Overall")
    .set_index("task", append=True)
)

# 同样生成格式化列
overall["formatted"] = overall.apply(
    lambda x: f"{x['mean']*100:.2f} ± {x['std']*100:.2f}", axis=1
)

# 拼接回原表
final_df = pd.concat([final_df, overall])

# ==========================
# 保存结果
# ==========================
out_path = Path("federated_method_beta0.1_comparison.xlsx")
with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
    for method, df in summary.items():
        df["formatted"] = df.apply(lambda x: f"{x['mean']*100:.2f} ± {x['std']*100:.2f}", axis=1)
        df.to_excel(writer, sheet_name=method)
    overall.to_excel(writer, sheet_name="Overall")

print("\n✅ 最终结果：")
print(final_df["formatted"].unstack(level=0))
print(f"\n📂 已保存结果到 {out_path.resolve()}")