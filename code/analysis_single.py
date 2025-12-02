import json
import numpy as np
import pandas as pd
from pathlib import Path

# ==========================
# 路径配置
# ==========================

paths = {
    "onlyB_0.001": "/data1/hewenwen/code/output-new/roberta_large_multi_task_federated6/only_B_avg/single-lora_5_lr0.001/proposed_m2/training_history.json",
    # "cluster_rank": "/data1/hewenwen/code/output/roberta_large_multi_task_federated6/cluster_rank/single-lora_5_lr0.001/proposed_m2/training_history.json",
    # "only_rank": "/data1/hewenwen/code/output/roberta_large_multi_task_federated6/only_rank/single-lora_5_lr0.001/diff_lambda0.1_subspace_rank7/proposed_m2/training_history.json",
    "fedavg": "/data1/hewenwen/code/output-new/roberta_large_multi_task_federated6/router_avg/single-lora_5_lr0.001/proposed_m2/training_history.json",
    "fedsa": "/data1/hewenwen/code/output-new/roberta_large_multi_task_federated6/fedsa/single-lora_5_lr0.001/proposed_m2/training_history.json",
    "fedlease": "/data1/hewenwen/code/output-new/roberta_large_multi_task_federated6/router_avg/fedlease_5_lr0.001/proposed_m2/training_history.json",
    "feddpa": "/data1/hewenwen/code/output-new/roberta_large_multi_task_federated6/global_avg/feddpa_10_lr0.001/proposed_m2/training_history.json",
    "ffa": "/data1/hewenwen/code/output-new/roberta_large_multi_task_federated6/only_B_avg/ffa_5_lr0.001/proposed_m2/training_history.json",
    "0.1_rank4": "/data1/hewenwen/code/output/roberta_large_multi_task_federated6/only_rank/single-lora_5_lr0.001/diff_lambda0.1_subspace_rank4/proposed_m2/training_history.json",
    "0.1_rank5": "/data1/hewenwen/code/output/roberta_large_multi_task_federated6/only_rank/single-lora_5_lr0.001/diff_lambda0.1_subspace_rank5/proposed_m2/training_history.json",
    "0.1_rank6": "/data1/hewenwen/code/output/roberta_large_multi_task_federated6/only_rank/single-lora_5_lr0.001/diff_lambda0.1_subspace_rank6/proposed_m2/training_history.json",
    "0.1_rank7": "/data1/hewenwen/code/output/roberta_large_multi_task_federated6/only_rank/single-lora_5_lr0.001_epochs25/diff_lambda0.1_subspace_rank7/proposed_m2/training_history.json",
    # "0.05_rank6": "/data1/hewenwen/code/output/roberta_large_multi_task_federated6/only_rank/single-lora_5_lr0.001/diff_lambda0.05_subspace_rank6/proposed_m2/training_history.json",
    # "0.5_rank6": "/data1/hewenwen/code/output/roberta_large_multi_task_federated6/only_rank/single-lora_5_lr0.001/diff_lambda0.5_subspace_rank6/proposed_m2/training_history.json",
    "0.05_rank5": "/data1/hewenwen/code/output/roberta_large_multi_task_federated6/only_rank/single-lora_5_lr0.001_epochs25/diff_lambda0.05_subspace_rank5/proposed_m2/training_history.json",
    "0.5_rank5": "/data1/hewenwen/code/output/roberta_large_multi_task_federated6/only_rank/single-lora_5_lr0.001_epochs25/diff_lambda0.5_subspace_rank5/proposed_m2/training_history.json",
    "1.0_rank5": "/data1/hewenwen/code/output/roberta_large_multi_task_federated6/only_rank/single-lora_5_lr0.001_epochs25/diff_lambda1.0_subspace_rank5/proposed_m2/training_history.json",
    "aggA": "/data1/hewenwen/code/output/roberta_large_multi_task_federated6/aggA_fig/single-lora_5_lr0.001_epochs25_beta0.5/proposed_m2/training_history.json",
    "aggB": "/data1/hewenwen/code/output/roberta_large_multi_task_federated6/aggB_fig/single-lora_5_lr0.001_epochs25_beta0.5/proposed_m2/training_history.json"
}


# ==========================
# 数据加载
# ==========================

def load_json_metrics(path):
    """
    从 json 文件提取每个客户端的 eval_accuracy 列表。
    返回:
        [
            {"cid": 0, "acc_list": [0.5, 0.6, 0.8, ...]},
            {"cid": 1, "acc_list": [...]},
            ...
        ]
    """
    with open(path, 'r') as f:
        data = json.load(f)

    client_scores = data.get("client_scores", {})
    result = []
    for cid, rounds in client_scores.items():
        accs = [r.get("eval_accuracy") for r in rounds if r.get("eval_accuracy") is not None]
        result.append({"cid": int(cid), "acc_list": accs})
    return result


# ==========================
# 计算每个客户端均值和方差
# ==========================

def compute_client_stats(metrics_dict):
    """
    metrics_dict: {cid: [acc_list]}
    返回: DataFrame，每个客户端一行（mean/std）
    """
    records = []
    for cid, accs in metrics_dict.items():
        accs = np.array(accs, dtype=float)
        accs = accs[~np.isnan(accs)]
        accs_last5 = accs[-5:]
        if len(accs) == 0:
            mean, std = np.nan, np.nan
        else:
            mean, std = accs[-5:].mean(), accs[-5:].std(ddof=1)
        records.append({"client_id": cid, "mean": mean, "std": std})

    df = pd.DataFrame(records).set_index("client_id")
    return df


# ==========================
# 主分析流程
# ==========================

summary = {}
client_level_records = {}

for method, path in paths.items():
    path_obj = Path(path)
    if not path_obj.exists():
        print(f"⚠️ 文件不存在：{path}")
        continue

    print(f"🔍 正在处理方法：{method}")
    metrics_list = load_json_metrics(path)

    # 转成 {cid: acc_list}
    metrics_dict = {item["cid"]: item["acc_list"] for item in metrics_list}

    # 每个客户端的均值和方差
    df_stats = compute_client_stats(metrics_dict)

    summary[method] = df_stats
    client_level_records[method] = df_stats["mean"].to_dict()  # 用于 overall


# ==========================
# 汇总结果
# ==========================

final_df = pd.concat(summary, names=["method", "client_id"])
final_df["formatted"] = final_df.apply(
    lambda x: f"{x['mean']*100:.2f} ± {x['std']*100:.2f}" if not np.isnan(x["mean"]) else "NaN",
    axis=1
)

# ==========================
# 计算 Overall 统计
# ==========================

overall_rows = []
for method, client_avgs in client_level_records.items():
    acc_values = np.array(list(client_avgs.values()), dtype=float)
    acc_values = acc_values[~np.isnan(acc_values)]
    if len(acc_values) > 0:
        mean, std = acc_values.mean(), acc_values.std(ddof=1)
        overall_rows.append({
            "method": method,
            "client_id": "Overall",
            "mean": mean,
            "std": std,
            "formatted": f"{mean*100:.2f} ± {std*100:.2f}"
        })

overall_df = pd.DataFrame(overall_rows).set_index(["method", "client_id"])
final_df = pd.concat([final_df, overall_df])

# ==========================
# 保存结果
# ==========================

out_path = Path("federated_client_comparison.xlsx")
with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
    for method, df in summary.items():
        df["formatted"] = df.apply(lambda x: f"{x['mean']*100:.2f} ± {x['std']*100:.2f}", axis=1)
        df.to_excel(writer, sheet_name=method)
    overall_df.to_excel(writer, sheet_name="Overall")

# ==========================
# 打印输出
# ==========================

print("\n✅ 最终结果（客户端级别）:")
print(final_df["formatted"].unstack(level=0))
print(f"\n📂 已保存结果到：{out_path.resolve()}")
