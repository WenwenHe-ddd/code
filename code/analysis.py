import json
import pandas as pd
from pathlib import Path

# 1. 读取 JSON 文件
json_path = Path("/data1/hewenwen/code/output/roberta_large_multi_task_federated12/only_rank/single-lora_5_lr0.001/diff_lambda0.1_subspace_rank5/proposed_m2/training_history.json")

with open(json_path, "r") as f:
    data = json.load(f)

client_scores = data.get("client_scores", {})

# 2. 提取所有可能的指标（从任意一个客户端的第一个记录中）
first_client = next(iter(client_scores))
metrics = list(client_scores[first_client][0].keys())

# 3. 按指标构建 DataFrame，并保存到不同 Sheet
excel_path = json_path.parent / "training_history_analysis.xlsx"
writer = pd.ExcelWriter(excel_path, engine='openpyxl')

for metric in metrics:
    # 按客户端汇总该指标
    client_dfs = {}
    max_rounds = 0
    for client_id, rounds in client_scores.items():
        # 获取该客户端所有轮次的 metric 值
        metric_values = [round_info[metric] for round_info in rounds]
        df = pd.DataFrame(metric_values, columns=[f"Client_{client_id}"])
        client_dfs[client_id] = df
        max_rounds = max(max_rounds, len(metric_values))
    
    # 对齐所有 DataFrame（按轮次）
    merged_df = pd.concat(client_dfs.values(), axis=1)
    merged_df.index = [f"Round_{i}" for i in range(len(merged_df))]
    
    # 写入一个 Sheet
    merged_df.to_excel(writer, sheet_name=metric[:31])  # Excel sheet name max 31 chars

writer.close()
print(f"✅ 数据分析完成，结果已保存到：{excel_path}")
