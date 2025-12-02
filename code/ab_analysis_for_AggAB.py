import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# 待处理的文件列表
file_paths = [
    "/data1/hewenwen/code/output_AggA/similarity/similarity_epoch_6.xlsx",
    "/data1/hewenwen/code/output_AggA/similarity/similarity_epoch_16.xlsx",
    "/data1/hewenwen/code/output_AggA/similarity/similarity_epoch_24.xlsx",
    "/data1/hewenwen/code/output_AggB/similarity/similarity_epoch_6.xlsx",
    "/data1/hewenwen/code/output_AggB/similarity/similarity_epoch_16.xlsx",
    "/data1/hewenwen/code/output_AggB/similarity/similarity_epoch_24.xlsx",
]

# 输出目录
save_dir = "./similarity_pdf"
os.makedirs(save_dir, exist_ok=True)

for file_path in file_paths:
    # 提取 output_ 后面的名字，例如 output_AggA -> AggA
    output_tag = os.path.basename(os.path.dirname(os.path.dirname(file_path))).replace("output_", "")
    # 提取 epoch 编号
    epoch = os.path.splitext(os.path.basename(file_path))[0].split("_")[-1]

    xls = pd.ExcelFile(file_path)
    for sheet_name in xls.sheet_names:
        # 读取 sheet 数据
        df = pd.read_excel(file_path, sheet_name=sheet_name, header=None)

        # ✅ 只取前5行、前5列
        df = df.iloc[:5, :5]

        # ✅ 重设索引为 0-4
        df.index = range(df.shape[0])
        df.columns = range(df.shape[1])

        # 绘制热力图
        plt.figure(figsize=(6, 5))
        ax = sns.heatmap(
            df,
            cmap='GnBu',       # 可换为 'Greens', 'Blues', 'coolwarm', 'YlOrBr' 等
            cbar=True,
            square=True,
            vmin=0, vmax=1,
            xticklabels=True,
            yticklabels=True,
            annot=False        # 不显示格子内数值
        )

        title = f"{output_tag} {sheet_name} epoch_{epoch}"
        plt.title(title, fontsize=13)
        plt.xlabel("Client ID")
        plt.ylabel("Client ID")
        plt.tight_layout()

        # 保存 PDF 文件
        save_name = f"{output_tag}_{sheet_name}_epoch_{epoch}.pdf"
        save_path = os.path.join(save_dir, save_name)
        plt.savefig(save_path, format='pdf', bbox_inches='tight')
        plt.close()

        print(f"✅ Saved: {save_path}")
