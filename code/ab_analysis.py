import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# ==== 1. 路径设置 ====
file_path = '/data1/hewenwen/code/output_AggA/similarity/similarity_epoch_6.xlsx'

# ==== 2. 读取矩阵 ====
df = pd.read_excel(file_path, index_col=0)  # 第一列是索引

# ==== 3. 绘制热力图 ====
plt.figure(figsize=(8, 6))
ax = sns.heatmap(
    df,
    cmap='GnBu',       # 颜色方案，可改为 'Greens', 'Blues', 'coolwarm', 'YlOrBr' 等
    cbar=True,         # 显示颜色条
    square=True,       # 方形格子
    vmin=0, vmax=1,    # 限定范围
    xticklabels=True,  # 是否显示 x 轴标签
    yticklabels=True,  # 是否显示 y 轴标签   
    annot=False        # 是否在格子上显示数值
)

# ==== 4. 图形美化 ====
plt.title('AggA A Matrix Similarity', fontsize=14, pad=12)
plt.tight_layout()

# ==== 5. 保存 ====
plt.savefig('B_direct_similarity_heatmap.pdf', bbox_inches='tight', pad_inches=0.05)
plt.show()
