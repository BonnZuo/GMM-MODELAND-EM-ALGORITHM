import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))

from src.data_gen import load_data
from src import mle_estimation
from src import gmm_em
from src import visualization

print("="*60)
print("高斯混合模型与EM算法实验开始执行")
print("="*60)

data1, data2, X = load_data()
print("数据加载完成")

print("\n===== 开始极大似然估计 MLE =====")
exec(open("src/mle_estimation.py").read())

print("\n===== 开始 GMM-EM 训练 =====")
exec(open("src/gmm_em.py").read())

print("\n===== 开始结果可视化 =====")
exec(open("src/visualization.py").read())

print("="*60)
print("实验所有环节执行完成！")
print("="*60)