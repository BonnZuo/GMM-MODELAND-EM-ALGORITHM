import numpy as np
import matplotlib.pyplot as plt
import os

# 确保目录存在
os.makedirs("../data", exist_ok=True)
os.makedirs("../report/figures", exist_ok=True)

# 设定随机种子，保证可复现
np.random.seed(42)

# 步骤1：定义均值和协方差矩阵（修正实验文档的书写格式）
mu1 = np.array([1, 1])  # 簇A均值
mu2 = np.array([4, 4])  # 簇B均值
cov1 = np.array([[1.0, 0.8], [0.8, 1.0]])  # 簇A：强正相关
cov2 = np.array([[1.2, -0.6], [-0.6, 0.8]])  # 簇B：负相关

# 步骤2：生成二维高斯数据
n1, n2 = 200, 400
data1 = np.random.multivariate_normal(mu1, cov1, n1)  # 簇A：200×2
data2 = np.random.multivariate_normal(mu2, cov2, n2)  # 簇B：400×2
X = np.vstack((data1, data2))  # 总数据：600×2

# 步骤3：保存数据
np.savez("../data/gmm_data.npz", data1=data1, data2=data2, X=X)
print("数据生成完成，已保存到data/gmm_data.npz")

# 步骤4：绘制散点图，观察数据形态
plt.figure(figsize=(8, 6))
plt.scatter(data1[:, 0], data1[:, 1], c='blue', label='Cluster A (200 points)', alpha=0.7)
plt.scatter(data2[:, 0], data2[:, 1], c='orange', label='Cluster B (400 points)', alpha=0.7)
plt.xlabel('X1')
plt.ylabel('X2')
plt.title('2D Gaussian Distribution with Correlation')
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("../report/figures/data_scatter.png", dpi=300, bbox_inches='tight')
plt.close()
print("数据散点图已保存到report/figures/data_scatter.png")

# 定义数据加载函数，供其他模块调用
def load_data():
    data = np.load("../data/gmm_data.npz")
    return data['data1'], data['data2'], data['X']

if __name__ == "__main__":
    load_data()