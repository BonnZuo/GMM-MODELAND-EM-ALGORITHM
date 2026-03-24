import numpy as np
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from src.data_gen import load_data

# 加载生成的异构数据
data1, data2, X = load_data()

# 步骤1：一元MLE验证——簇A第一列数据
x1 = data1[:, 0]  # 簇A第一列，200个数值
# MLE计算均值和方差
mu_mle_1d = np.mean(x1)
sigma2_mle_1d = np.mean((x1 - mu_mle_1d) ** 2)
# 打印结果
print("="*50)
print("一元MLE估计结果（簇A第一列）")
print(f"真实均值：{1.0}，MLE估计均值：{mu_mle_1d:.4f}")
print(f"真实方差（协方差矩阵对角线）：{1.0}，MLE估计方差：{sigma2_mle_1d:.4f}")
print("="*50)

# 步骤2：二元MLE估计——簇A和簇B
def mle_2d(data):
    """
    计算二维数据的MLE均值和协方差矩阵
    :param data: 二维数组，形状N×2
    :return: mu_mle: 均值向量(2,), cov_mle: 协方差矩阵(2×2)
    """
    N = data.shape[0]
    mu_mle = np.mean(data, axis=0)
    cov_mle = np.sum((data - mu_mle).reshape(N, 2, 1) @ (data - mu_mle).reshape(N, 1, 2), axis=0) / N
    return mu_mle, cov_mle

# 簇A的二元MLE
mu1_mle, cov1_mle = mle_2d(data1)
# 簇B的二元MLE
mu2_mle, cov2_mle = mle_2d(data2)

# 打印二元MLE结果
print("二元MLE估计结果（簇A）")
print(f"真实均值：{np.array([1,1])}，MLE估计均值：{mu1_mle.round(4)}")
print(f"真实协方差：\n{np.array([[1.0,0.8],[0.8,1.0]])}\nMLE估计协方差：\n{cov1_mle.round(4)}")
print("-"*30)
print("二元MLE估计结果（簇B）")
print(f"真实均值：{np.array([4,4])}，MLE估计均值：{mu2_mle.round(4)}")
print(f"真实协方差：\n{np.array([[1.2,-0.6],[-0.6,0.8]])}\nMLE估计协方差：\n{cov2_mle.round(4)}")
print("="*50)

# 保存MLE结果，供报告使用
np.savez("../data/mle_result.npz",
         mu1d=mu_mle_1d, sigma2_1d=sigma2_mle_1d,
         mu1_mle=mu1_mle, cov1_mle=cov1_mle,
         mu2_mle=mu2_mle, cov2_mle=cov2_mle)
print("MLE估计结果已保存到data/mle_result.npz")

if __name__ == "__main__":
    mle_2d(data1)