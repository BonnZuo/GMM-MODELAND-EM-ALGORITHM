import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from src.data_gen import load_data
from src.gmm_em import multivariate_gaussian
import os

os.makedirs("../report/figures", exist_ok=True)
data1, data2, X = load_data()
gmm_result = np.load("../data/gmm_em_result.npz")
pi, mu, cov = gmm_result['pi'], gmm_result['mu'], gmm_result['cov']
N, D = X.shape
K = 2

x1_min, x1_max = X[:, 0].min()-1, X[:, 0].max()+1
x2_min, x2_max = X[:, 1].min()-1, X[:, 1].max()+1
xx, yy = np.meshgrid(np.linspace(x1_min, x1_max, 200),
                     np.linspace(x2_min, x2_max, 200))
grid = np.c_[xx.ravel(), yy.ravel()]

kmeans = KMeans(n_clusters=K, random_state=42).fit(X)
kmeans_pred = kmeans.predict(grid).reshape(xx.shape)

gmm_p = np.zeros(grid.shape[0])
for k in range(K):
    gmm_p += pi[k] * multivariate_gaussian(grid, mu[k], cov[k])
gmm_p = gmm_p.reshape(xx.shape)

plt.figure(figsize=(10, 8))
plt.scatter(data1[:, 0], data1[:, 1], c='blue', label='Cluster A', alpha=0.7, s=20)
plt.scatter(data2[:, 0], data2[:, 1], c='orange', label='Cluster B', alpha=0.7, s=20)
plt.contour(xx, yy, kmeans_pred, levels=[0.5], colors='red', linewidths=2)
cont = plt.contour(xx, yy, gmm_p, levels=10, cmap='Blues', alpha=0.8)
plt.clabel(cont, inline=True, fontsize=8)
plt.xlabel('X1', fontsize=12)
plt.ylabel('X2', fontsize=12)
plt.title('K-Means Hard Boundary vs GMM Probability Contour', fontsize=14)
plt.legend(loc='best')
plt.grid(alpha=0.3)
plt.savefig("../report/figures/kmeans_gmm_compare.png", dpi=300, bbox_inches='tight')
plt.close()
print("K-Means与GMM对比图已保存到report/figures/kmeans_gmm_compare.png")

log_L = gmm_result['log_L']
plt.figure(figsize=(8, 6))
plt.plot(range(len(log_L)), log_L, c='green', linewidth=2, marker='o', markersize=4)
plt.xlabel('Iteration', fontsize=12)
plt.ylabel('Log Likelihood', fontsize=12)
plt.title('GMM-EM Algorithm: Log Likelihood vs Iteration', fontsize=14)
plt.grid(alpha=0.3)
plt.savefig("../report/figures/log_likelihood_iter.png", dpi=300, bbox_inches='tight')
plt.close()
print("对数似然值迭代变化图已保存到report/figures/log_likelihood_iter.png")