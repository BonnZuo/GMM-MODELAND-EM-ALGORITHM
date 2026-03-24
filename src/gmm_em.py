import numpy as np
from sklearn.cluster import KMeans
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from src.data_gen import load_data

# 加载数据
data1, data2, X = load_data()
N, D = X.shape  # N=600，D=2
K = 2  # 高斯分量数
tol = 1e-6  # 收敛阈值
max_iter = 1000  # 最大迭代次数，防止死循环


def multivariate_gaussian(x, mu, cov):
    det = np.linalg.det(cov)
    inv = np.linalg.inv(cov)
    diff = x - mu
    pdf = (1 / (np.power(2 * np.pi, D / 2) * np.sqrt(det))) * \
          np.exp(-0.5 * np.sum(diff @ inv * diff, axis=1))
    return pdf


def init_params(X, K):
    kmeans = KMeans(n_clusters=K, random_state=42).fit(X)
    labels = kmeans.labels_
    pi = np.zeros(K)
    mu = np.zeros((K, D))
    cov = np.zeros((K, D, D))
    for k in range(K):
        idx = labels == k
        pi[k] = np.sum(idx) / N
        mu[k] = np.mean(X[idx], axis=0)
        cov[k] = np.cov(X[idx].T)
    for k in range(K):
        cov[k] += 1e-6 * np.eye(D)
    return pi, mu, cov


def cal_log_likelihood(X, pi, mu, cov):
    log_L = 0
    for n in range(N):
        p = 0
        for k in range(K):
            p += pi[k] * multivariate_gaussian(X[n:n + 1], mu[k], cov[k])[0]
        log_L += np.log(p)
    return log_L


def e_step(X, pi, mu, cov):
    gamma = np.zeros((N, K))
    for k in range(K):
        gamma[:, k] = pi[k] * multivariate_gaussian(X, mu[k], cov[k])
    gamma = gamma / np.sum(gamma, axis=1, keepdims=True)
    return gamma


def m_step(X, gamma):
    N_k = np.sum(gamma, axis=0)
    pi_new = N_k / N
    mu_new = np.dot(gamma.T, X) / N_k.reshape(K, 1)
    cov_new = np.zeros((K, D, D))
    for k in range(K):
        diff = X - mu_new[k]
        cov_new[k] = np.dot(gamma[:, k].T * diff.T, diff) / N_k[k]
        cov_new[k] += 1e-6 * np.eye(D)
    return pi_new, mu_new, cov_new


def gmm_em(X, K, tol, max_iter):
    pi, mu, cov = init_params(X, K)
    log_L_prev = cal_log_likelihood(X, pi, mu, cov)
    log_L_list = [log_L_prev]
    print(f"初始对数似然值：{log_L_prev:.4f}")

    for iter in range(max_iter):
        gamma = e_step(X, pi, mu, cov)
        pi, mu, cov = m_step(X, gamma)
        log_L_curr = cal_log_likelihood(X, pi, mu, cov)
        log_L_list.append(log_L_curr)
        delta_L = log_L_curr - log_L_prev
        if delta_L < tol:
            print(f"算法在第{iter + 1}次迭代收敛，ΔL={delta_L:.8f} < {tol}")
            break
        log_L_prev = log_L_curr
        if (iter + 1) % 10 == 0:
            print(f"迭代{iter + 1}次，对数似然值：{log_L_curr:.4f}")
    else:
        print(f"达到最大迭代次数{max_iter}，算法未收敛")

    return pi, mu, cov, log_L_list


if __name__ == "__main__":
    pi_final, mu_final, cov_final, log_L_list = gmm_em(X, K, tol, max_iter)
    print("=" * 50)
    print("GMM-EM算法收敛后最终参数")
    print(f"权重π：{pi_final.round(4)}")
    print(f"均值μ1：{mu_final[0].round(4)}，μ2：{mu_final[1].round(4)}")
    print(f"协方差Σ1：\n{cov_final[0].round(4)}")
    print(f"协方差Σ2：\n{cov_final[1].round(4)}")
    print("=" * 50)
    np.savez("../data/gmm_em_result.npz",
             pi=pi_final, mu=mu_final, cov=cov_final, log_L=log_L_list)
    print("GMM-EM结果已保存到data/gmm_em_result.npz")
    print("随机变量X的GMM概率密度公式：")
    print(
        f"p(X) = {pi_final[0]:.4f}·N(X|{mu_final[0].round(4)},{cov_final[0].round(4)}) + {pi_final[1]:.4f}·N(X|{mu_final[1].round(4)},{cov_final[1].round(4)})")