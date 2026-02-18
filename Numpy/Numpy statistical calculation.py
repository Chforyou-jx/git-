import numpy as np
X = np.arange(5000)

# 常见统计，最小值与最大值,计算速率远超原生函数min()与max()
np.min(X)
np.max(X)

Y = X.reshape(5, -1)
np.min(Y, axis=0) # 按行最小
np.min(Y, axis=1) # 按列最小

Z = np.arange(1, 20, 20).reshape(4, 5)
# 求和
np.sum(Z)
np.sum(Z, axis=0)
np.sum(Z, axis=1)
# 平均数  中位数  标准差  方差
np.mean(Z) #均值
np.median(Z) #中位数
np.std(Z) #标准差
np.var(Z) #方差

np.ptp(Z)# 最大值与最小值的差

q = np.linspace(0, 100, 5)
np.percentile(Z, q) # Z与q的分数
# 累加
np.cumsum(Z, axis=0)
np.cumsum(Z, axis=1)
# 计算相邻的差值
np.diff(Z, axis=0)
np.diff(Z, axis=1)
# 乘积
np.prod(Z, axis=0)
np.prod(Z, axis=1)