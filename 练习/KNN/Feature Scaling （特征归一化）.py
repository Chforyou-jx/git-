import numpy as np
from sklearn import datasets


iris = datasets.load_iris()

X = iris.data
y = iris.target

print(X[:5])

# 归一化处理
X[:,0] = (X[:,0] - np.min(X[:,0]))/(np.max(X[:,0]) - np.min(X[:,0]))
X[:,1] = (X[:,1] - np.min(X[:,1]))/(np.max(X[:,1]) - np.min(X[:,1]))
X[:,2] = (X[:,2] - np.min(X[:,2]))/(np.max(X[:,2]) - np.min(X[:,2]))
X[:,3] = (X[:,3] - np.min(X[:,3]))/(np.max(X[:,3]) - np.min(X[:,3]))

print(X[:5])
print('\n')
#零均值归一化

X[:,0] = (X[:,0] - np.mean(X[:,0]))/np.std(X[:,0])   # np.mean 求均值    np.std 求标准差
X[:,1] = (X[:,1] - np.mean(X[:,1]))/np.std(X[:,1])
X[:,2] = (X[:,2] - np.mean(X[:,2]))/np.std(X[:,2])
X[:,3] = (X[:,3] - np.mean(X[:,3]))/np.std(X[:,3])

print(X[:5])
print('\n')

#sklearn 中的归一化工具
from sklearn.preprocessing import  StandardScaler

standard_scaler = StandardScaler()
standard_scaler.fit(X)

print(standard_scaler.mean_)  #均值
print(standard_scaler.scale_) #标准差
X = standard_scaler.transform(X) #重新赋值
print(X[:5,0])
