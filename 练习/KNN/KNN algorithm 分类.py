import numpy as np
import matplotlib.pyplot as plt

# 样本数据
data_X = [
    [1.3, 6],
    [3.5, 5],
    [4.2, 3],
    [5, 3.3],
    [2, 9],
    [5, 7.5],
    [7.2, 4],
    [8.1, 8],
    [9, 2.5]
]

# 样本标记
data_Y = [0, 0, 0, 0, 1, 1, 1, 1, 1]

# 测试集
X_train = np.array(data_X)
Y_train = np.array(data_Y)

# 绘制样本点
X_t = X_train[Y_train == 0] # 输出样本矩阵前四行的值
X1 = X_train[Y_train == 0, 0] # 输出样本矩阵前四行第一列的值
X2 = X_train[Y_train == 0, 1] # 输出样本矩阵前四行第二列的值
Y1 = X_train[Y_train == 1, 0] # 输出样本矩阵后五行第一列的值
Y2 = X_train[Y_train == 1, 1] # 输出样本矩阵后五行第二列的值
# print(X1)
# print(X2)
# print(Y1)
# print(Y2)
# 新样本点
data_new = np.array([4, 5])
plt.scatter(X1, X2, color='red', marker='x')
plt.scatter(Y1, Y2, color='black', marker='o')
plt.scatter(data_new[0], data_new[1], color='blue', marker='^')
plt.show()

# print(np.sum(np.array([1.3, 5]) - np.array([3, 4])))
''' 预测新的样本点属于哪个 '''

'''计算新的样本数据与已知样本点的距离'''
# for data in X_train:
#     print(np.sqrt(np.sum((data - data_new)**2)))
# 可替代为
distance = [np.sqrt(np.sum((data - data_new)**2)) for data in X_train]

'''按照距离远近排序'''
# 不使用 np.sort(distance)排序
sort_index = np.argsort(distance) # 输出距离远近的索引值

'''确定K值'''
k = 5 # 先假定k=5

'''距离最近的k个点投票'''
first_k = [Y_train[i] for i in sort_index[:k]]
print(first_k)

from collections import Counter
Coter_1 = Counter(first_k)
print(Coter_1)
Coter_2 = Coter_1.most_common()
print(Coter_2)
Coter_3 = Coter_1.most_common(1)
print(Coter_3)

prediction_y = Coter_3[0][0]
print("预测值为：")
print(prediction_y)


'''sklearn库中的KNN算法'''
from sklearn.neighbors import KNeighborsClassifier
KNN_class = KNeighborsClassifier(n_neighbors=5 )

KNN_class.fit(X_train, Y_train)
print(data_new.reshape(1, -1)) # 其中-1为占位符，自动计算reshape后的矩阵列数
data_newnew = data_new.reshape(1, -1)

print(KNN_class.predict(data_newnew))
