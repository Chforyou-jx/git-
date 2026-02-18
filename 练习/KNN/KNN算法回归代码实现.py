import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
import sklearn
import pandas as pd

data_X = [
    [1.3, 6],
    [3.5, 5],
    [4.2, 3],
    [5, 3.3],
    [2, 9],
    [5, 7.5],
    [7.2, 4],
    [8.1, 8],
    [8, 2.5]
]
data_Y = [0.1, 0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.7]

X_train = np.array(data_X)
Y_train = np.array(data_Y)
data_new = np.array([4, 5])

plt.scatter(X_train[:,0], X_train[:,1], color='black')
plt.scatter(data_new[0], data_new[1], color='blue', marker='^')
for i in range(len(Y_train)):
    plt.annotate(Y_train[i], xy=X_train[i], xytext=(-15, -15), textcoords='offset points')
plt.show()

distance = [np.sqrt(np.sum((data - data_new)**2)) for data in X_train]
sort_index = np.argsort(distance)

k = 5
first_k = [Y_train[i] for i in sort_index[:k]]

Counter(first_k).most_common(1)
predict_y = Counter(first_k).most_common(1)[0][0]

print(np.mean(first_k))

# KNN回归 Scikit learn 实现
from sklearn.neighbors import KNeighborsRegressor
knn_reg = KNeighborsRegressor(n_neighbors=5, weights='distance',p=2)
knn_reg.fit(X_train, Y_train)
predict = knn_reg.predict(data_new.reshape(1, -1))
print(predict)

# Boston 数据集
from sklearn.model_selection import train_test_split

# sklearn中已过期的boston数据集的调用方法
data_url = "http://lib.stat.cmu.edu/datasets/boston"
raw_df = pd.read_csv(data_url, sep="\s+", skiprows=22, header=None)
data = np.hstack([raw_df.values[::2, :], raw_df.values[1::2, :2]])
target = raw_df.values[1::2, 2]

x = data
y = target
print(x.shape, y.shape)

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=233)
knn_reg2 = KNeighborsRegressor(n_neighbors=5, p=2, weights='distance')


#归一化
from sklearn.preprocessing import StandardScaler
standard = StandardScaler()
standard.fit(x_train)
x_train = standard.transform(x_train)
x_test = standard.transform(x_test)

knn_reg2.fit(x_train, y_train)
print(knn_reg2.score(x_test, y_test))