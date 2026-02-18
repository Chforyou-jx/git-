import numpy as np
from sklearn import datasets

iris = datasets.load_iris()  #鸢尾花数据集调用
iris.keys() # 打印关键词

X= iris.data
print(iris.data.shape)
print(iris.feature_names)

y = iris.target
print(y)
print(iris.target_names)

# 拆分数据集
shuffle_index = np.random.permutation(len(y))
train_ratio = 0.8
train_size = int(len(y)*train_ratio)
train_index = shuffle_index[:train_size]
test_index = shuffle_index[train_size:]
X_train, X_test = X[train_index], X[test_index]
y_train, y_test = y[train_index], y[test_index]

print(X_train.shape, y_train.shape)
print(X_test.shape, y_test.shape)


# skelearn 拆分数据集
from sklearn.model_selection import train_test_split
X_train_sk, X_test_sk, y_train_sk, y_test_sk = train_test_split(X, y, test_size=0.2, random_state=42)
print(X_train_sk, X_test_sk)
print(y_train_sk, y_test_sk)

# 预测
from sklearn.neighbors import KNeighborsClassifier

knn_classifier = KNeighborsClassifier(n_neighbors=5)
knn_classifier.fit(X_train, y_train)
knn_classifier.score(X_test, y_test)  #计算准确度
y_predict = knn_classifier.predict(X_test)

# 评价
np.sum(y_predict == y_test)
accuracy = np.sum(y_predict == y_test) / len(y_test)

from sklearn.metrics import accuracy_score
accuracy_score(y_test, y_predict)
