import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_classification

np.random.seed(0)
x = np.random.normal(0, 1, size=(200,2))
y = np.array((x[:,0]**2)+(x[:,1]**2)<2, dtype='int')
# print(y)

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=233)

plt.scatter(x_train[:,0],x_train[:,1],c=y_train)
plt.show()

from sklearn.linear_model import LogisticRegression

clf = LogisticRegression()
clf.fit(x_train,y_train)

# 多项式逻辑回归
from sklearn.preprocessing import PolynomialFeatures
poly = PolynomialFeatures(degree=2)
poly.fit(x_train,y_train)
x2 = poly.fit_transform(x_train)
x2t = poly.transform(x_test)
clf.fit(x2, y_train)
print(f'训练集拟合率：{clf.score(x2, y_train)}, 测试集拟合率：{clf.score(x2t, y_test)}')

# 多分类问题  OVR 和 OVO代码实现
from sklearn import datasets
iris = datasets.load_iris()
x_iris = iris.data
y_iris = iris.target
x_train_iris, x_test_iris, y_train_iris, y_test_iris = train_test_split(x_iris, y_iris, test_size=0.3, random_state=666)

plt.scatter(x_train_iris[:,0],x_train_iris[:,1],c=y_train_iris)
plt.show()

from sklearn.multiclass import OneVsRestClassifier, OneVsOneClassifier
''' OVR '''
ovr = OneVsOneClassifier(clf)
ovr.fit(x_train_iris, y_train_iris)
print(f'OVR多分类拟合率：{ovr.score(x_test_iris, y_test_iris)}')

from sklearn.multiclass import OneVsOneClassifier
''' OVO '''
ovo = OneVsOneClassifier(clf)
ovo.fit(x_train_iris, y_train_iris)
print(f'OVO多分类拟合率: {ovo.score(x_test_iris, y_test_iris)}')