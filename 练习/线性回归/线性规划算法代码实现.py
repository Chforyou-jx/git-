import numpy as np
import pandas as pd
from sklearn import datasets
import matplotlib.pyplot as plt

import warnings
warnings.filterwarnings('ignore')

data_url = "http://lib.stat.cmu.edu/datasets/boston"
raw_df = pd.read_csv(data_url, sep="\s+", skiprows=22, header=None)
data = np.hstack([raw_df.values[::2, :], raw_df.values[1::2, :2]])
target = raw_df.values[1::2, 2]

x = data[:,5]
y = target

x = x[y<50]
y = y[y<50]

from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=233)

plt.scatter(x_train, y_train)
plt.show()

# 一元线性回归公式实现
def fit(x, y):
    a_up = np.sum((x-np.mean(x))*(y-np.mean(y)))
    a_bottom = np.sum((x-np.mean(x))**2)
    a = a_up/a_bottom
    b = np.mean(y) - a*np.mean(x)
    return a, b

a,b = fit(x_train, y_train)
print(a, b, '\n')

''' 训练集效果图像展示
plt.scatter(x_train, y_train)
plt.plot(x_train, a*x_train+b, c='r')
plt.show()
'''
''' 测试集效果图形展示
plt.scatter(x_test, y_test)
plt.plot(x_test, a*x_test+b, c='r')
plt.show()
'''

# sklearn 实现一元线性回归
from sklearn.linear_model import LinearRegression

lin_reg = LinearRegression()

lin_reg.fit(x_train.reshape(-1, 1), y_train)

y_predict = lin_reg.predict(x_test.reshape(-1, 1))

plt.scatter(x_test, y_test)
plt.plot(x_test, y_predict, c='r')
plt.show()

# sklearn 实现多元线性回归
X = data
Y = target

X = X[Y<50]
Y = Y[Y<50]

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.3, random_state=233)

lin_reg = LinearRegression()
lin_reg.fit(X_train, y_train)
print(lin_reg.score(X_test, y_test))

