import random

import numpy as np
import matplotlib.pyplot as plt

w, b = 1.8, 2.5

random.seed(0)
x = np.random.rand(100)*4 - 2
noise = np.random.rand(100)/3
y = w*x + noise + b

x = x.reshape(-1, 1)

# plt.scatter(x, y)
# plt.show()

'''sklearn 中的神经网络'''
from sklearn.neural_network import MLPRegressor
reg = MLPRegressor(random_state=233,
                   hidden_layer_sizes=(1,),
                   activation='identity',
                   learning_rate_init=0.01,
                   )
reg.fit(x,y)
print(reg.score(x,y))
y_pred = reg.predict(x)
# 画图
plt.scatter(x, y)
plt.plot(x,y_pred,c='r')
plt.show()
# 神经网络中参数
w1, w2 = np.array(reg.coefs_).reshape(-1)
b1, b2 = np.array(reg.intercepts_).reshape(-1)
print(w1, w2, b1, b2)
print(w1 * w2, w2 * b1 + b2)
'''反向传播权重更新  手动实现'''
w1, b1, w2, b2 = np.random.rand(4)

y_real = y.reshape(-1,1)
lr = 0.01
for i in range(100):
    # 正向传播
    y1 = w1 * x + b1
    y_pred = w2 * y1 + b2
    loss = ((y_real - y_pred)**2)/2

    # 反向传播
    dy = y_pred - y_real
    dy1 = dy * w2

    dw1 = np.mean(x * dy1)
    dw2 = np.mean(y1 * dy)
    db1 = np.mean(dy1)
    db2 = np.mean(dy)

    w1 -= lr * dw1
    w2 -= lr * dw2
    b1 -= lr * db1
    b2 -= lr * db2

print(w1, b1, w2, b2)
y_pred = w2 * (w1 * x + b1) + b2
print(y_pred)

