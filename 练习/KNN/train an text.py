import numpy as np
from matplotlib import pyplot as plt
from sklearn.datasets import make_blobs

x,y = make_blobs(
    n_samples=300,
    n_features=2,
    centers=3,
    cluster_std=1,
    center_box=(-10, 10),
    random_state=233,
    return_centers = False,
)

plt.scatter(x[:, 0], x[:, 1], c=y, s=15)
plt.show()


index = np.arange(20)
np.random.shuffle(index) #打乱数据

np.random.permutation(20)


np.random.seed(233)
shuffle = np.random.permutation(len(x))

train_size = 0.7

def qw_train_test_split(x,y,train_size=0.7,random_state=None):
    # 拆分函数
    if random_state :
        np.random.seed(random_state)
    shuffle = np.random.permutation(len(x))
    train_index = shuffle[:int(len(x)*train_size)]
    test_index = shuffle[int(len(x)*train_size):]
    return x[train_index],x[test_index],y[train_index],y[test_index]
x_train, x_test,y_train,y_test = qw_train_test_split(x, y, train_size=0.7, random_state=233)
# 画出数据集
plt.scatter(x_train[:, 0], x_train[:, 1], c=y_train, s=15)
plt.scatter(x_test[:, 0], x_test[:, 1], c=y_test, s=15)


# skelearn 划分数据集
from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(x, y, train_size=0.7, random_state=233)

from collections import Counter
