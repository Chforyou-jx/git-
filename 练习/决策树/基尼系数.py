import numpy as np
import matplotlib.pyplot as plt

def entropy(p):
    return -(p*np.log2(p)+(1-p)*np.log2(1-p))

def gini(p):
    return 1 - p**2 - (1-p)**2

plot_x = np.linspace(0.001, 0.999, 100)
plt.plot(plot_x, entropy(plot_x), c='b')
plt.plot(plot_x, gini(plot_x), c='r')
plt.show()

# 数据集

from sklearn.datasets import load_iris

iris = load_iris()
x, y = iris.data[:, 1:3], iris.target

'''决策树'''
from sklearn.tree import DecisionTreeClassifier
clf = DecisionTreeClassifier(max_depth=2, criterion='gini')
clf.fit(x,y)

def decision_boundary_plot(X, y ,clf):
    axis_x1_min, axis_x1_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    axis_x2_min, axis_x2_max = X[:, 1].min() - 1, X[:, 1].max() + 1

    x1, x2 = np.meshgrid(np.arange(axis_x1_min, axis_x1_max, 0.01), np.arange(axis_x2_min, axis_x2_max, 0.01))
    z = clf.predict(np.c_[x1.ravel(), x2.ravel()])
    z = z.reshape(x1.shape)

    from matplotlib.colors import ListedColormap
    custom_cmap = ListedColormap(['#F5B9EF', '#FFFFFF', '#F9F9CB'])

    plt.contourf(x1, x2, z, cmap=custom_cmap)
    plt.scatter(X[:, 0], X[:, 1], c=y)
    plt.show()

decision_boundary_plot(x,y,clf)

from sklearn.tree import plot_tree
plot_tree(clf)
plt.show()

from collections import Counter
def calc_gini(y):
    # 计算基尼系数的函数
    counter =Counter(y)
    sum_gini = 1
    for i in counter:
        p = counter[i]/len(y)
        sum_gini -= (p**2)
    return sum_gini
print(calc_gini(y))

def split_dataset(x, y , dim, value):
    index_left = (x[:,dim] <= value)
    index_right = (x[:,dim] > value)
    return x[index_left],y[index_left],x[index_right],y[index_right]

def find_best_split(x, y):
    best_dim = 1
    best_value = -1
    best_gini = np.inf
    best_gini_left, best_gini_right = -1, -1
    for dim in range(x.shape[1]):
        sorted_index = np.argsort(x[:,dim])
        for i in range(x.shape[0] - 1):
            value_left, value_right = x[sorted_index[i],dim], x[sorted_index[i+1],dim]
            if value_left != value_right:
                value = (value_left + value_right)/2
                x_left,y_left,x_right,y_right = split_dataset(x,y,dim,value)
                gini_left,gini_right = calc_gini(y_left), calc_gini(y_right)
                gini = (len(x_left)*gini_left + len(x_right)*gini_right)/x.shape[0]
                if gini < best_gini:
                    best_dim = dim
                    best_value = value
                    best_gini = gini
                    best_gini_left, best_gini_right = gini_left, gini_right
    return best_dim, best_value, best_gini, best_gini_left, best_gini_right