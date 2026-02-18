#线性回归决策边界
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

x, y = make_classification(n_samples=200,
                          n_features=2,
                          n_redundant=0,
                          n_classes=2,
                          n_clusters_per_class=1,
                          random_state=1024)

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=666)

clf = LogisticRegression()
clf.fit(x_train, y_train)

clf.score(x_train, y_train)

x1 = np.linspace(-4, 4, 1000)
x2 = (-clf.coef_[0][0] * x1 - clf.intercept_)/clf.coef_[0][1]

plt.scatter(x_train[:, 0], x_train[:, 1], c=y_train)
plt.scatter(x1, x2, c='b')
plt.show()

'''决策边界绘制函数'''
def decision_boundary_plot(X, y, clf):
    axis_x1_min, axis_x1_max = X[:, 0].min()-1, X[:, 0].max()+1
    axis_x2_min, axis_x2_max = X[:, 1].min()-1, X[:, 1].max()+1

    x1,x2 = np.meshgrid(np.arange(axis_x1_min, axis_x1_max, 0.01), np.arange(axis_x2_min, axis_x2_max, 0.01))
    z = clf.predict(np.c_[x1.ravel(), x2.ravel()])
    z = z.reshape(x1.shape)

    from matplotlib.colors import ListedColormap
    custom_cmap = ListedColormap(['#F5B9EF', '#FFFFFF', '#F9F9CB'])

    plt.contourf(x1, x2, z, cmap=custom_cmap)
    plt.scatter(X[:, 0], X[:, 1], c=y)
    plt.show()

decision_boundary_plot(x ,y ,clf)

# 三分类的决策边界
from sklearn import datasets
iris = datasets.load_iris()
x_i,y_i = iris.data[:, :2], iris.target

x_i_train, x_i_test, y_i_train, y_i_test = train_test_split(x_i, y_i, test_size=0.3, random_state=666)
clf.fit(x_i_train, y_i_train)
print(clf.score(x_i_train, y_i_train))

decision_boundary_plot(x_i_train, y_i_train, clf)

# 多项式逻辑回归的决策边界
np.random.seed(0)
x_zero = np.random.normal(0, 1, size=(200, 2))
y_zero = np.array((x_zero[:, 0]**2+x_zero[:, 1]**2) < 2, dtype='int')
x_zero_train, x_zero_test, y_zero_train, y_zero_test = train_test_split(x_zero, y_zero, train_size=0.7, random_state=666)

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import PolynomialFeatures

clf_pipe = Pipeline([
    ('std_scaler', StandardScaler()),
    ('poly', PolynomialFeatures(degree=2)),
    ('log_reg', LogisticRegression())
])
clf_pipe.fit(x_zero_train, y_zero_train)
print(clf_pipe.score(x_zero_train, y_zero_train))
decision_boundary_plot(x_zero, y_zero, clf_pipe)