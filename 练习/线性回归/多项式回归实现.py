import numpy as np
import matplotlib.pyplot as plt

x = np.random.uniform(-4, 2, size=(100))
y = 2*x**2 + 4*x +3 + np.random.randn(100)
X = x.reshape(-1, 1)

plt.scatter(X, y)
plt.show()

# 线性回归
from sklearn.linear_model import LinearRegression
linear_regression = LinearRegression()
linear_regression.fit(X, y)

y_predict = linear_regression.predict(X)

plt.scatter(X, y)
plt.plot(X, y_predict, color='red')
plt.show()

# 多项式回归
x_new = np.hstack([X, X**2])
linear_regression_new = LinearRegression()
linear_regression_new.fit(x_new, y)

y_predict_new = linear_regression_new.predict(x_new)

plt.scatter(x, y)
plt.plot(np.sort(x), y_predict_new[np.argsort(x)], color='red')
plt.show()

# sklearn 中的 PolynomialFeatures 预处理数据
from sklearn.preprocessing import PolynomialFeatures
poly_features = PolynomialFeatures(degree=2)
x_poly = poly_features.fit_transform(X)
print(x_poly[:,5])

lr = LinearRegression()
lr.fit(x_poly, y)
y_p = lr.predict(x_poly)

plt.scatter(x, y)
plt.plot(np.sort(x), y_p[np.argsort(x)], color='red')
plt.show()