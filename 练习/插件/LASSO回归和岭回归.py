import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import warnings

warnings.filterwarnings('ignore')

data_url = "http://lib.stat.cmu.edu/datasets/boston"
raw_df = pd.read_csv(data_url, sep="\s+", skiprows=22, header=None)
data = np.hstack([raw_df.values[::2, :], raw_df.values[1::2, :2]])
target = raw_df.values[1::2, 2]

x = data[:,12]
y = target

x = x[y<50]
y = y[y<50]

# plt.scatter(x,y)
# plt.show()

# 拆分数据集
from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(x.reshape(-1,1), y, test_size=0.2, random_state=666)

# 多项式回归
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression

def Polynomial_Regression(degree):
    return Pipeline([
        ('poly', PolynomialFeatures(degree)),
        ('std_scaler', StandardScaler()),
        ('lin_reg', LinearRegression())
    ])

poly_reg = Polynomial_Regression(degree=20)  # 模型
poly_reg.fit(x_train, y_train)

from sklearn.metrics import mean_squared_error
y_predict = poly_reg.predict(x_test)
print(mean_squared_error(y_test, y_predict))

def show_plot(model):
    plt.scatter(x, y)
    x_plot = np.linspace(0, 40, 100).reshape(100, 1)
    y_plot = model.predict(x_plot)
    plt.plot(x_plot[:, 0], y_plot, c='r')
    plt.axis([0, 40, 0, 50])
    plt.show()

# show_plot(poly_reg)
# LASSO回归
from sklearn.linear_model import Lasso

def LASSOregression(degree,alpha):
    return Pipeline([
        ('poly', PolynomialFeatures(degree)),
        ('std_scaler', StandardScaler()),
        ('lasso_reg', Lasso(alpha=alpha))
    ])

lasso_reg = LASSOregression(degree=20, alpha=0.1)
lasso_reg.fit(x_train, y_train)
y_predict_lasso = lasso_reg.predict(x_test)
print(mean_squared_error(y_test, y_predict_lasso))

#show_plot(lasso_reg)

# 岭回归
from sklearn.linear_model import Ridge
from sklearn.linear_model import ridge_regression
def RidgeRegression(degree, alpha):
    return Pipeline([
        ('poly', PolynomialFeatures(degree)),
        ('std_scaler', StandardScaler()),
        ('ridge_reg', Ridge(alpha=alpha))
    ])


ridge_reg = RidgeRegression(degree=20, alpha=1)
ridge_reg.fit(x_train, y_train)
y_predict_ridge = ridge_reg.predict(x_test)
print(mean_squared_error(y_test, y_predict_ridge))
show_plot(ridge_reg)

