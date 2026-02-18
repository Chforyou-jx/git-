import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

data_url = "http://lib.stat.cmu.edu/datasets/boston"
raw_df = pd.read_csv(data_url, sep="\s+", skiprows=22, header=None)
data = np.hstack([raw_df.values[::2, :], raw_df.values[1::2, :2]])
target = raw_df.values[1::2, 2]

x = data[:, -1].reshape(-1, 1)
y = target.reshape(-1, 1)

from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=0)

plt.scatter(x_train, y_train)
plt.show()

from sklearn.linear_model import LinearRegression

lr = LinearRegression()
model = lr.fit(x_train, y_train)
y_pred = lr.predict(x_test)

plt.scatter(x_test, y_test, s=10)
plt.plot(x_test, y_pred, color='red')
plt.show()

# MSE (Mean Square Error)  均方误差
y_real = y_test
mse = np.sum((y_real - y_pred) ** 2) / len(y_real)
print(mse)

from sklearn.metrics import mean_squared_error
mean_squared_error(y_real, y_pred)
print(mean_squared_error(y_real, y_pred))

# RMSE Root Mean Square Error 均方根误差
rmse = np.sqrt(mse)
print(rmse)

from sklearn.metrics import root_mean_squared_error
root_mean_squared_error(y_real, y_pred)
print(root_mean_squared_error(y_real, y_pred))

# MAE Mean Absolute Error 平均绝对误差
mae = np.sum(np.abs(y_real - y_pred)) / len(y_real)
print(mae)

from sklearn.metrics import mean_absolute_error
mean_absolute_error(y_real, y_pred)
print(mean_absolute_error(y_real, y_pred))

# R^2
r2 = 1 - (np.sum((y_real - y_pred) ** 2))/(np.sum((y_real - np.mean(y_pred))**2))
print(r2)
# r2 = 1 - mse/np.var(y_real)

from sklearn.metrics import r2_score
r2_score(y_real, y_pred)

print(lr.score(x_test, y_test) == r2_score(y_real, y_pred))