import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

data_url = "http://lib.stat.cmu.edu/datasets/boston"
raw_df = pd.read_csv(data_url, sep="\s+", skiprows=22, header=None)
boston_data = np.hstack([raw_df.values[::2, :], raw_df.values[1::2, :2]])
boston_target = raw_df.values[1::2, 2]
x, y = boston_data, boston_target
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=233)

from sklearn.tree import DecisionTreeRegressor
reg = DecisionTreeRegressor()
reg.fit(x_train, y_train)
print(reg.score(x_test,y_test))
print(reg.score(x_train,y_train))

'''绘制学习曲线'''
from sklearn.metrics import r2_score
plt.rcParams["figure.figsize"] = [12, 8]
max_depth = [2, 5, 10, 20]
for i, depth in enumerate(max_depth):
    reg = DecisionTreeRegressor(max_depth=depth)
    train_error, test_error = [], []

    for k in range(len(x_train)):
        reg.fit(x_train[:k+1], y_train[:k+1])

        y_train_pred = reg.predict(x_train[:k+1])
        train_error.append(r2_score(y_train[:k+1], y_train_pred))

        y_test_pred = reg.predict(x_test)
        test_error.append(r2_score(y_test,y_test_pred))
    plt.subplot(2, 2, i + 1)
    plt.title("Depth:{0}".format(depth))
    plt.ylim(0, 1.1)
    plt.plot([k + 1 for k in range(len(x_train))], train_error, color='red', label="train")
    plt.plot([k + 1 for k in range(len(x_train))], test_error, color='purple', label="test")
    plt.legend()
plt.show()

# 网格搜索
from sklearn.model_selection import GridSearchCV

params = {
    'max_depth': [n for n in range(2, 15)],
    'min_samples_leaf': [sn for sn in range(3, 20)],
}

grid = GridSearchCV(DecisionTreeRegressor(), params, n_jobs=-1)
grid.fit(x_train, y_train)
print(grid.best_params_)
print(grid.best_score_)
reg = grid.best_estimator_
reg.fit(x_test,y_test)
print(reg.score(x_test,y_test))