from sklearn import datasets
import warnings
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import cross_val_score
from sklearn.neural_network import MLPClassifier
warnings.filterwarnings('ignore')

def model_selection(x,y,cv):

    knn = KNeighborsClassifier(n_neighbors=3)
    dt = DecisionTreeClassifier(max_depth=5)
    lr = Pipeline([
        ('poly', PolynomialFeatures(degree=2)),
        ('Log', LogisticRegression())
    ])
    print('knn_score:%f, dt_score:%f, lr_score:%f'%(
        np.mean(cross_val_score(knn, x, y, cv=cv)),
        np.mean(cross_val_score(dt, x, y, cv=cv)),
        np.mean(cross_val_score(lr, x, y, cv=cv))
    ))

dataset = datasets.load_digits()
x, y = dataset.data, dataset.target
cv = 5
# print(dataset.DESCR)  样本描述
model_selection(x, y, cv)