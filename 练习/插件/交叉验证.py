import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_iris

iris = load_iris()
x = iris.data
y = iris.target

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=233, stratify=y)

# KNN超参数搜索
from sklearn.neighbors import KNeighborsClassifier

best_score = -1
best_n = -1
best_weight = -1
best_p = -1
for n in range(1,20):
    for weight in ['uniform', 'distance']:
        for p in range(1,7):
            neigh = KNeighborsClassifier(n_neighbors=n,
                                          weights=weight,
                                          p=p)
            neigh.fit(x_train, y_train)
            score = neigh.score(x_test, y_test)

            if score > best_score:
                best_score = score
                best_n = n
                best_weight = weight
                best_p = p

print("n_neighbors:", best_n)
print("weight:", best_weight)
print("p:", best_p)
print("score:", best_score)


# sklearn 超参数搜索
from sklearn.model_selection import GridSearchCV
params = {'n_neighbors': [n for n in range(1, 20)],
          'weights': ['uniform', 'distance'],
          'p': [p for p in range(1, 7)],
          }

grid = GridSearchCV(
    estimator=KNeighborsClassifier(),
    param_grid=params,
    n_jobs=-1,

)

grid.fit(x_train, y_train)
print(grid.best_params_)
# 交叉验证
from sklearn.model_selection import cross_val_score

neigh = KNeighborsClassifier()
cv_scores = cross_val_score(neigh, x_train, y_train, cv=5)
print(cv_scores)

best_score = -1
best_n = -1
best_weight = -1
best_p = -1
best_cv_scores = None
for n in range(1, 20):
    for weight in ['uniform', 'distance']:
        for p in range(1, 7):
            neigh = KNeighborsClassifier(n_neighbors=n,
                                          weights=weight,
                                          p=p)
            cv_scores = cross_val_score(neigh, x_train, y_train, cv=5)
            score = np.mean(cv_scores)

            if score > best_score:
                best_score = score
                best_n = n
                best_weight = weight
                best_p = p
                best_cv_scores = cv_scores

print("n_neighbors:", best_n)
print("weight:", best_weight)
print("p:", best_p)
print("score:", best_score)
print("best_cv_scores:", best_cv_scores)