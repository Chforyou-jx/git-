import numpy as np
from matplotlib import pyplot as plt
from sklearn.datasets import load_iris

iris = load_iris()
x, y = iris.data, iris.target
# 二分类转换
y[y != 0] = 1

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=666)

logistic_regression = LogisticRegression()
logistic_regression.fit(x_train, y_train)
y_pred = logistic_regression.predict(x_test)

decision_scores = logistic_regression.decision_function(x_test)

from sklearn.metrics import precision_score
from sklearn.metrics import recall_score

precision_scores = []
recall_scores = []
thresholds = np.sort(decision_scores)
for threshold in thresholds:
    y_predict = np.array(decision_scores >= threshold).astype(int)
    precision = precision_score(y_test,y_predict)
    recall = recall_score(y_test,y_predict)
    precision_scores.append(precision)
    recall_scores.append(recall)

# 画图
plt.plot(thresholds,precision_scores,color='red',label='Precision')
plt.plot(thresholds,recall_scores,color='b',label='Rcall')
plt.legend()
plt.show()

'''PR曲线   Precision-Recall曲线'''
plt.plot(recall_scores,precision_scores)
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.show()

from sklearn.metrics import precision_recall_curve

precision_scores_1, recall_scores_1, thresholds_1 = precision_recall_curve(y_test,decision_scores)
#绘图
plt.plot(thresholds_1,precision_scores_1[:-1],color='red',label='Precision')
plt.plot(thresholds_1,recall_scores_1[:-1],color='b',label='Rcall')
plt.legend()
plt.show()

'''ROC曲线  Receiver Operation Characteristic Curve'''
from sklearn.metrics import roc_curve

fpr, tpr, thresholds = roc_curve(y_test,decision_scores)
#画图
plt.plot(fpr,tpr)
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.show()

'''AUC  area under the curve'''

from sklearn.metrics import roc_auc_score

aue = roc_auc_score(y_test,decision_scores)   # auc = 1