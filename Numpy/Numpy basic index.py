import numpy as np
import copy
a = np.arange(10)
A = np.arange(20).reshape(4, 5)
print(a)
print(A)
print(a[0])
print(a[-1])
print(a[:5])
print(a[2::2])
print(a[::-1])

print(A[0, 2])
print(A[0, :] == A[0])
print(A[:, 0])
print(A[:2, :4])

X = A[:2, :3]
print(X)
X[0, 0] = 666
print(X)
print(A)

B = np.arange(20).reshape(4,5)
Y = B[:2, :3].copy()
Y[0, 0] = 666
print(Y)
print(B)

#数组合并
Q = np.arange(12).reshape(3, 4)
q = np.array([6, 6, 6, 6])

Q_q = np.concatenate((Q, q.reshape(1, 4)))
print(Q_q)
Q_q_ = np.vstack((Q, q))
print(Q_q_)

P = np.full((3, 2), 666)
Q_P = np.hstack((Q, P))
print(Q_P)
Q_P_ = np.concatenate((Q, P), axis=1)
print(Q_P_)

#数组拆分
Qchai1,Qchai2 = np.split(Q, [-1], axis=0)
print(Qchai1, "\n", Qchai2)
Qchai3,Qchai4 = np.split(Q, [-1], axis=1)
print(Qchai3, "\n", Qchai4)
Q_chai_v = np.vsplit(Q, [2]) #[0:2] [2:]
print(Q_chai_v)
Q_chai_h1, Q_chai_h2, Q_chai_h3 = np.hsplit(Q, [1, 3]) # [0:1] [1:3] [3:]
print(Q_chai_h1, "\n", Q_chai_h2, "\n", Q_chai_h3)


U_ion = np.arange(0.5, 10.5, 0.5).reshape(4, 5)
# 绝对值
np.abs(U_ion)
# 开方
np.sqrt(U_ion)
# 平方
np.square(U_ion)
# e的（）次方
np.exp(U_ion)
# log()
np.log(U_ion)
# log2()
np.log2(U_ion)
# 向上取整
np.ceil(U_ion)
# 向下取整
np.floor(U_ion)
# 四舍五入
np.round(U_ion)
# 三角函数 sinx cosx tanx arcsinx arccosx arctanx
np.sin(U_ion)
np.cos(U_ion)
np.tan(U_ion)

Fage = np.linspace(10, 40, 4).reshape(2, 2)
Gage = np.linspace(1, 4, 4).reshape(2, 2)
print(Fage, Gage)
Fage + Gage
Fage - Gage
Fage * Gage  # 哈达马积 逐个相乘
Fage.dot(Gage)  # 矩阵乘法
Fage / Gage
print(Fage.T) # 矩阵转置
np.transpose(Fage) # 矩阵转置

# 求矩阵的逆矩阵
Fage_1 = np.linalg.inv(Fage)
print(Fage_1)
# 求矩阵的行列式
np.linalg.det(Fage)
# 求矩阵的特征向量
eigenvalues, eigenvectors = np.linalg.eig(Fage)
print(eigenvalues, "\n", eigenvectors)