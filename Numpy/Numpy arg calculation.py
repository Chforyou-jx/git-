import numpy as np

X = np.random.normal(0.1, size=10000)

np.min(X)# 返回最小值
np.argmin(X)# 返回最小值的索引
np.max(X)# 返回最大值
np.argmax(X)# 返回最大值的索引

# 排序
Y = np.arange(0, 10)
#打乱循序
np.random.shuffle(Y)
#排序
np.sort(Y)
print(np.sort(Y))
print(Y[::-1])# 反转

Z = np.arange(0, 10)
np.random.shuffle(Z)
np.argsort(Z) # 输出的为排序后各位置的数值在未排序前的数组里的索引

# 部分排序
print(np.partition(Z, 5))

print(np.argpartition(Z, 5)) # 索引

'''高维情况'''
z = np.random.randint(10, size=(5, 5))
np.sort(z) # 默认为行排序,左小右大
np.argsort(z, axis=1) #按列排序
np.partition(z, 2, axis=1)# 以2为分界点，按列排序
np.argpartition(z, 2, axis=1) #索引


A = np.arange(1, 11)

index1 = [2, 5, 8]
A_a1 = A[index1]
print(A_a1)

index2 = np.array([[1,3,5],[2,4,6]])
A_a2 = A[index2]
print(A_a2)

#二维情况
B = np.arange(10).reshape(2, -1)
row = np.array([0, 1, 0])
col = np.array([0, 2, 4])
B_b1 = B[row,col]
print(B_b1)
B_b2 = B[0, col]
print(B_b2)
B_b3 = B[row, :2]
print(B_b3)
coll = [True,False,True,False,True]
B_b4 = B[0, col]
print(B_b4)
# 比较
POI = np.array([0,1,2,3,4,5,6,7,8,9])
print(POI < 5)
print(POI >= 2)
print(POI != 2)
print(POI**2 == 9)
#二维数组一样操作
print(POI[POI < 5])
print(POI[POI % 2 == 0])

np.any(POI > 5) # 是否存在大于5的数
np.all(POI < 11) # 数组的数字是否都小于11
print((POI<5) & (POI>2))