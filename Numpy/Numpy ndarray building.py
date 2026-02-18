import numpy as np
import matplotlib.pyplot as plt
print([i for i in range(11)])
x = np.arange(11)
print(x)
print(x**2) #x*2也可以
print(np.sum(x**2))

a = np.array([1, 2, 3, 4, 5, 6])
A = np.array(
    [
        [1,2,3],
        [4,5,6]
    ]
)
print(a)
print(A)
print(a.ndim, A.ndim)
print(a.shape, A.shape)
print(a.size, A.size)
print(a.dtype, A.dtype)
#  np.ones() 创建全为1的数组/矩阵
print("***np.ones() 创建全为1的数组/矩阵***")
print(np.ones(8))
print(np.ones(8).dtype)
print(np.ones(shape=(3, 3)))
print(np.ones_like(A))
#  np.zeros() 创建全为0的数值/矩阵
print("***np.zeros() 创建全为0的数值/矩阵***")
print(np.zeros(8))
print(np.zeros(shape=(3, 3)))
print(np.zeros_like(A))
#  np.full()
print("***np.full()***")
print(np.full(8, 666))
print(np.full((2, 4), 666))
print(np.full_like(A, 666))

# np.empty
print("***np.empty***")
print(np.empty(8))
print(np.empty((2, 4)))
print(np.empty_like(A))

#  np.arange
print("***np.arange***")
print(np.arange(10))
print(np.arange(1, 10, 2))
print(np.arange(10).reshape(2, 5))

# np.linspace
print("***np.linspace***")
print(np.linspace(0, 10, 5))




# np.random
print("***np.random***")
print(np.random.random())  # 0到1之间的随机数
print(np.random.random(10))
print(np.random.random((2, 4)))

# np.rand(random)
print("***np.rand(random)***")
print(np.random.rand())
print(np.random.rand(5))
print(np.random.rand(2, 4))
print(np.random.rand(2, 3, 4))  #三维数组

# np.randint (random)
print("***np.randint (random)***")
print(np.random.randint(5))
print(np.random.randint(5, 10))
print(np.random.randint(5, 10, 8))
print(np.random.randint(5, 10,size=(2, 4)))

# np.seed (random)  随机生成数字相同
print("***np.seed(random)***")
np.random.seed(666)
print(np.random.randint(5, 10, size=(2, 4)))

# np.randn (random)
print("***np.randn(random)***")
print(np.random.randn(5))
print(np.random.randn(5, 4))

# normal 设置均值与方差
print("***np.random.normal***")
print(np.random.normal())
print(np.random.normal(10, 1000, 20))
print(np.random.normal(10, 1000, size=(4, 6)))

# uniform 生成均匀分布的随机数据
print("***np.random.uniform***")
print(np.random.uniform())
print(np.random.uniform(1, 5))
print(np.random.uniform(1, 5, (3, 4)))

# help(np.random.uniform)






