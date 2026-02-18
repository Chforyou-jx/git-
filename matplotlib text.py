import matplotlib.pyplot as plt
import numpy as np

x = np.linspace(-10, 10, 100)
y = x**2
y1 = np.sin(x)
y2 = np.cos(x)
plt.plot(x, y1, color='blue', label='sin(X)')
plt.plot(x, y2, color='red', label='cox(X)')
plt.plot(x, y, color='purple', linestyle=':', label='x^2')
plt.xlim(-5, 15)
plt.ylim(-2, 2)
# plt.axis([-5,15,-2,2]) 与上两行代码效果相同
plt.xlabel('My name is x')
plt.ylabel('My name is y')
plt.legend()
plt.title('Picture')
plt.show()

#离散
# plt.scatter(x, y)
# plt.scatter(x, y1)
# plt.scatter(x, y2)
# plt.show()

#正态分布
'''
x= np.random.normal(0,1,10000)
y = np.random.normal(0,1, 10000)
plt.scatter(x,y, alpha=0.5) # alpha:不透明度 1:不透明
plt.show()'''
