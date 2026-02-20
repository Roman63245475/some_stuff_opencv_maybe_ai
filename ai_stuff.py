import numpy as np
import matplotlib.pyplot as plt


def act(x):
    return 0 if x < 0.5 else 1


def go(house, rock, attractive):
    x = np.array([house, rock, attractive])
    w11 = [0.3, 0.3, 0]
    w12 = [0.4, -0.5, 1]
    weights = np.array([w11, w12])  #матрица 2х3 (нейроны первого слоя)
    weights2 = np.array([-1, 1]) # веса для out нейрона-слоя

    sum_hidden = np.dot(weights, x) #вычисляем сумму на входах нейронов скрытого слоя
    print('значение сумм на нейронах скрытого слоя: '+str(sum_hidden))

    out_hidden = np.array([act(i) for i in sum_hidden])
    print('значения на выходах нейронов скрытого слоя: '+str(out_hidden))

    sum_end = np.dot(weights2, out_hidden)
    y = act(sum_end)
    print('выходное значение HC: '+str(y))
    return y


def distribution():
    n = 5
    x1 = np.random.random(n)
    x2 = x1 + [np.random.randint(10) / 10 for i in range(n)]
    c1 = [x1, x2]

    x1 = np.random.random(n)
    x2 = x1 - [np.random.randint(10) / 10 for i in range(n)] - 0.1
    c2 = [x1, x2]

    f = [0, 1]

    w = np.array([-0.3, 0.3])
    for i in range(n):
        x = np.array([c2[0][i], c2[1][i]])
        y = np.dot(w, x)
        if y >= 0:
            print('класс c1')
        else:
            print('класс c2')

    plt.scatter(c1[0][:], c1[1][:], s=10, c='red')
    plt.scatter(c2[0][:], c2[1][:], s=10, c='blue')
    plt.plot(f)
    plt.grid(True)
    plt.show()
if __name__ == '__main__':
    distribution()

