import numpy as np












# 1, 5, 9
# 0, 5, 1
# 4, 5, 6

# 1 0 4
# 5 5 5
# 9 1 6






if __name__ == '__main__': # 1x2 + 2x4 + 3x6 = 28
    x = np.array([1 for i in range(10)])
    print(x)
    x *= 5
    print(x)

