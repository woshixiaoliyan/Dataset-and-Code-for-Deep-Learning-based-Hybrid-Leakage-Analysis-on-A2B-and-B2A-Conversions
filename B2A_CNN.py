import numpy as np
import matplotlib.pyplot as plt

# 加载数据文件
data = np.load('traces10_lA_data.npy')

# 提取第一行数据
first_row = data[0, :]

# 创建可视化图形
plt.figure(figsize=(10, 5))
plt.plot(first_row, label='Simulation Curve')
plt.title('Simulation Curve from First Row Data')
plt.xlabel('Time Step')
plt.ylabel('Amplitude')
plt.grid(True)
plt.legend()
plt.show()