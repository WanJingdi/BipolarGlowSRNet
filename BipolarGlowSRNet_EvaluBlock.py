import os
import random

###########u_t 不添加到 totalloss 损失函数形式与原始PINNs相同##############
###########不收敛，每次随机结果不一#############################

import torch
import torch.nn as nn
import numpy as np
from numpy import genfromtxt
import time
import matplotlib.pyplot as plt
import scipy.io
from collections import OrderedDict
from pyDOE import lhs
from scipy.interpolate import griddata
from mpl_toolkits.axes_grid1 import make_axes_locatable
import matplotlib.gridspec as gridspec
from itertools import product, combinations
import pandas as pd
from torch.utils.data import Dataset, DataLoader, TensorDataset
import scipy.stats as stats

os.environ['CUDA_VISIBLE_DEVICES']='0'
np.random.seed(1234)
torch.cuda.manual_seed_all(1234)
torch.manual_seed(1234)
device = torch.device('cuda')

# 自定义第一个神经网络
class Net1(nn.Module):
    def __init__(self, layers_1):
        super(Net1, self).__init__()

        self.depth = len(layers_1) - 1  # 深度是10-1为9
        self.activation = nn.ELU

        layers_list = list()

        for i in range(self.depth - 1):
            layers_list.append(
                ('layer_%d' % i, nn.Linear(layers_1[i], layers_1[i + 1]))  # 把每一层都加到list中
            )
            layers_list.append(
                ('activation_%d' % i, self.activation())  # 每一层都加激活函数Tanh
            )
        layers_list.append(
            ('layer_%d' % (self.depth - 1), nn.Linear(layers_1[-2], layers_1[-1]))  # 最后线性输出
        )
        layerDict = OrderedDict(layers_list)  # 用有序字典

        self.layers = nn.Sequential(layerDict)  # 用Sequential容器做一个网络

    def forward(self, I1, I2):
        U1U2 = self.layers(torch.cat([I1, I2], dim=1))
        U1 = U1U2[:,0]
        U2 = U1U2[:,1]
        return U1, U2

class PESnet():
    def __init__(self, U1U2QI1I2_data, Power):
        self.layers_1 = layers_1
        self.net_1 = Net1(layers_1).to(device)
        # self.net_1.load_state_dict(torch.load("PSEnet4111.pth"))
        self.optimizer = torch.optim.LBFGS(
            self.net_1.parameters(),
            lr=1.0,
            max_iter=500000,
            max_eval=500000,
            history_size=50,
            tolerance_grad=1e-5,
            tolerance_change=1.0 * np.finfo(float).eps,
            line_search_fn="strong_wolfe"
        )
        self.optimizer_Adam = torch.optim.Adam(self.net_1.parameters(), lr=1e-3)
        self.iter = 0

        self.U1 = torch.tensor(U1U2QI1I2_data[:, 0:1], requires_grad=True).float().to(device)
        self.U2 = torch.tensor(U1U2QI1I2_data[:, 1:2], requires_grad=True).float().to(device)
        self.Q = torch.tensor(U1U2QI1I2_data[:, 2:3], requires_grad=True).float().to(device)
        self.I1 = torch.tensor(U1U2QI1I2_data[:, 3:4], requires_grad=True).float().to(device)
        self.I2 = torch.tensor(U1U2QI1I2_data[:, 4:5], requires_grad=True).float().to(device)
        self.Power = torch.tensor(Power, requires_grad=True).float().to(device)

    def net_P(self,I1, I2):
        U1, U2 = self.net_1(I1, I2)

        return U1, U2

    def closure(self):
        self.optimizer.zero_grad()
        self.U1_pred, self.U2_pred = self.net_P(self.I1, self.I2)
        loss_U1 = torch.mean((self.U1 - self.U1_pred) ** 2)
        loss_U2 = torch.mean((self.U2 - self.U2_pred) ** 2)
        total_loss = loss_U1 + loss_U2
        self.iter += 1
        if self.iter % 10 == 0:
            print(
                'It: %d, total_loss: %.5e, loss_U1: %.5e, loss_U2: %.5e' %
                (
                    self.iter,
                    total_loss.item(),
                    loss_U1.item(),
                    loss_U2.item()

                )
            )

        total_loss.backward()
        return total_loss

    def train(self, nIter):
        self.net_1.train()
        for epoch in range(nIter):
            self.U1_pred, self.U2_pred = self.net_P(self.I1, self.I2)
            loss_U1 = torch.mean((self.U1 - self.U1_pred) ** 2)
            loss_U2 = torch.mean((self.U2 - self.U2_pred) ** 2)
            total_loss = loss_U1 + loss_U2
            self.optimizer_Adam.zero_grad()
            total_loss.backward()
            self.optimizer_Adam.step()

            if epoch % 10 == 0:
                print(
                    'It: %d, total_loss: %.5e, loss_U1: %.5e, loss_U2: %.5e' %
                    (
                        self.iter,
                        total_loss.item(),
                        loss_U1.item(),
                        loss_U2.item()

                    )
                )
        self.optimizer.step(closure=self.closure)
        print('End')
        torch.save(self.net_1.state_dict(), "Evaluation_block.pth")


    def predict_P(self,I1_star, I2_star):
        self.I1 = torch.tensor(I1_star, requires_grad=True).float().to(device)
        self.I2 = torch.tensor(I2_star, requires_grad=True).float().to(device)  # 将t分离出来
        self.net_1.eval()  # 设置predict模式
        U1_star, U2_star= self.net_P(self.I1, self.I2)

        U1_star = U1_star.detach().cpu().numpy()
        U2_star = U2_star.detach().cpu().numpy()

        return U1_star, U2_star




np.set_printoptions(precision=20)
layers_1 = [2, 20, 20, 20, 20, 20, 2]

array_final = np.load('BiploarGlow_data.npy')


Keeper_current = array_final[:,2:3]
Keeper_voltage = array_final[:,0:1]
Extract_current = array_final[:,3:4]
Extract_voltage = array_final[:,1:2]

Power = Extract_current /(((Extract_voltage * Extract_current) + (Keeper_current * Keeper_voltage)))
extrater_plot = []
for i in range(len(Keeper_voltage)):
    if  Keeper_current[i]>0.014 or Extract_current[i]>0.013 or Keeper_current[i]<0.013 or Extract_current[i]<0.005:
        extrater_plot.append(i)

Extract_voltage = np.delete(Extract_voltage, extrater_plot, axis=0)
Keeper_voltage = np.delete(Keeper_voltage, extrater_plot, axis=0)
Keeper_current = np.delete(Keeper_current, extrater_plot, axis=0)
Extract_current = np.delete(Extract_current, extrater_plot, axis=0)
Power = np.delete(Power, extrater_plot, axis=0)
Keeper_voltage_max = max(Keeper_voltage)
Extract_voltage_max = max(Extract_voltage)
Keeper_voltage_min = min(Keeper_voltage)
Extract_voltage_min = min(Extract_voltage)

voltage_max = float(max(Keeper_voltage_max, Extract_voltage_max))
Keeper_current_max = max(Keeper_current)
Extract_current_max = max(Extract_current)
Keeper_current_min = min(Keeper_current)
Extract_current_min = min(Extract_current)

current_max = float(max(Keeper_current_max, Extract_current_max))
P_max = max(Power)

Keeper_current = np.array([i/current_max for i in Keeper_current])
Extract_current = np.array([i/current_max for i in Extract_current])
Keeper_voltage = np.array([i * P_max  for i in Keeper_voltage])
Extract_voltage = np.array([i* P_max  for i in Extract_voltage])
Power = np.array([i/P_max  for i in Power])
Keeper_current = np.array(Keeper_current)
Extract_current = np.array(Extract_current)
Keeper_voltage = np.array(Keeper_voltage)
Extract_voltage = np.array(Extract_voltage)
Power = np.array(Power)


Keeper_voltage = Keeper_voltage.flatten()[:, None]
Keeper_current = Keeper_current.flatten()[:, None]
Extract_voltage = Extract_voltage.flatten()[:,None]
Extract_current = Extract_current.flatten()[:,None]
Power = Power.flatten()[:,None]

Q = []
for _ in range(int(len(Extract_current))):
    Q.append(4)
Q = np.array(Q).flatten()[:, None]
data = np.hstack((Keeper_voltage, Extract_voltage, Q, Keeper_current, Extract_current, Power))

sorted_indices = np.lexsort((data[:, 4], data[:, 3]))

# 按排序索引重新排列 data
sorted_data = data[sorted_indices]

# 如果需要覆盖原 data，可直接赋值：
data = sorted_data

Power = data[:,5][:, None]
# np.save('smalltest_data',array_final)
N_f = 1000000
U1U2Q = np.hstack((Keeper_voltage, Extract_voltage, Q))
I1I2 = np.hstack((Keeper_current, Extract_current))
lb_i = I1I2.min(0)
ub_i = I1I2.max(0)
lb = U1U2Q.min(0)
ub = U1U2Q.max(0)

test_indices = []
train_indices = []

# 数据总行数
total_rows = 891
# 每个块的大小
block_size = 81

# 遍历每个块
for i in range(0, total_rows, block_size):
    # 取出当前块的全局索引
    current_block = np.arange(i, min(i + block_size, total_rows))

    # 块内偶数行（第0, 2, 4,...行，索引为0, 2, 4,...）
    even_rows = current_block[::2]
    # 块内奇数行（第1, 3, 5,...行，索引为1, 3, 5,...）
    odd_rows = current_block[1::2]

    # 添加到对应的列表
    train_indices.extend(even_rows)
    test_indices.extend(odd_rows)

# 转换为numpy数组
test_indices = np.array(test_indices)
train_indices = np.array(train_indices)

data_test = data[test_indices]
data = data[train_indices]
Power_test = Power[test_indices]
Power = Power[train_indices]



model = PESnet(data, Power)
model.train(0)


Keeper_current_plot = data[:,3]
Extract_current_plot = data[:,4]
Keeper_voltage_plot = data[:,0]
Extract_voltage_plot = data[:,1]
Power_plot = data[:,2]
Keeper_current_plot = np.array([i * current_max for i in Keeper_current_plot])
Extract_current_plot = np.array([i* current_max for i in Extract_current_plot])
Keeper_voltage_plot = np.array([i / P_max  for i in Keeper_voltage_plot])
Extract_voltage_plot = np.array([i / P_max  for i in Extract_voltage_plot])
Power_plot = np.array([i * P_max  for i in Power_plot])



#######################################################################
U1_pred, U2_pred = model.predict_P(data_test[:,3:4],data_test[:,4:5])

error_U1 = np.linalg.norm(data_test[:,0][:,None] - U1_pred, 2) / np.linalg.norm(data_test[:,0][:,None], 2)
error_U2 = np.linalg.norm(data_test[:,1][:,None] - U2_pred, 2) / np.linalg.norm(data_test[:,1][:,None], 2)

print('Error Keeper_voltage: %f' % (error_U1))
print('Error Extract_voltage: %f' % (error_U2))


Keeper_voltage_batch_test_pearsonr = data_test[:,0]
Extract_voltage_batch_test_pearsonr = data_test[:,1]
K_U_error_pearsonr = U1_pred
E_U_error_pearsonr = U2_pred

Keeper_voltage_test ,_= stats.pearsonr(Keeper_voltage_batch_test_pearsonr,K_U_error_pearsonr)
Extract_voltage_test,_ = stats.pearsonr(Extract_voltage_batch_test_pearsonr,E_U_error_pearsonr)
print('Keeper_voltage_test: %f' % (Keeper_voltage_test))
print('Extract_voltage_test: %f' % (Extract_voltage_test))




E_U_HG =  np.array([i / P_max  for i in U2_pred])
K_U_HG =  np.array([i / P_max  for i in U1_pred])

Keeper_voltage_bicubic_plot  = data_test[:,0][:,None]
Extract_voltage_bicubic_plot = data_test[:,1][:,None]

Extract_voltage_bicubic_plot =  np.array([i / P_max  for i in Extract_voltage_bicubic_plot])
Keeper_voltage_bicubic_plot =  np.array([i / P_max  for i in Keeper_voltage_bicubic_plot])


relative_error_BiC_KU = np.abs(K_U_HG - Keeper_voltage_bicubic_plot) / np.abs(voltage_max)
relative_error_BIC_EU = np.abs(E_U_HG - Extract_voltage_bicubic_plot) / np.abs(voltage_max)


df_relative_error_BiC_KU = pd.DataFrame(relative_error_BiC_KU)
df_relative_error_BiC_KU.to_csv('relative_error_FCN_KU.csv', index=False, header=False)
df_relative_error_BIC_EU = pd.DataFrame(relative_error_BIC_EU)
df_relative_error_BIC_EU.to_csv('relative_error_FCN_EU.csv', index=False, header=False)