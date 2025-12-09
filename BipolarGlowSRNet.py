import pickle
import torch
import torch.nn as nn
import numpy as np
import time
import matplotlib.pyplot as plt
from pyDOE import lhs
from PIL import Image
import scipy.io
from collections import OrderedDict
from scipy.interpolate import griddata
from mpl_toolkits.axes_grid1 import make_axes_locatable
import matplotlib.gridspec as gridspec
from collections import Counter
import scipy.stats as stats

np.random.seed(1234)
torch.cuda.manual_seed_all(1234)
torch.manual_seed(1234)
device = torch.device('cuda')
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
##########################################################################################
##########################################################################################
##########################################################################################
##########################################################################################
##########################################################################################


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
        P = self.layers(torch.cat([I1, I2], dim=1))

        return P

class PESnet():
    def __init__(self, U1U2QI1I2_data, Power):
        self.layers_1 = layers_1
        self.net_1 = Net1(layers_1).to(device)
        self.net_1.load_state_dict(torch.load("Evaluation_block.pth"))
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
        self.optimizer_Adam = torch.optim.Adam(self.net_1.parameters(), lr=1e-6)
        self.iter = 0

        self.U1 = torch.tensor(U1U2QI1I2_data[:, 0:1], requires_grad=True).float().to(device)
        self.U2 = torch.tensor(U1U2QI1I2_data[:, 1:2], requires_grad=True).float().to(device)
        self.Q = torch.tensor(U1U2QI1I2_data[:, 2:3], requires_grad=True).float().to(device)
        self.I1 = torch.tensor(U1U2QI1I2_data[:, 3:4], requires_grad=True).float().to(device)
        self.I2 = torch.tensor(U1U2QI1I2_data[:, 4:5], requires_grad=True).float().to(device)
        self.Power = torch.tensor(Power, requires_grad=True).float().to(device)

    def net_P(self,I1, I2):
        P = self.net_1(I1, I2)

        return P


    def closure(self):
        self.optimizer.zero_grad()
        self.P_pred = self.net_P(self.I1, self.I2)
        loss_P = torch.mean((self.Power - self.P_pred) ** 2)

        total_loss = loss_P
        self.iter += 1
        if self.iter % 10 == 0:
            print(
                'It: %d, total_loss: %.5e' %
                (
                    self.iter,
                    total_loss.item(),

                )
            )

        total_loss.backward()
        return total_loss

    def train(self, nIter):
        self.net_1.train()
        for epoch in range(nIter):
            self.P_pred = self.net_P( self.I1, self.I2)
            loss_P = torch.mean((self.Power - self.P_pred) ** 2)
            total_loss = loss_P
            self.optimizer_Adam.zero_grad()
            total_loss.backward()
            self.optimizer_Adam.step()

            if epoch % 10 == 0:
                print(
                    'Epoch: %d, total_loss: %.5e' %
                    (
                        epoch,
                        total_loss.item(),

                    )
                )
        self.optimizer.step(closure=self.closure)
        print('End')
        # torch.save(self.net_1.state_dict(), "PSEnet1.pth")


    def predict_P(self,I1_star, I2_star):
        self.I1 = torch.tensor(I1_star, requires_grad=True).float().to(device)
        self.I2 = torch.tensor(I2_star, requires_grad=True).float().to(device)  # 将t分离出来
        # self.net_1.eval()  # 设置predict模式
        P_star= self.net_P(self.I1, self.I2)

        P_star = P_star.detach().cpu().numpy()

        return P_star

##########################################################################################
##########################################################################################
##########################################################################################
##########################################################################################
##########################################################################################


class SRCNN(nn.Module):
    def __init__(self, num_channels=2):
        super(SRCNN, self).__init__()
        # 第一层：输入通道 -> 64
        self.conv1 = nn.Conv2d(num_channels, 64, kernel_size=9, padding=9 // 2, padding_mode='replicate')
        # 新增第二层：64 -> 64
        self.conv2 = nn.Conv2d(64, 64, kernel_size=5, padding=5 // 2, padding_mode='replicate')
        # 新增第三层：64 -> 64
        self.conv3 = nn.Conv2d(64, 64, kernel_size=5, padding=5 // 2, padding_mode='replicate')
        # 第四层：64 -> 32
        self.conv4 = nn.Conv2d(64, 32, kernel_size=5, padding=5 // 2, padding_mode='replicate')
        # 新增第五层：32 -> 32
        self.conv5 = nn.Conv2d(32, 32, kernel_size=5, padding=5 // 2, padding_mode='replicate')
        # 输出层：32 -> 输入通道
        self.conv_out = nn.Conv2d(32, num_channels, kernel_size=5, padding=5 // 2, padding_mode='replicate')

        self.activation = nn.ReLU(inplace=True)
        # self.activation = nn.Sigmoid()

    def forward(self, x):
        x = self.activation(self.conv1(x))
        x = self.activation(self.conv2(x))
        x = self.activation(self.conv3(x))
        x = self.activation(self.conv4(x))
        x = self.activation(self.conv5(x))
        x = self.conv_out(x)  # 输出层不使用激活函数
        return x

class PESPSCNN():
    def __init__(self, E_u, K_u, Pt_HG, K_I_HG, E_I_HG, Keeper_voltage_batch, Extract_voltage_batch):

        #边界条件
        self.E_u = torch.tensor(E_u, requires_grad=False).float().to(device)
        self.K_u = torch.tensor(K_u, requires_grad=False).float().to(device)



        self.Pt_HG = torch.tensor(Pt_HG, requires_grad=False).float().to(device)
        self.K_I_HG = torch.tensor(K_I_HG, requires_grad=False).float().to(device)
        self.E_I_HG = torch.tensor(E_I_HG, requires_grad=False).float().to(device)
        self.SRCNN = SRCNN().to(device)
        self.optimizer = torch.optim.Adam(self.SRCNN.parameters(), lr=1e-5)
        # self.scheduler = torch.optim.lr_scheduler.ExponentialLR(self.optimizer, gamma=0.9998)
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=5000, gamma=0.7)
        self.Keeper_voltage_batch = torch.tensor(Keeper_voltage_batch).float().to(device)
        self.Extract_voltage_batch = torch.tensor(Extract_voltage_batch).float().to(device)
        self.iter = 0
        # self.SRCNN.load_state_dict(torch.load("PESPSCNN_4111.pth"))
    def net_u(self, E_u_bic, K_u_bic):
        E_u_bic = E_u_bic.unsqueeze(dim=0)
        K_u_bic = K_u_bic.unsqueeze(dim=0)
        E_K_U = torch.cat([E_u_bic, K_u_bic], dim=0)
        E_K_U = E_K_U.unsqueeze(dim=0)

        u = self.SRCNN(E_K_U)
        E_u_HG = u[:,0,:,:].squeeze(dim=0).squeeze(dim=0)
        K_u_HG = u[:,1,:,:].squeeze(dim=0).squeeze(dim=0)

        return E_u_HG, K_u_HG

    def net_P(self, E_u_bic, K_u_bic, K_I_HG, E_I_HG):
        E_u_HG, K_u_HG = self.net_u(E_u_bic, K_u_bic)
        Pt_HG = E_I_HG /(((E_u_HG * E_I_HG) + (K_I_HG * K_u_HG)))

        # E_u_HG = E_u_HG.detach().cpu().numpy()
        # K_u_HG = K_u_HG.detach().cpu().numpy()
        condition_X = torch.tensor(np.linspace(0, 160, 11)).to(device).long()
        condition_Y = torch.tensor(np.linspace(0, 640, 41)).to(device).long()

        K_U_error = K_u_HG[condition_X, :]
        K_U_error = K_U_error[:, condition_Y]
        E_U_error = E_u_HG[condition_X, :]
        E_U_error = E_U_error[:, condition_Y]


        return  Pt_HG, K_U_error, E_U_error

    def train(self, nIter):
        self.SRCNN.train()
        for epoch in range(nIter):
            self.Pt_HG_pred, self.error_Keeper_voltage, self.error_Extract_voltage = self.net_P( self.E_u, self.K_u, self.K_I_HG, self.E_I_HG)
            loss_P = torch.mean((self.Pt_HG - self.Pt_HG_pred) ** 2)
            loss_K = torch.mean((self.Keeper_voltage_batch - self.error_Keeper_voltage) ** 2)
            loss_E = torch.mean((self.Extract_voltage_batch - self.error_Extract_voltage) ** 2)
            total_loss =  9 *  loss_P +  loss_K +  loss_E
            # total_loss = loss_P
            self.optimizer.zero_grad()
            total_loss.backward()
            self.optimizer.step()
            self.scheduler.step()


            ############################################


            if epoch % 100 == 0:
                print(
                    'Epoch: %d, total_loss: %.5e, lr: %.5e, error_K: %.5e, error_E: %.5e, error_P: %.5e' %
                    (
                        epoch,
                        total_loss.item(),
                        self.scheduler.get_last_lr()[0],
                        loss_K.item(),
                        loss_E.item(),
                        loss_P.item()

                    )
                )

        print('End')
        E_U_HG, K_U_HG = self.net_u(self.E_u, self.K_u)

        E_U_HG = E_U_HG.detach().cpu().numpy()
        K_U_HG = K_U_HG.detach().cpu().numpy()
        print(E_U_HG.shape)
        # E_U_HG = E_U_HG.squeeze(-1)
        # K_U_HG = K_U_HG.squeeze(-1)

        # E_U_HG_plot = np.array([i * 255 for i in E_U_HG])
        # K_U_HG_plot = np.array([i * 255 for i in K_U_HG])

        # E_U_HG_img = Image.fromarray(E_U_HG_plot).convert('L')
        # K_U_HG_img = Image.fromarray(K_U_HG_plot).convert('L')

        np.save("E_U_HG.npy", E_U_HG)
        np.save("K_U_HG.npy", K_U_HG)
        torch.save(self.SRCNN.state_dict(), "BipolarGlowSRNet.pth")
############################################################
############################################################

layers_1 = [2, 20, 20, 20, 20, 20, 1]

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

Keeper_current_dim_min = min(Keeper_current)
Extract_current_dim_min = min(Extract_current)
Keeper_current_dim_max = max(Keeper_current)
Extract_current_dim_max = max(Extract_current)
Keeper_voltage_dim_min = min(Keeper_voltage)
Extract_voltage_dim_min = min(Extract_voltage)
Keeper_voltage_dim_max = max(Keeper_voltage)
Extract_voltage_dim_max = max(Extract_voltage)



Keeper_voltage = Keeper_voltage.flatten()[:, None]
Keeper_current = Keeper_current.flatten()[:, None]
Extract_voltage = Extract_voltage.flatten()[:,None]
Extract_current = Extract_current.flatten()[:,None]
Power = Power.flatten()[:,None]
# extrater_plot = []
# for i in range(len(Keeper_voltage)):
#     if  Keeper_current[i]>1.0:
#         extrater_plot.append(i)
#
# Extract_voltage = np.delete(Extract_voltage, extrater_plot, axis=0)
# Keeper_voltage = np.delete(Keeper_voltage, extrater_plot, axis=0)
# Keeper_current = np.delete(Keeper_current, extrater_plot, axis=0)
# Extract_current = np.delete(Extract_current, extrater_plot, axis=0)



Q = []
for _ in range(int(len(Extract_current))):
    Q.append(4)
Q = np.array(Q).flatten()[:, None]
array_final = np.hstack((Keeper_voltage, Extract_voltage, Q, Keeper_current, Extract_current, Power))
# data_PESnet =  np.hstack((Keeper_voltage, Extract_voltage, Q, Keeper_current, Extract_current))
# Power_PESnet = Power

sorted_indices = np.lexsort((array_final[:, 4], array_final[:, 3]))
# 按排序索引重新排列 data
sorted_data = array_final[sorted_indices]
# 如果需要覆盖原 data，可直接赋值：
array_final = sorted_data

data_PESnet = array_final[:,0:5]

Power_PESnet = array_final[:,5][:, None]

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

array_final_test = array_final[test_indices]
array_final = array_final[train_indices]
Power_PESnet_test = Power_PESnet[test_indices]
Power_PESnet = Power_PESnet[train_indices]

data_PESnet_test = data_PESnet[test_indices]
data_PESnet = data_PESnet[train_indices]

################################################################################
Keeper_current_test = array_final_test[:,3][:,None]
Extract_current_test = array_final_test[:,4][:,None]
Keeper_voltage_test = array_final_test[:,0][:,None]
Extract_voltage_test = array_final_test[:,1][:,None]
# Power_test = array_final_test[:,2][:,None]

################################################################################

Keeper_voltage = array_final[:,0:1]
Extract_voltage = array_final[:, 1:2]
Q = array_final[:,2:3]
Keeper_current = array_final[:,3:4]
Extract_current = array_final[:,4:5]


# np.save('smalltest_data',array_final)
N_f = 10000
U1U2Q = np.hstack((Keeper_voltage, Extract_voltage, Q))
lb = U1U2Q.min(0)
ub = U1U2Q.max(0)
U1U2Q_phy = lb + (ub-lb)*lhs(3, N_f)
print(len(Keeper_voltage))


len_data = int(41)
Keeper_voltage_batch = Keeper_voltage[:len_data,:]
Extract_voltage_batch = Extract_voltage[:len_data,:]
Keeper_current_batch = Keeper_current[:len_data,:]
Extract_current_batch = Extract_current[:len_data,:]

for i in range(11 - 1 ):
    j = i + 1
    Keeper_voltage_batch = np.hstack((Keeper_voltage_batch, Keeper_voltage[j * len_data:(j + 1) * len_data, :]))
    Extract_voltage_batch = np.hstack((Extract_voltage_batch, Extract_voltage[j * len_data:(j + 1) * len_data, :]))
    Keeper_current_batch = np.hstack((Keeper_current_batch, Keeper_current[j * len_data:(j + 1) * len_data, :]))
    Extract_current_batch = np.hstack((Extract_current_batch, Extract_current[j * len_data:(j + 1) * len_data, :]))

Keeper_voltage_batch = Keeper_voltage_batch.T
Extract_voltage_batch = Extract_voltage_batch.T
Keeper_current_batch = Keeper_current_batch.T
Extract_current_batch = Extract_current_batch.T
print(Extract_current_batch[:,0:1].flatten())


len_data = int(40)
Keeper_voltage_batch_test = Keeper_voltage_test[:len_data,:]
Extract_voltage_batch_test = Extract_voltage_test[:len_data,:]
Keeper_current_batch_test = Keeper_current_test[:len_data,:]
Extract_current_batch_test = Extract_current_test[:len_data,:]

for i in range(11 - 1 ):
    j = i + 1
    Keeper_voltage_batch_test= np.hstack((Keeper_voltage_batch_test, Keeper_voltage_test[j * len_data:(j + 1) * len_data, :]))
    Extract_voltage_batch_test = np.hstack((Extract_voltage_batch_test, Extract_voltage_test[j * len_data:(j + 1) * len_data, :]))
    Keeper_current_batch_test = np.hstack((Keeper_current_batch_test, Keeper_current_test[j * len_data:(j + 1) * len_data, :]))
    Extract_current_batch_test = np.hstack((Extract_current_batch_test, Extract_current_test[j * len_data:(j + 1) * len_data, :]))

Keeper_voltage_batch_test = Keeper_voltage_batch_test.T
Extract_voltage_batch_test = Extract_voltage_batch_test.T
Keeper_current_batch_test = Keeper_current_batch_test.T
Extract_current_batch_test = Extract_current_batch_test.T



#
# Keeper_current_batch_new = np.linspace(min(Keeper_current_batch[0:1,:].flatten()), max(Keeper_current_batch[0:1,:].flatten()), 11)
# Extract_current_batch_new = np.linspace(min(Extract_current_batch[:,0:1].flatten()), max(Extract_current_batch[:,0:1].flatten()), 81)


Extract_voltage_plot = np.array([i * 255  for i in Extract_voltage_batch])
Keeper_voltage_plot =  np.array([i * 255  for i in Keeper_voltage_batch])

Extract_voltage_img = Image.fromarray(Extract_voltage_plot).convert('L')
Keeper_voltage_img = Image.fromarray(Keeper_voltage_plot).convert('L')

# Extract_voltage_img.save('Extract_voltage_LG.tif', lossless=True)
# Keeper_voltage_img.save('Keeper_voltage_LG.tif', lossless=True)


Extract_voltage_img   = Extract_voltage_img.resize((641, 161), Image.BICUBIC)
Keeper_voltage_img   = Keeper_voltage_img.resize((641, 161), Image.BICUBIC)

Extract_voltage_bicubic = np.array(Extract_voltage_img)
Keeper_voltage_bicubic = np.array(Keeper_voltage_img)

Extract_voltage_bicubic = np.array([i / 255  for i in Extract_voltage_bicubic])
Keeper_voltage_bicubic = np.array([i / 255  for i in Keeper_voltage_bicubic])



Extract_voltage_img.save('Extract_voltage_bicubic.tif', lossless=True)
Keeper_voltage_img.save('Keeper_voltage_bicubic.tif', lossless=True)

model_P = PESnet(data_PESnet, Power_PESnet)

K_P =  np.linspace(Keeper_current_dim_min, Keeper_current_dim_max, 161)[:,None]
E_p =  np.linspace(Extract_current_dim_min, Extract_current_dim_max, 641)[:,None]

KK_P, EE_P = np.meshgrid(K_P, E_p)

KK_P_flatten = KK_P.flatten()[:,None]
EE_P_flatten = EE_P.flatten()[:,None]


P_pred = model_P.predict_P(KK_P_flatten,EE_P_flatten)

PESnetresults = np.hstack([KK_P_flatten,EE_P_flatten, P_pred])
sorted_indices_results = np.lexsort((PESnetresults[:, 1], PESnetresults[:, 0]))
PESnetresults = PESnetresults[sorted_indices_results]
KK_P = PESnetresults[:,0]
EE_P = PESnetresults[:,1]
P_pred = PESnetresults[:,2]

KK_P_HG = KK_P.reshape(161, 641)
P_HG = P_pred.reshape(161, 641)
# P_HG = P_pred.reshape(161, 641)
K_I_HG = KK_P.reshape(161, 641)
E_I_HG = EE_P.reshape(161, 641)

# plt.figure(figsize=(12, 6))  # 设置图形大小，因为641列较宽，所以宽度设大些
# im = plt.imshow(P_HG,
#                 cmap='rainbow',        # 颜色映射，可选 'hot', 'cool', 'plasma', 'inferno' 等
#                 aspect='auto',
#                 origin='lower')        # 原点位置，'lower'表示(0,0)在左下角，'upper'在左上角
#
# # 添加颜色条
# plt.colorbar(im, label='Value')
#
# # 添加标题和坐标轴标签
#
# plt.show()

model = PESPSCNN(Extract_voltage_bicubic,Keeper_voltage_bicubic, P_HG, K_I_HG, E_I_HG, Keeper_voltage_batch, Extract_voltage_batch)
# model.train(1000)


E_U_HG = np.load("E_U_HG.npy")
K_U_HG = np.load("K_U_HG.npy")

# plt.figure(figsize=(12, 6))  # 设置图形大小，因为641列较宽，所以宽度设大些
# im = plt.imshow(K_U_HG,
#                 cmap='rainbow',        # 颜色映射，可选 'hot', 'cool', 'plasma', 'inferno' 等
#                 aspect='auto',
#                 origin='lower')        # 原点位置，'lower'表示(0,0)在左下角，'upper'在左上角
#
# # 添加颜色条
# plt.colorbar(im, label='Value')
#
# # 添加标题和坐标轴标签
#
# plt.show()

condition_X = np.linspace(0, 160, 11).astype(int)
condition_Y = np.linspace(0, 640, 81).astype(int)
condition_YY = np.linspace(0, 640, 41).astype(int)


condition_Y = condition_Y[~np.isin(condition_Y, condition_YY)]
K_U_error = K_U_HG[condition_X, :]
K_U_error = K_U_error[ :, condition_Y]
E_U_error = E_U_HG[condition_X, :]
E_U_error = E_U_error[ :, condition_Y]


# plt.figure(figsize=(12, 6))  # 设置图形大小，因为641列较宽，所以宽度设大些
# im = plt.imshow(K_U_error,
#                 cmap='rainbow',        # 颜色映射，可选 'hot', 'cool', 'plasma', 'inferno' 等
#                 aspect='auto',
#                 origin='lower')        # 原点位置，'lower'表示(0,0)在左下角，'upper'在左上角
#
# # 添加颜色条
# plt.colorbar(im, label='Value')
#
# # 添加标题和坐标轴标签
#
# plt.show()


error_Keeper_voltage = np.linalg.norm(Keeper_voltage_batch_test - K_U_error, 2) / np.linalg.norm(Keeper_voltage_batch_test, 2)
error_Extract_voltage = np.linalg.norm(Extract_voltage_batch_test - E_U_error, 2) / np.linalg.norm(Extract_voltage_batch_test, 2)

print('Error Keeper voltage: %e' % (error_Keeper_voltage))
print('Error Extract voltage: %e' % (error_Extract_voltage))

Keeper_voltage_batch_test_pearsonr = Keeper_voltage_batch_test.flatten()
Extract_voltage_batch_test_pearsonr = Extract_voltage_batch_test.flatten()
K_U_error_pearsonr = K_U_error.flatten()
E_U_error_pearsonr = E_U_error.flatten()

Keeper_voltage_test ,_= stats.pearsonr(Keeper_voltage_batch_test_pearsonr,K_U_error_pearsonr)
Extract_voltage_test,_ = stats.pearsonr(Extract_voltage_batch_test_pearsonr,E_U_error_pearsonr)
print('Keeper_voltage_test: %f' % (Keeper_voltage_test))
print('Extract_voltage_test: %f' % (Extract_voltage_test))


Keeper_voltage_bicubic_error = Keeper_voltage_bicubic[condition_X, :]
Keeper_voltage_bicubic_error = Keeper_voltage_bicubic_error[:,condition_Y]
Extract_voltage_bicubic_error = Extract_voltage_bicubic[condition_X, :]
Extract_voltage_bicubic_error = Extract_voltage_bicubic_error[:,condition_Y]

error_Keeper_voltage = np.linalg.norm(Keeper_voltage_batch_test - Keeper_voltage_bicubic_error, 2) / np.linalg.norm(Keeper_voltage_batch_test, 2)
error_Extract_voltage = np.linalg.norm(Extract_voltage_batch_test - Extract_voltage_bicubic_error, 2) / np.linalg.norm(Extract_voltage_batch_test, 2)

print('Error Keeper voltage bicubic: %e' % (error_Keeper_voltage))
print('Error Extract voltage bicubic: %e' % (error_Extract_voltage))


Power_test = Keeper_current_batch_test /(((Extract_voltage_batch_test * Extract_current_batch_test) + (Keeper_current_batch_test * Keeper_voltage_batch_test)))
Power_pred = Keeper_current_batch_test /(((E_U_error * Extract_current_batch_test) + (K_U_error * Keeper_voltage_batch_test)))
error_P = np.linalg.norm(Power_test - Power_pred, 2) / np.linalg.norm(Power_test, 2)


print('Error P: %e' % (error_P))
# Keeper_voltage_batch_test_pearsonr = Keeper_voltage_batch_test.flatten()
# Extract_voltage_batch_test_pearsonr = Extract_voltage_batch_test.flatten()
# K_U_error_pearsonr = K_U_error.flatten()
# E_U_error_pearsonr = E_U_error.flatten()
#
# Keeper_voltage_test ,_= stats.pearsonr(Keeper_voltage_batch_test_pearsonr,K_U_error_pearsonr)
# Extract_voltage_test,_ = stats.pearsonr(Extract_voltage_batch_test_pearsonr,E_U_error_pearsonr)
# print('Keeper_voltage_test: %f' % (Keeper_voltage_test))
# print('Extract_voltage_test: %f' % (Extract_voltage_test))


fig = plt.figure(figsize=(9, 6), dpi=300)
ax = fig.add_subplot(111)

ax.scatter(Keeper_current_batch,Extract_current_batch ,c='r', s=20, marker=',', alpha=0.8, edgecolors='none')
# ax.scatter(array_final[:,3:4],array_final[:,4:5],c='b', s=20, marker=',', alpha=0.8, edgecolors='none')
ax.set_xlabel('Keeper_current', size=10)
ax.set_ylabel('Extract_current', size=10)
fig.subplots_adjust(hspace=10.0)
# plt.axis('equal')
plt.show()



E_U_HG = E_U_HG.flatten()[:,None]
K_U_HG = K_U_HG.flatten()[:,None]
E_U_HG =  np.array([i / P_max  for i in E_U_HG])
K_U_HG =  np.array([i / P_max  for i in K_U_HG])
KK_P_flatten = np.array([i * current_max for i in K_I_HG.flatten()[:,None]])
EE_P_flatten = np.array([i * current_max for i in E_I_HG.flatten()[:,None]])
Extract_voltage_bicubic_plot = Extract_voltage_bicubic.flatten()[:,None]
Keeper_voltage_bicubic_plot = Keeper_voltage_bicubic.flatten()[:,None]
Extract_voltage_bicubic_plot =  np.array([i / P_max  for i in Extract_voltage_bicubic_plot])
Keeper_voltage_bicubic_plot =  np.array([i / P_max  for i in Keeper_voltage_bicubic_plot])

fig = plt.figure(figsize=(9, 6), dpi=300)
ax = fig.add_subplot(111)
plt.rcParams['svg.fonttype'] = 'none'
data_plot = ax.scatter(EE_P_flatten,KK_P_flatten, c=E_U_HG, cmap='rainbow', s=20, marker=',', alpha=0.8, edgecolors='none', vmin=0, vmax=200, rasterized=True)
ax.set_ylabel('Keeper_current', size=10)
ax.set_xlabel('Extract_current', size=10)
ax.set_title('Extract_voltage_PESnet', fontsize = 10)
ax.tick_params(axis='both', which='both', direction='in')
fig.subplots_adjust(hspace=10.0)
fig.colorbar(data_plot, ax=ax, fraction=0.03, shrink=0.5)
# plt.axis('equal')
fig.savefig('Extract_voltage_PESnet.svg', bbox_inches='tight', dpi=600, pad_inches=0.1)
plt.show()

fig = plt.figure(figsize=(9, 6), dpi=300)
ax = fig.add_subplot(111)
plt.rcParams['svg.fonttype'] = 'none'
data_plot = ax.scatter(EE_P_flatten,KK_P_flatten, c=K_U_HG, cmap='rainbow', s=20, marker=',', alpha=0.8, edgecolors='none', vmin=150, vmax=350, rasterized=True)
ax.set_ylabel('Keeper_current', size=10)
ax.set_xlabel('Extract_current', size=10)
ax.set_title('Keeper_voltage_PESnet', fontsize = 10)
ax.tick_params(axis='both', which='both', direction='in')
fig.subplots_adjust(hspace=10.0)
fig.colorbar(data_plot, ax=ax, fraction=0.03, shrink=0.5)
# plt.axis('equal')
fig.savefig('Keeper_voltage_PESnet.svg', bbox_inches='tight', dpi=600, pad_inches=0.1)
plt.show()

#################################
fig = plt.figure(figsize=(9, 6), dpi=300)
ax = fig.add_subplot(111)
plt.rcParams['svg.fonttype'] = 'none'
data_plot = ax.scatter(EE_P_flatten,KK_P_flatten, c=Extract_voltage_bicubic_plot, cmap='rainbow', s=20, marker=',', alpha=0.8, edgecolors='none', vmin=0, vmax=200, rasterized=True)
ax.set_ylabel('Keeper_current', size=10)
ax.set_xlabel('Extract_current', size=10)
ax.set_title('Extract_voltage_bicubic', fontsize = 10)
ax.tick_params(axis='both', which='both', direction='in')
fig.subplots_adjust(hspace=10.0)
fig.colorbar(data_plot, ax=ax, fraction=0.03, shrink=0.5)
# plt.axis('equal')
fig.savefig('Extract_voltage_bicubic.svg', bbox_inches='tight', dpi=600, pad_inches=0.1)
plt.show()

fig = plt.figure(figsize=(9, 6), dpi=300)
ax = fig.add_subplot(111)
plt.rcParams['svg.fonttype'] = 'none'
data_plot = ax.scatter(EE_P_flatten,KK_P_flatten, c=Keeper_voltage_bicubic_plot, cmap='rainbow', s=20, marker=',', alpha=0.8, edgecolors='none', vmin=150, vmax=350, rasterized=True)
ax.set_ylabel('Keeper_current', size=10)
ax.set_xlabel('Extract_current', size=10)
ax.set_title('Keeper_voltage_bicubic', fontsize = 10)
ax.tick_params(axis='both', which='both', direction='in')
fig.subplots_adjust(hspace=10.0)
fig.colorbar(data_plot, ax=ax, fraction=0.03, shrink=0.5)
# plt.axis('equal')
fig.savefig('Keeper_voltage_bicubic.svg', bbox_inches='tight', dpi=600, pad_inches=0.1)
plt.show()

fig = plt.figure(figsize=(9, 6), dpi=300)
ax = fig.add_subplot(111)
plt.rcParams['svg.fonttype'] = 'none'
data_plot = ax.scatter(EE_P_flatten,KK_P_flatten, c= (EE_P_flatten/(((E_U_HG * EE_P_flatten) + (KK_P_flatten * K_U_HG)))), cmap='rainbow', s=20, marker=',', alpha=0.8, edgecolors='none', vmin=0.001, vmax=0.003, rasterized=True)
ax.set_ylabel('Keeper_current', size=10)
ax.set_xlabel('Extract_current', size=10)
ax.set_title('Pr', fontsize = 10)
ax.tick_params(axis='both', which='both', direction='in')
fig.subplots_adjust(hspace=10.0)
fig.colorbar(data_plot, ax=ax, fraction=0.03, shrink=0.5)
# plt.axis('equal')
fig.savefig('Pr_PESnet.svg', bbox_inches='tight', dpi=600, pad_inches=0.1)
plt.show()


#################Noproblem###################################
# EE_P_flatten_test = EE_P[:,condition_X]
# EE_P_flatten_test = EE_P_flatten_test[condition_Y, :]
# EE_P_flatten_test = EE_P_flatten_test.flatten()[:,None]
# KK_P_flatten_test =KK_P[:,condition_X]
# KK_P_flatten_test = KK_P_flatten_test[condition_Y, :]
# KK_P_flatten_test= KK_P_flatten_test.flatten()[:,None]
# fig = plt.figure( figsize=(9, 6), dpi=600)
# ax = fig.add_subplot(111)
# plt.rcParams['svg.fonttype'] = 'none'
# test_plot = ax.scatter(EE_P_flatten_test,KK_P_flatten_test,c='red', s=10, marker=',', alpha=0.8, edgecolors='none' , label='Train',rasterized=True)
# data_plot = ax.scatter(Extract_current,Keeper_current,c='blue', s=10, marker=',', alpha=0.8, edgecolors='none' , label='Train',rasterized=True)
# # ax.scatter(data[:,3],data[:,4],c='b', s=20, marker=',', alpha=0.8, edgecolors='none')
# # ax.set_xlabel('Keeper_current', size=10)
# # ax.set_ylabel('Extract_current', size=10)
# ax.tick_params(axis='both', which='both', direction='in')
# fig.colorbar(data_plot, ax=ax, fraction=0.03, shrink=0.7)
# fig.subplots_adjust(hspace=10.0)
# # plt.axis('equal')
# plt.show()