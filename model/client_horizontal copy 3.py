import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import DataLoader
from model.model.resnet import ResNet
import pdb
import pickle
import time
from torch.utils.tensorboard import SummaryWriter
import torch.nn.init as init
import numpy as np


# 定义Client类
class Client(object):
    """
    1.client_data: tensor 客户端数据
    2.net: nn.Module 模型
    3.idx: 当前client的id
    """
    def weights_init(m):
        if isinstance(m, nn.Conv2d):
            init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        elif isinstance(m, nn.BatchNorm2d):
            init.constant_(m.weight, 1)
            init.constant_(m.bias, 0)
        elif isinstance(m, nn.Linear):
            init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            init.constant_(m.bias, 0)

    def __init__(self, client_data, net: nn.Module, idx):
        # 配置gpu
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # print(f"Using {self.device} for training.")

        # 基础参数
        self.data = client_data  # client训练
        self.net = net.to(self.device)  # 模型
        self.idx = idx  # client编号


        # 邻居
        self.neighbors = []  # 邻居列表
        self.neighbors_num = 0  # 邻居节点数

        # 迭代训练
        self.iter = 1  # 记录迭代次数，保证各client间同步
        self.weights = {}  # 存放接收到的权重
        self.list_my_weights = []  # client自己模型的权重值列表
        self.all_weights = {}  # To store all weights
        self.aggregated_weights = []  # To store aggregated weights after each update

        self.gradients = {}  # To store the latest gradients
        #self.all_gradients = {}
        #self.aggregated_gradients = []
        #self.list_my_gradients = []
        self.currentgrad = []
        self.currentweight = []
        self.deltaw = []
        self.deltag = []
        self.grad_list = []

        # net.apply(Client.weights_init)  # 使用类名直接调用静态方法
        # self.net = net.to(self.device)

        #tensorboard
        self.writer = SummaryWriter(f'runs/client_{idx}')

    """
    get_batch_data：获取batch_data
    """
    def get_batch_data(self):
        return DataLoader(
            self.data,
            self.net.bs,
            shuffle=True
        )

    """
    
    """

    # 模型训练
    def train(self):
        # 获取batch_data
        batch_data = self.get_batch_data()

        # 获取训练超参数
        lr = self.net.lr
        epochs = self.net.epochs
        local_epochs = self.net.local_epochs
        gamma = self.net.gamma

        # 检查邻居数量
        self.neighbors = list(set([neighbor for neighbor in self.neighbors if neighbor != self]))
        self.neighbors_num = len(self.neighbors)
        print(f"neighbors_num is {self.neighbors_num}")

        # 损失函数
        criterion = nn.CrossEntropyLoss()

        # 梯度下降优化器
        opt = optim.SGD(self.net.parameters(), lr=lr, momentum=gamma)

        correct = 0  # 预测正确得为0
        samples = 0  # 循环开始之前，模型一个样本都没出现过
        times = 0  # 次数，用于作图
        loss_list = []  # 损失，用于作图
        accuracy_list = []  # 准确度，用于作图


        for epoch in range(epochs):
            #if epoch == 19 and self.idx == len(self.neighbors) - 1:
            print(f"start: client{self.idx} at {len(self.neighbors)}")
            # if epoch == 3 and self.idx == len(self.neighbors) - 1:
            #     if self.neighbors:  # 确保邻居列表不为空
            #         self.neighbors.pop()  # 移除最后一个邻居
            #         print(f"now: client{self.idx} at {len(self.neighbors)}")

            for local_epoch in range(local_epochs):
                #if epoch < 20:  
                if epoch < 3:                
                    for batch_idx, (x, y) in enumerate(batch_data):
                        x, y = x.to(self.device), y.view(x.shape[0]).to(self.device)
                        opt.zero_grad()  # 梯度清零应在batch开始时调用
                        sigma = self.net.forward(x)  # 正向传播
                        loss = criterion(sigma, y)  # 计算损失
                        loss.backward()  # 反向传播
                        #self.compute_and_save_gradients()
                        opt.step()  # 更新权重
                        print(f"client{self.idx} at batchsize{batch_idx} in ecpho{local_epoch}")
                        # # 求解准确率，全部正确的样本数量/已经看过的样本数量
                        yhat = torch.max(sigma, dim=1)[1]
                        correct += torch.sum(yhat == y)
                        samples += x.shape[0] 

                    # 在每个epoch结束时保存梯度和权重
                    grad_vector = torch.cat([param.grad.view(-1).detach() for param in self.net.parameters() if param.grad is not None])
                    weight_vector = torch.cat([param.data.view(-1) for param in self.net.parameters()])

                    self.currentgrad.append(grad_vector)
                    self.currentweight.append(weight_vector)
                    #self.save_gradients(epoch)  # 保存梯度
                    #print("run epoch!")   
                print(f"saved for client {self.idx} at local_epoch {local_epoch} in epcho {epoch}!")
            
                if epoch == 3 and self.idx == len(self.neighbors) - 1:
                    # if self.neighbors:  # 确保邻居列表不为空
                    #     self.neighbors.pop()  # 移除最后一个邻居
                    #     print(f"now: client{self.idx} at {len(self.neighbors)}")   
                    for client in clients:
                        # 移除 idx 值最大的客户端
                        if client.neighbors:
                            max_idx_neighbor = max(client.neighbors, key=lambda x: x.idx)
                            client.neighbors.remove(max_idx_neighbor)
                        # 移除 idx 为 6 的客户端
                        client.neighbors = [neighbor for neighbor in client.neighbors if neighbor.idx != 6]
                        print(f"now: client{self.idx} at {len(self.neighbors)}")  
                self.wait_rom()

                #if epoch >= 19 and epoch < 26:
                if epoch >= 3 and epoch < epochs:             
                    #print(f"epcho: client{self.idx} at {len(self.neighbors)}")
                    for neighbor in self.neighbors:
                        print(f"now: client{self.idx} Neighbor client ID: {neighbor.idx}")
                    for local_epoch in range(local_epochs):           
                        for batch_idx, (x, y) in enumerate(batch_data):
                            x, y = x.to(self.device), y.view(x.shape[0]).to(self.device)
                            self.net.zero_grad()  # 清除历史梯度
                            sigma = self.net.forward(x)  # 正向传播
                            loss = criterion(sigma, y)  # 计算损失
                            loss.backward()  # 反向传播计算梯度
                            self.grad_list.append([param.grad.view(-1).detach() for param in self.net.parameters() if param.grad is not None])
                            opt.step()  # 更新权重

                        # 合并梯度列表，形成单个梯度向量
                        grad_exact = torch.cat([torch.cat(grads) for grads in self.grad_list])
                        # 收集和合并权重，形成单个权重向量
                        weight_exact = torch.cat([param.data.view(-1) for param in self.net.parameters()])
                        print(f"grad_exact client {self.idx} at epoch {local_epoch}!")

                        deltaweight = weight_exact - self.currentweight[epoch - 19]
                        deltagrad = grad_exact -  self.currentgrad[epoch - 19]

                        if len(self.deltaw) > 10:
                            self.deltaw.pop(0)  # 移除最老的 ΔW
                        if len(self.deltag) > 10:
                            self.deltag.pop(0)  # 移除最老的 ΔG

                        self.deltaw.append(deltaweight)  # 添加最新的 ΔW
                        self.deltag.append(deltagrad)  # 添加最新的 ΔG                            
                        torch.cuda.empty_cache()
                        print(f"deltag client {self.idx} at epoch {local_epoch}!")
                        #self.currentgrad.append(grad_vector)
                        #self.currentweight.append(weight_vector)
                    
            #pdb.set_trace()
            # 要获取邻居节点的权重，进行fedavg操作
            # 2.阻塞等待其他邻居的iter次数相同
            print(f"start transmit in epcho {epoch}!")
            #print(f"self.weights is  {len(self.weights)}")
            self.wait_iter()
            # 3.将自己的权重发送给邻居
            self.send_weights_to_neighbor(self.neighbors)
            # 4.阻塞等待邻居节点发送权重
            self.wait_weights()
            # 5.更新权重
            self.update_weights()
            # Save weights
            self.save_weights(epoch)
            print("end transmit")           


            # 监督进度
            times += 1
            loss_list.append(loss.data.item())
            accuracy_list.append(float(100 * correct / samples))
            print("{}-client Epoch{}:[{}/{}({:.0f})%]  Loss:{:.6f},Accuracy:{:.3f}".format(
                self.idx,
                epoch,
                samples,
                epochs * len(batch_data.dataset) * local_epochs,
                100 * samples / (epochs * len(batch_data.dataset) * local_epochs),
                loss.data.item(),
                float(100 * correct / samples)
            ))
            self.writer.add_scalar('Loss/train', loss.data.item(), epoch)
            self.writer.add_scalar('Accuracy/train', 100. * correct / samples, epoch)
            #print(f"Iter {self.iter}")
            self.iter += 1
        self.writer.close()                    
        return times, loss_list, accuracy_list, self.idx


    def save_gradients(self, epoch):
        """Save the all_gradients dictionary containing gradients from all clients."""
        with open(f'client_{self.idx}_all_gradients_epoch_{epoch}.pkl', 'wb') as f:
            pickle.dump(self.all_gradients, f)
        #print(f"All gradients saved for client {self.idx} at epoch {epoch}")
        self.all_gradients = {}

    # def compute_and_save_gradients(self):
    #     """Compute gradients and update the list of gradients for the client."""
    #     self.list_my_gradients = {name: param.grad.clone().detach() for name, param in self.net.named_parameters() if param.grad is not None}
    #     #self.gradients[self.idx] = self.list_my_gradients
    #     self.all_gradients[self.idx] = self.list_my_gradients
    #     #print(f"client{self.idx} at compute_and_save_gradients")

    ##################################################################
    ##Weight
    def update_weights(self):
        # 将所有收到的权重向量以及自己的权重向量聚合
        total_weights = self.currentweight[-1].clone().detach()
        for weight in self.weights.values():
            total_weights += weight
        average_weights = total_weights / (len(self.weights) + 1)       
        # 将聚合后的权重向量分配回模型的每个参数
        offset = 0
        for param in self.net.parameters():
            numel = param.numel()
            param.data.copy_(average_weights[offset:offset + numel].view(param.size()))
            offset += numel
        # 清理以便下一轮迭代
        self.weights = {}

    def receive_weights_from_neighbor(self, idx, weights):
        # 接收并存储权重向量
        self.weights[idx] = weights.to(self.device)

    def send_weights_to_neighbor(self, neighbors):
        # 发送最新的 weight_vector 而不是模型的参数
        for neighbor in neighbors:
            # 确保发送的是最后一次迭代的权重向量
            neighbor.receive_weights_from_neighbor(self.idx, self.currentweight[-1])


    # 等待接受梯度
    def wait_weights(self):
        while True:
            if len(self.weights) != self.neighbors_num:
                continue
            else:
                break

    # 等待同一个iter
    def wait_iter(self):
        while True:
            is_same = True
            # 遍历所有邻居
            for neighbor in self.neighbors:
                is_same = is_same & (neighbor.iter == self.iter)
            if is_same:
                return
            else:
                continue
    
        # 等待同一个iter
    def wait_rom(self):
        while True:
            is_same = True
            # 遍历所有邻居
            for neighbor in self.neighbors:
                print(f'client{self.idx} wait_rov {len(neighbor.neighbors)} == {len(self.neighbors)}')
                is_same = is_same & (len(neighbor.neighbors) == len(self.neighbors))
            if is_same:
                return
            else:
                continue

    
    def save_weights(self, epoch):
        # 重新构建权重向量
        weight_vector = torch.cat([param.data.view(-1) for param in self.net.parameters()])
        
        # 保存权重向量
        file_path = f'client_{self.idx}_weights_epoch_{epoch}.pt'
        torch.save(weight_vector, file_path)
        #print(f"Weight vector saved for client {self.idx} at epoch {epoch}")
        
        
    def lbfgs(S_k_list, Y_k_list, v):
        curr_S_k = torch.cat(S_k_list, dim=1)
        curr_Y_k = torch.cat(Y_k_list, dim=1)
        S_k_time_Y_k = torch.matmul(curr_S_k.T, curr_Y_k)
        S_k_time_S_k = torch.matmul(curr_S_k.T, curr_S_k)
        R_k = np.triu(S_k_time_Y_k.numpy())
        L_k = S_k_time_Y_k - torch.tensor(R_k).to(v.device)
        sigma_k = torch.matmul(Y_k_list[-1].T, S_k_list[-1]) / torch.matmul(S_k_list[-1].T, S_k_list[-1])
        D_k_diag = torch.diag(S_k_time_Y_k)
        upper_mat = torch.cat([sigma_k * S_k_time_S_k, L_k], dim=1)
        lower_mat = torch.cat([L_k.T, -torch.diag(D_k_diag)], dim=1)
        mat = torch.cat([upper_mat, lower_mat], dim=0)
        mat_inv = torch.inverse(mat)

        approx_prod = sigma_k * v
        p_mat = torch.cat([torch.matmul(curr_S_k.T, sigma_k * v), torch.matmul(curr_Y_k.T, v)], dim=0)
        approx_prod -= torch.matmul(torch.matmul(torch.cat([sigma_k * curr_S_k, curr_Y_k], dim=1), mat_inv), p_mat)

        return approx_prod
    
