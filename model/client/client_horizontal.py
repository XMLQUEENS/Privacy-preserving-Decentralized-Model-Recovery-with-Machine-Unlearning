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
from model.model.resnet import ResNet, ResidualUnit,BottleNeck

from data.dataloader import DataLoader as DL
from data.preprocess import fashion_mnist_preprocess
from utlis.file_utls.yml_utils import read_yaml
import matplotlib.pyplot as plt



# 定义Client类
class Client(object):
    def __init__(self,clients_data, clients_testdata, net: nn.Module):
        # 配置gpu
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using {len(clients_data)} for training.")
        self.data = clients_data  # client训练   
        print(f"Using self.data {len(self.data)} for training.")
        self.net = net.to(self.device)  # 模型

        self.testdata = clients_testdata

        self.sepochs = 5
        self.ssepochs = 15
        # self.sepochs = 2
        # self.ssepochs = 3

        # 迭代训练
        self.iter = 1  # 记录迭代次数，保证各client间同步
        self.iterr = 1
        self.weights = {}  # 存放接收到的权重
        self.list_my_weights = []  # client自己模型的权重值列表
        self.all_weights = {}  # To store all weights
        self.aggregated_weights = []  # To store aggregated weights after each update

        self.gradients = {}  # To store the latest gradients
        self.history_gradient = [] # 初始化为字典，键为迭代次数，值为那一轮的梯度列表
        self.history_weights = []  # 初始化为字典，键为迭代次数，值为那一轮的梯度列表
        self.hisweight = []
        self.hisgradient = []

        self.currentgrad = []
        self.currentweight = []
        self.deltaw = []
        self.deltag = []
        self.grad_list = []
        self.new_grad_list = []
        self.gradadd =[]


        self.history_deltaweight = []
        self.history_deltagrad = []
        self.newgradient = []
        self.newweight = []
        self.new_weights = []

        self.history_lbfgs_weight= []
        self.history_lbfgs_grad= []
        self.hismean_tensor= []
        self.counter = 0

        self.epchoctrl = 1

        # #tensorboard
        self.writer = SummaryWriter(f'runs/client')

    """
    get_batch_data：获取batch_data
    """
    def get_batch_data(self,i):
        return DataLoader(
            self.data[i],
            self.net.bs,
            shuffle=True
        )
    
    def get_testbatch_data(self):
        return DataLoader(
            self.testdata,
            self.net.bs,
            shuffle=False
        )

    # 模型训练
    def train(self):
        batch_data = []

        # 获取batch_data
        for i in range(len(self.data)):
            batch_data.append(self.get_batch_data(i))

        # 获取训练超参数
        local_epochs = self.net.local_epochs
        lr = self.net.lr
        epochs = self.net.epochs
        gamma = self.net.gamma

        # 损失函数
        criterion = nn.CrossEntropyLoss()

        # 梯度下降优化器
        opt = optim.SGD(self.net.parameters(), lr=lr, momentum=gamma)

        correct = 0  # 预测正确得为0
        samples = 0  # 循环开始之前，模型一个样本都没出现过
        times = 0  # 次数，用于作图
        loss_list = []  # 损失，用于作图
        accuracy_list = []  # 准确度，用于作图

        client_len = len(batch_data)
        
        
        self.average_gradients = {name: torch.zeros_like(param.data) for name, param in self.net.named_parameters() if param.requires_grad}
        self.num_batches = 0


        for epoch in range(epochs):
            total_correct = 0
            total_samples = 0
            #for each worker
            for i in range(client_len):
                print(f"Client {i} total_samples is {total_samples},total_correct is {total_correct} ")
                worker_batchdata = batch_data[i]
                for local_epoch in range(1):
                    for batch_idx, (x, y) in enumerate(worker_batchdata):
                        x, y = x.to(self.device), y.view(x.shape[0]).to(self.device)
                        opt.zero_grad()  # 梯度清零应在batch开始时调用
                        sigma = self.net.forward(x)  # 正向传播
                        loss = criterion(sigma, y)  # 计算损失
                        loss.backward()  # 反向传播  

                        # 累加梯度
                        for name, param in self.net.named_parameters():
                            if param.grad is not None:
                                if name in self.average_gradients:
                                    self.average_gradients[name] += param.grad
                                else:
                                    self.average_gradients[name] = param.grad.clone()

                            # 更新平均梯度
                        self.num_batches += 1

                        # 计算准确率
                        _, predicted = torch.max(sigma.data, 1)  # 获取预测结果
                        total_samples += y.size(0)
                        total_correct += (predicted == y).sum().item()

            for name, param in self.net.named_parameters():
                if param.requires_grad:
                    self.average_gradients[name] = self.average_gradients[name] /self.num_batches
                    param.grad = self.average_gradients[name]
            #print("Parameter and mean_tensor shapes:")
            # for param in self.net.parameters():
            #     if param.requires_grad:
            #         print(f"Parameter shape: {param.data.shape}, mean_tensor shape: {mean_tensor.shape},len is {epoch_average_grads.shape} ")

            # 收集梯度数据
            epoch_average_grads = torch.cat([self.average_gradients[name].view(-1, 1) for name, param in self.net.named_parameters() if param.requires_grad])  
            self.hisgradient.append(epoch_average_grads)  

            #更新权重
            opt.step()

            # 收集权重数据
            tmp = [param.data.clone().view(-1, 1) for param in self.net.parameters() if param.requires_grad]
            org_weight = torch.cat(tmp, dim=0)
            self.hisweight.append(org_weight)

            self.average_gradients = {name: torch.zeros_like(param.data) for name, param in self.net.named_parameters() if param.requires_grad}
            self.num_batches = 0

            accuracy = 100.0 * total_correct / total_samples
            print(f'Epoch {epoch+1}: Accuracy = {accuracy:.2f}%, loss = {loss.data.item():.3f}')

            # if epoch == 99:
            #     pdb.set_trace()
            self.iter += 1


        
        self.reinitialize_model(lr, epochs, local_epochs, self.net.bs, gamma)
        self.average_gradientsnew = {name: torch.zeros_like(param.data) for name, param in self.net.named_parameters() if param.requires_grad}
        self.num_batches = 0


        epochs =  self.sepochs
        for epoch in range(epochs):
            total_correct = 0
            total_samples = 0
            #for each worker
            for i in range(client_len-1):
                print(f"Client {i} total_samples is {total_samples},total_correct is {total_correct} ")
                worker_batchdata = batch_data[i]
                for local_epoch in range(1):
                    for batch_idx, (x, y) in enumerate(worker_batchdata):
                        x, y = x.to(self.device), y.view(x.shape[0]).to(self.device)
                        opt.zero_grad()  # 梯度清零应在batch开始时调用
                        sigma = self.net.forward(x)  # 正向传播
                        loss = criterion(sigma, y)  # 计算损失
                        loss.backward()  # 反向传播  

                        # 累加梯度
                        for name, param in self.net.named_parameters():
                            if param.grad is not None:
                                if name in self.average_gradientsnew:
                                    self.average_gradientsnew[name] += param.grad
                                else:
                                    self.average_gradientsnew[name] = param.grad.clone()

                            # 更新平均梯度
                        self.num_batches += 1
                        # 计算准确率
                        _, predicted = torch.max(sigma.data, 1)  # 获取预测结果
                        total_samples += y.size(0)
                        total_correct += (predicted == y).sum().item()

            for name, param in self.net.named_parameters():
                if param.requires_grad:
                    self.average_gradientsnew[name] = self.average_gradientsnew[name] /self.num_batches
                    param.grad = self.average_gradientsnew[name]
            #print("Parameter and mean_tensor shapes:")
            # for param in self.net.parameters():
            #     if param.requires_grad:
            #         print(f"Parameter shape: {param.data.shape}, mean_tensor shape: {mean_tensor.shape},len is {epoch_average_grads.shape} ")
            opt.step() 

            # 收集权重数据
            tmp = [param.data.clone().view(-1, 1) for param in self.net.parameters() if param.requires_grad]
            org_weightnew = torch.cat(tmp, dim=0)
            # 收集梯度数据
            epoch_average_gradsnew = torch.cat([self.average_gradientsnew[name].view(-1, 1) for name, param in self.net.named_parameters() if param.requires_grad])   

            self.newgradient.append(epoch_average_gradsnew)
            self.newweight.append(org_weightnew)
            #pdb.set_trace()
            self.deltag.append(epoch_average_gradsnew - self.hisgradient[epoch])
            self.deltaw.append(org_weightnew- self.hisweight[epoch])
            
            
            self.average_gradientsnew = {name: torch.zeros_like(param.data) for name, param in self.net.named_parameters() if param.requires_grad}
            self.num_batches = 0

            accuracy = 100.0 * total_correct / total_samples
            print(f'Epoch {epoch+1}: Accuracy = {accuracy:.2f}%, loss = {loss.data.item():.3f}')

            # if epoch == 99:
            #     pdb.set_trace()
            self.iter += 1


        epochs = self.ssepochs
        epoch = 0
        self.new_weights.append(self.newweight[-1])
        # print(f"client lwn self.history_lbfgs_weight is {self.history_lbfgs_weight}")      
        for epoch in range(epochs):
            total_correct = 0
            total_samples = 0
            if epoch not in {1,3,5, 8 , 10, 25, 50, 75, 90}:
                hvp = self.lbfgs(self.deltaw, self.deltag, (self.new_weights[epoch] - self.hisweight[self.sepochs + epoch]))
                lbfgs_grad = self.hisgradient[self.sepochs + epoch] + hvp 

                offset = 0  # 开始索引
                for name, param in self.net.named_parameters():
                    if param.requires_grad:
                        old_param = param.data.clone()
                        num_elements = param.numel()
                        param_grad = lbfgs_grad[offset:offset + num_elements].view(param.size())
                        param.grad = param_grad
                        offset += num_elements

                # opt.step()  # 更新参数
                for name, param in self.net.named_parameters():
                    if param.requires_grad:
                        param.data -= self.net.lr * param.grad

                for name, param in self.net.named_parameters():
                    if param.requires_grad:
                        print(f"{name}:")
                        print(f"Before update: {old_param}")
                        print(f"After update: {param.data}")

                # for name, param in self.net.named_parameters():
                #     if param.requires_grad:
                #         old_param = param.data.clone()  # 保存更新前的参数值
                #         opt.step()  # 更新参数
                #         print(f"{name}:")
                #         print(f"  Before update: {old_param.mean().item()}, {old_param.std().item()}")
                #         print(f"  After update: {param.data.mean().item()}, {param.data.std().item()}")

                tmp = [param.data.clone().view(-1, 1) for param in self.net.parameters() if param.requires_grad]
                org_weightnew = torch.cat(tmp, dim=0)
                self.new_weights.append(org_weightnew)

            else:
                print(f"Epoch {epoch} is one of the specified checkpoints.")
                for i in range(client_len-1):
                    print(f"Client {i} total_samples is {total_samples},total_correct is {total_correct} ")
                    worker_batchdata = batch_data[i]
                    for local_epoch in range(1):
                        for batch_idx, (x, y) in enumerate(worker_batchdata):
                            x, y = x.to(self.device), y.view(x.shape[0]).to(self.device)
                            opt.zero_grad()  # 梯度清零应在batch开始时调用
                            sigma = self.net.forward(x)  # 正向传播
                            loss = criterion(sigma, y)  # 计算损失
                            loss.backward()  # 反向传播  

                            # 累加梯度
                            for name, param in self.net.named_parameters():
                                if param.grad is not None:
                                    if name in self.average_gradientsnew:
                                        self.average_gradientsnew[name] += param.grad
                                    else:
                                        self.average_gradientsnew[name] = param.grad.clone()

                                # 更新平均梯度
                            self.num_batches += 1
                            # 计算准确率
                            _, predicted = torch.max(sigma.data, 1)  # 获取预测结果
                            total_samples += y.size(0)
                            total_correct += (predicted == y).sum().item()

                for name, param in self.net.named_parameters():
                    if param.requires_grad:
                        self.average_gradientsnew[name] = self.average_gradientsnew[name] /self.num_batches
                        param.grad = self.average_gradientsnew[name]

                # 收集梯度数据,更新权重
                epoch_average_gradsnew = torch.cat([self.average_gradientsnew[name].view(-1, 1) for name, param in self.net.named_parameters() if param.requires_grad])    
                opt.step()

                # 收集权重数据
                tmp = [param.data.clone().view(-1, 1) for param in self.net.parameters() if param.requires_grad]
                org_weightnew = torch.cat(tmp, dim=0)
                self.new_weights.append(org_weightnew)

                #pdb.set_trace()
                if len(self.deltag) > 10:
                    print("g pop")
                    self.deltag.pop(0)
                if len(self.deltaw) > 10:
                    print("w pop")
                    self.deltaw.pop(0)
                self.deltag.append(epoch_average_gradsnew - self.hisgradient[epoch+1])
                self.deltaw.append(org_weightnew- self.hisweight[epoch+1])

                self.average_gradientsnew = {name: torch.zeros_like(param.data) for name, param in self.net.named_parameters() if param.requires_grad}
                self.num_batches = 0
                accuracy = 100.0 * total_correct / total_samples
                print(f'Epoch {epoch+1}: Accuracy = {accuracy:.2f}%, loss = {loss.data.item():.3f}')

            # pdb.set_trace()
            if epoch > 10:
                total_correct = 0
                total_samples = 0
                #for each worker
                for i in range(client_len-1):
                    print(f"Client {i} total_samples is {total_samples},total_correct is {total_correct} ")
                    worker_batchdata = batch_data[i]
                    for local_epoch in range(1):
                        for batch_idx, (x, y) in enumerate(worker_batchdata):
                            x, y = x.to(self.device), y.view(x.shape[0]).to(self.device)
                            opt.zero_grad()  # 梯度清零应在batch开始时调用
                            sigma = self.net.forward(x)  # 正向传播
                            loss = criterion(sigma, y)  # 计算损失
                            loss.backward()  # 反向传播  

                            # 累加梯度
                            for name, param in self.net.named_parameters():
                                if param.grad is not None:
                                    if name in self.average_gradients:
                                        self.average_gradients[name] += param.grad
                                    else:
                                        self.average_gradients[name] = param.grad.clone()

                            # 更新平均梯度
                            self.num_batches += 1

                            # 计算准确率
                            _, predicted = torch.max(sigma.data, 1)  # 获取预测结果
                            total_samples += y.size(0)
                            total_correct += (predicted == y).sum().item()

                for name, param in self.net.named_parameters():
                    if param.requires_grad:
                        self.average_gradients[name] = self.average_gradients[name] /self.num_batches
                        param.grad = self.average_gradients[name]
                opt.step()

                self.average_gradients = {name: torch.zeros_like(param.data) for name, param in self.net.named_parameters() if param.requires_grad}
                self.num_batches = 0

                accuracy = 100.0 * total_correct / total_samples
                print(f'Epoch {epoch+1}: Accuracy = {accuracy:.2f}%, loss = {loss.data.item():.3f}')

            with open("model_parameters_lbfgs.txt", "w") as file:
                file.write("Model parameters before reinitialization:\n")
                for name, param in self.net.named_parameters():
                    file.write(f"{name}: {param}\n")

            if epoch == 99:
                pdb.set_trace()
            self.iter += 1










    def reinitialize_model(self, lr, epochs, local_epochs, bs, gamma):
        # 打印初始化前的模型参数并保存到txt文件中
        with open("model_parameters_before_reinitialization.txt", "w") as file:
            file.write("Model parameters before reinitialization:\n")
            for name, param in self.net.named_parameters():
                file.write(f"{name}: {param}\n")
        # 使用相同的参数重新初始化模型实例
        self.net = ResNet(BottleNeck, [2, 2, 2, 2], 10, lr, epochs, local_epochs, bs, gamma).to(self.device)


        # 打印初始化后的模型参数并保存到txt文件中
        with open("model_parameters_after_reinitialization.txt", "w") as file:
            file.write("Model parameters after reinitialization:\n")
            for name, param in self.net.named_parameters():
                file.write(f"{name}: {param}\n")


    #         return approx_prod
    def lbfgs(self, S_k_list, Y_k_list, v):
        # 假设 S_k_list 和 Y_k_list 已经是包含Tensor的列表，并且已经位于GPU上
        # 如果不是，您需要将它们转换为Tensor并传送到GPU
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        S_k_list = [s_k.clone().detach() for s_k in S_k_list]
        Y_k_list = [y_k.clone().detach().to(device) for y_k in Y_k_list]
        v = v.clone().detach().to(device)

        # 使用torch.cat和torch.matmul进行张量操作
        curr_S_k = torch.cat(S_k_list, dim=1)
        curr_Y_k = torch.cat(Y_k_list, dim=1)
        S_k_time_Y_k = torch.matmul(curr_S_k.t(), curr_Y_k)
        S_k_time_S_k = torch.matmul(curr_S_k.t(), curr_S_k)

        R_k = torch.triu(S_k_time_Y_k)
        L_k = S_k_time_Y_k - R_k
        sigma_k = torch.matmul(Y_k_list[-1].t(), S_k_list[-1]) / \
                torch.matmul(S_k_list[-1].t(), S_k_list[-1])
        D_k_diag = torch.diag(S_k_time_Y_k)
        upper_mat = torch.cat([sigma_k * S_k_time_S_k, L_k], dim=1)
        lower_mat = torch.cat([L_k.t(), -torch.diag(D_k_diag)], dim=1)
        mat = torch.cat([upper_mat, lower_mat], dim=0)
        mat_inv = torch.linalg.inv(mat)

        approx_prod = sigma_k * v
        p_mat = torch.cat([torch.matmul(curr_S_k.t(), sigma_k * v), 
                        torch.matmul(curr_Y_k.t(), v)], dim=0)
        approx_prod -= torch.matmul(torch.matmul(torch.cat([sigma_k * curr_S_k, curr_Y_k], dim=1), mat_inv), p_mat)

        return approx_prod

                
           


    #         self.wait_iter()
    #         # 3.将自己的权重发送给邻居
    #         self.send_weights_to_neighbor(self.neighbors, org_weight, param_list, self.iter)
    #         # 4.阻塞等待邻居节点发送权重
    #         self.wait_weights(epoch)
    #         # 5.更新权重
    #         self.update_weights(org_weight)
    #         self.update_grad(param_list)
    #         # Save weights
    #         self.save_weights(epoch)    
    #         #print(f"epcho {epoch} self.gradients for client {self.idx} is {self.gradients}; self.history_gradient is {self.history_gradient}; self.history_weights is {self.history_weights}")
    #         self.weights = {}
    #         self.gradient = {}

    #         # 监督进度
    #         times += 1
    #         loss_list.append(loss.data.item())
    #         accuracy_list.append(float(100 * correct / samples))
    #         print("{}-client Epoch{}:[{}/{}({:.0f})%]  Loss:{:.6f},Accuracy:{:.3f}".format(
    #             self.idx,
    #             epoch,
    #             samples,
    #             epochs * len(batch_data.dataset) * local_epochs,
    #             100 * samples / (epochs * len(batch_data.dataset) * local_epochs),
    #             loss.data.item(),
    #             float(100 * correct / samples)
    #         ))
    #         self.writer.add_scalar('Loss/train', loss.data.item(), epoch)
    #         self.writer.add_scalar('Accuracy/train', 100. * correct / samples, epoch)
    #         #acc = self.test(test_batchdata)
    #         self.iter += 1

    #     if self.idx == 3:
    #             print(f"Client {self.idx} is exiting at epoch {epoch}.")
    #             #pdb.set_trace()
    #             return  # 退出train方法

    #     epoch = 0
    #     epochs = self.sepochs
    #     local_epoch = 0
    #     for epoch in range(epochs):
    #         self.wait_iter()
    #         print(f"start b client{self.idx}, epoch is {epoch}, epochs is {epochs}")
    #         if epoch == 0: 
    #             ybar = 0
    #             correctt = 0
    #             resamples = 0            
    #             print(f"reintial in epcho {epoch} now: client{self.idx}")
    #             if self.neighbors:
    #                 max_idx_neighbor = max(self.neighbors, key=lambda x: x.idx)
    #                 self.neighbors.remove(max_idx_neighbor)
    #                 # 移除 idx 为 6 的客户端
    #             #print(f"in epcho {epoch} before: client{self.idx} at {len(self.neighbors)}") 
    #             self.neighbors = [neighbor for neighbor in self.neighbors if neighbor.idx != 3]
    #             self.neighbors_num = len(self.neighbors)
    #             #print(f"in epcho {epoch} now: client{self.idx} at {len(self.neighbors)}") 
    #             self.reinitialize_model(lr, epochs, local_epochs, self.net.bs, gamma)
    #             #print(f"in epcho {epoch} and local_epoch {local_epoch}, self.gradients for client {self.idx} is {self.gradients}; self.history_gradient is {self.history_gradient}; self.history_weights is {self.history_weights}")
    #                     # result for client {self.idx} is {result }; self.gradadd for client {self.idx} is {self.gradadd}")
    #             #pdb.set_trace()  
    #             for neighbor in self.neighbors:
    #                 print(f"in epcho {epoch} now: client{self.idx} Neighbor client ID: {neighbor.idx} in epoch >= self.epchoctrl")
    #         self.wait_rom()     

    #         for local_epoch in range(local_epochs):
    #             print(f"client{self.idx} statr")
    #             for batch_idx, (x, y) in enumerate(batch_data):
    #                 x, y = x.to(self.device), y.view(x.shape[0]).to(self.device)
    #                 opt.zero_grad()  # 梯度清零应在batch开始时调用
    #                 sigma = self.net.forward(x)  # 正向传播
    #                 loss = criterion(sigma, y)  # 计算损失
    #                 loss.backward()  # 反向传播
    #                 opt.step()  # 更新权重
    #                 ybar = torch.max(sigma, dim=1)[1]
    #                 correctt += torch.sum(ybar == y)
    #                 resamples += x.shape[0] 
    #             print(f"in epcho {epoch} deltag client {self.idx} finish training at epoch {local_epoch}!")
    #             # 在每个epoch结束时保存梯度和权重
    #             # param_list = torch.cat([param.grad.view(-1).detach() for param in self.net.parameters() if param.grad is not None])
    #             # param_list = torch.cat((param_list,), dim=0)

    #             # org_weight = [param.data.view(-1) for param in self.net.parameters()]
    #             # org_weight= torch.cat(org_weight, dim=0)

    #             param_list = [param.grad.view(-1, 1).detach() for param in self.net.parameters() if param.grad is not None]
    #             param_list = torch.cat(param_list, dim=0)
    #             org_weight = [param.data.view(-1, 1).detach() for param in self.net.parameters()]
    #             org_weight = torch.cat(org_weight, dim=0)

    #             self.check +=1
    #             print(f"check is {self.check} in epcho {epoch} deltag client {self.idx} at epoch {local_epoch}!, org_weight = {org_weight},self.neighbors_num is {self.neighbors_num},self.weights {len(self.weights)},self.gradient {len(self.gradient)}")

    #         self.wait_iterr()
    #         # 3.将自己的权重发送给邻居
    #         self.send_weights_to_neighbor(self.neighbors, org_weight, param_list, self.iterr)
    #         # 4.阻塞等待邻居节点发送权重
    #         self.wait_weights(epoch)
    #         # 5.更新权重
    #         self.delta_weight(org_weight, epoch )
    #         self.delta_grad(param_list, epoch)
    #         # Save weights
    #         self.save_weights(epoch)

    #         print(f"epcho {epoch} self.gradients for client {self.idx} is {self.gradients}; self.history_gradient is {self.history_gradient}; self.history_weights is {self.history_weights}")
    #         self.weights = {}
    #         self.gradient = {}  
    #         # print(f"Shape of self.history_gradient: {self.history_gradient.shape}")
    #         # print(f"client lwn self.history_weights is {self.history_weights.shape}")
    #         # print(f"Shape of self.history_deltaweight: {self.history_deltaweight.shape}")
    #         # print(f"client lwn self.history_weights is {self.history_deltagrad.shape}")            


    #         # 监督进度
    #         times += 1
    #         loss_list.append(loss.data.item())
    #         accuracy_list.append(float(100 * correctt / resamples))
    #         print("{}-client epoch{}:[{}/{}({:.0f})%]  Loss:{:.6f},Accuracy:{:.3f}".format(
    #             self.idx,
    #             epoch,
    #             resamples,
    #             epochs * len(batch_data.dataset) * local_epochs,
    #             100 * resamples / (epochs * len(batch_data.dataset) * local_epochs),
    #             loss.data.item(),
    #             float(100 * correctt / resamples)
    #         ))
    #         self.writer.add_scalar('Loss/train', loss.data.item(), epoch)
    #         self.writer.add_scalar('Accuracy/train', 100. * correctt / resamples, epoch)
    #         acc = self.test(test_batchdata)
    #         print(f"acc is {acc}")
    #         self.iterr += 1

    #     epochs = self.ssepochs
    #     local_epoch = 0
    #     epoch = 0
    #     self.history_lbfgs_weight.append(self.new_weights[-1])
    #     # print(f"client lwn self.history_lbfgs_weight is {self.history_lbfgs_weight}")      
    #     print()
    #     for epoch in range(epochs):
    #         self.wait_iterr()
    #         print(f"start c client{self.idx},self.history_deltaweight is {self.history_deltaweight}, self.history_deltagrad is {self.history_deltagrad}") 
    #         for i, tensor in enumerate(self.history_deltaweight):
    #             print(f"Shape of tensor {i}: {tensor.shape}")
    #         hvp = self.lbfgs(self.history_deltaweight, self.history_deltagrad, self.history_lbfgs_weight[-1]-self.history_weights[self.ssepochs + epoch])
    #         lbfgs_grad = self.history_gradient[self.ssepochs + epoch] + hvp
    #         lbfgs_weight = gamma* self.history_lbfgs_weight[-1] - lr*lbfgs_grad
    #         basehvp = lbfgs_weight - self.history_weights[self.ssepochs + epoch]
    #         print(f"lbfgs_weight is {lbfgs_weight}, basehvp is {basehvp} ")
    #         self.history_lbfgs_weight.append(lbfgs_weight)
    #         self.history_lbfgs_grad.append(lbfgs_grad)

    #     self.writer.close()                    
    #     return times, loss_list, accuracy_list, self.idx

    # def save_gradients(self, epoch):
    #     """Save the all_gradients dictionary containing gradients from all clients."""
    #     with open(f'client_{self.idx}_all_gradients_epoch_{epoch}.pkl', 'wb') as f:
    #         pickle.dump(self.all_gradients, f)
    #     #print(f"All gradients saved for client {self.idx} at epoch {epoch}")
    #     self.all_gradients = {}

    # ##################################################################
    # ##Weight
    # def update_weights(self, org_weight):
    #     total_weights = org_weight.clone().detach()
    #     # Create a list of weights to avoid RuntimeError during iteration
    #     for weight in list(self.weights.values()):
    #         total_weights += weight
    #     average_weights = total_weights / (len(self.weights) + 1)
    #     print(f"client {self.idx} average_weights is {average_weights}")   
    #     # 将聚合后的权重向量分配回模型的每个参数
    #     offset = 0
    #     for param in self.net.parameters():
    #         numel = param.numel()
    #         param.data.copy_(average_weights[offset:offset + numel].view(param.size()))
    #         offset += numel
    #     # 清理以便下一轮迭代
    #     #average_weights = torch.cat(average_weights, dim=0)
    #     self.history_weights.append(average_weights)

    # def update_grad(self, param_list):
    #     print("update_grad")
    #     # 将所有收到的梯度向量以及自己的梯度向量聚合
    #     total_gradient = param_list.clone().detach()
    #     for grad in self.gradients.values():
    #         total_gradient += grad
    #     #result =  torch.cat(total_gradient, dim=0)
    #     #print(f"client {self.idx} is total_gradient is {total_gradient}")
    #     self.history_gradient.append(total_gradient)
    
    # def delta_grad(self, param_list,epoch):
    #     print("update_grad")
    #     # 将所有收到的梯度向量以及自己的梯度向量聚合
    #     total_gradient = param_list.clone().detach()
    #     for grad in self.gradients.values():
    #         total_gradient += grad
    #     deltagrad = param_list -  self.history_gradient[epoch]
    #     if len(self.history_deltagrad) > 10:
    #         print("g pop")
    #         self.history_deltagrad.pop(0)  # 移除最老的 ΔG        
    #     self.history_deltagrad.append(deltagrad)
    #     #print(f"in epoch{epoch} client {self.idx} is deltagrad  is {total_gradient};deltagrad is {deltagrad}; self.history_deltagrad is {self.history_deltagrad}")

    # def delta_weight(self, org_weight,epoch):
    #     total_weights = org_weight.clone().detach()
    #     for weight in self.weights.values():
    #         total_weights += weight
    #     average_weights = total_weights / (len(self.weights) + 1)   

    #     deltaweight = average_weights - self.history_weights[epoch]
    #     if len(self.history_deltaweight) > 10:
    #         print("w pop")
    #         self.deltaw.pop(0)  # 移除最老的 ΔW
    #     self.history_deltaweight.append(deltaweight)         
    #     # 将聚合后的权重向量分配回模型的每个参数
    #     offset = 0
    #     for param in self.net.parameters():
    #         numel = param.numel()
    #         param.data.copy_(average_weights[offset:offset + numel].view(param.size()))
    #         offset += numel
    #     self.new_weights.append(average_weights)
    #     print(f"client {self.idx} self.history_deltaweight is {self.history_deltaweight}; average_weights is {average_weights}, self.new_weights is {self.new_weights}")   

    # def receive_weights_from_neighbor(self, idx, weight,grad):
    #     #print("receive")
    #     # 接收并存储权重向量
    #     self.weights[idx] = weight
    #     self.gradients[idx] = grad
    #     #self.history_gradient[iter].append(gradient[idx])
        
    # def send_weights_to_neighbor(self,neighbors,org_weight, param_list, iter):
    #     #print("check")
    #     # 发送最新的 org_weight 而不是模型的参数
    #     for neighbor in neighbors:
    #         # 确保发送的是最后一次迭代的权重向量
    #         neighbor.receive_weights_from_neighbor(self.idx, org_weight, param_list)
            
    # # 等待接受梯度
    # def wait_weights(self, epoch):
    #     while True:
    #         if len(self.weights) != self.neighbors_num and len(self.gradients) != self.neighbors_num:
    #             continue
    #         else:
    #             print(f"client {self.idx} finish wait_weights at {epoch}!")
    #             break

    # # 等待同一个iter
    # def wait_iter(self):
    #     while True:
    #         is_same = True
    #         # 遍历所有邻居
    #         for neighbor in self.neighbors:
    #             is_same = is_same & (neighbor.iter == self.iter)& ( neighbor.check == self.check)
    #         if is_same:
    #             return
    #         else:
    #             continue
    
    # def wait_iterr(self):
    #     while True:
    #         is_same = True
    #         # 遍历所有邻居
    #         for neighbor in self.neighbors:
    #             is_same = is_same & (neighbor.iterr == self.iterr)& ( neighbor.check == self.check)
    #         if is_same:
    #             return
    #         else:
    #             continue
    
    #     # 等待同一个iter
    # def wait_rom(self):
    #     while True:
    #         is_same = True
    #         # 遍历所有邻居
    #         for neighbor in self.neighbors:
    #             is_same = is_same & (len(neighbor.neighbors) == len(self.neighbors))
    #         if is_same:
    #             return
    #         else:
    #             continue

    
    # def save_weights(self, epoch):
    #     # 重新构建权重向量
    #     org_weight = torch.cat([param.data.view(-1) for param in self.net.parameters()])
    #     # 保存权重向量
    #     file_path = f'client_{self.idx}_weights_epoch_{epoch}.pt'
    #     torch.save(org_weight, file_path)
    #     #print(f"Weight vector saved for client {self.idx} at epoch {epoch}")
        
        
    # def lbfgs(self, S_k_list, Y_k_list, v):
    #     curr_S_k = torch.cat(S_k_list, dim=1)
    #     curr_Y_k = torch.cat(Y_k_list, dim=1)
    #     print(f"Shape of curr_S_k: {curr_S_k.shape}")
    #     print(f"Shape of curr_Y_k: {curr_Y_k.shape}")
    #     S_k_time_Y_k = torch.matmul(curr_S_k.t(), curr_Y_k)
    #     S_k_time_S_k = torch.matmul(curr_S_k.t(), curr_S_k)
    #     R_k = np.triu(S_k_time_Y_k.numpy())
    #     L_k = S_k_time_Y_k - torch.tensor(R_k).to(v.device)
    #     sigma_k = torch.matmul(Y_k_list[-1].t(), S_k_list[-1]) / torch.matmul(S_k_list[-1].t(), S_k_list[-1])
    #     D_k_diag = torch.diag(S_k_time_Y_k)
    #     upper_mat = torch.cat([sigma_k * S_k_time_S_k, L_k], dim=1)
    #     lower_mat = torch.cat([L_k.t(), -torch.diag(D_k_diag)], dim=1)
    #     mat = torch.cat([upper_mat, lower_mat], dim=0)
    #     mat_inv = torch.inverse(mat)

    #     approx_prod = sigma_k * v
    #     p_mat = torch.cat([torch.matmul(curr_S_k.t(), sigma_k * v), torch.matmul(curr_Y_k.t(), v)], dim=0)
    #     approx_prod -= torch.matmul(torch.matmul(torch.cat([sigma_k * curr_S_k, curr_Y_k], dim=1), mat_inv), p_mat)
    #     return approx_prod

    # # def lbfgs(self, S_k_list, Y_k_list, v):
    # #         curr_S_k = np.concatenate(S_k_list, axis=1)
    # #         curr_Y_k = np.concatenate(Y_k_list, axis=1)
    # #         S_k_time_Y_k = np.matmul(curr_S_k.T, curr_Y_k)
    # #         S_k_time_S_k = np.matmul(curr_S_k.T, curr_S_k)

    # #         R_k = np.triu(S_k_time_Y_k)
    # #         L_k = S_k_time_Y_k - np.array(R_k)
    # #         sigma_k = np.matmul(Y_k_list[-1].T, S_k_list[-1]) / \
    # #             (np.matmul(S_k_list[-1].T, S_k_list[-1]))
    # #         D_k_diag = np.diag(S_k_time_Y_k)
    # #         upper_mat = np.concatenate([sigma_k * S_k_time_S_k, L_k], axis=1)
    # #         lower_mat = np.concatenate([L_k.T, -np.diag(D_k_diag)], axis=1)
    # #         mat = np.concatenate([upper_mat, lower_mat], axis=0)
    # #         mat_inv = np.linalg.inv(mat)

    # #         approx_prod = sigma_k * v
    # #         p_mat = np.concatenate([np.matmul(curr_S_k.T, sigma_k * v), 
    # #             np.matmul(curr_Y_k.T, v)], axis=0)
    # #         approx_prod -= np.matmul(np.matmul(np.concatenate([sigma_k * \
    # #             curr_S_k, curr_Y_k], axis=1), mat_inv), p_mat)

    # #         return approx_prod






    # def test(self, test_loader):
    #     self.net.eval()  # 设置模型为评估模式
    #     correct = 0
    #     total = 0
    #     with torch.no_grad():  # 测试时不计算梯度
    #         for batch_idx, (x, y) in enumerate(test_loader):
    #             x, y = x.to(self.device), y.view(x.shape[0]).to(self.device)
    #             outputs = self.net(x)
    #             _, predicted = torch.max(outputs.data, 1)
    #             total += y.size(0)
    #             correct += (predicted == y).sum().item()
    #     accuracy = 100 * correct / total
    #     print(f"Test Accuracy: {accuracy}%")
    #     return accuracy
