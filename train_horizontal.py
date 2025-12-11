from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import ProcessPoolExecutor
from data.dataloader import DataLoader as DL
from data.preprocess import fashion_mnist_preprocess
from utlis.file_utls.yml_utils import read_yaml
from model.client.client_horizontal import Client
from model.model.resnet import ResNet, ResidualUnit,BottleNeck
import matplotlib.pyplot as plt
from torch.utils.tensorboard import SummaryWriter
import os
#import torch 


import torch
print(torch.cuda.is_available())
print(torch.cuda.device_count())
print(torch.cuda.get_device_name(0))


# 检查 CUDA 是否可用，并选择设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 定义多线程任务
def train(client: Client):
    return client.train()


if __name__ == '__main__':
    try:
        # 1.加载配置文件并获取配置信息
        config = read_yaml('horizontal_fl')
        data_path = config['data_path']
        client_num = config['client_num']
        lr = config['lr']
        epochs = config['epochs']
        local_epochs = config['local_epochs']
        bs = config['bs']
        gamma = config['gamma']
        sample_rate = config['sample_rate']

        # 2.加载训练数据
        dl = DL(data_path)
        mnist = dl.load_horizontal_data(True, [224, 224])
        test_mnist = dl.load_horizontal_data(False, [224, 224])

        print("Training dataset structure:")
        print(f"Data shape: {mnist.data.shape}")
        print(f"Target shape: {mnist.targets.shape}")

        # 3.数据处理
        clients_data = fashion_mnist_preprocess(mnist, client_num, sample_rate)
        clients_testdata = fashion_mnist_preprocess(test_mnist, client_num, sample_rate)
        print("Processed training dataset structure:")
        for idx, client_data in enumerate(clients_data):
            print(f"Client {idx}: {len(client_data)} samples")

# # 查看处理后的测试数据集结构
#         print("\nProcessed test dataset structure:")
#         for idx, client_testdata in enumerate(clients_testdata):
#             print(f"Client {idx}: {len(client_testdata)} samples")


        # 4.创建client_num个client
        # """
        # Client(client_data,net,idx)
        #     client_data：客户端数据集
        #     net：训练的网络，这里使用 resnet18 ==> Resnet(block,layers,num_classes,lr,epochs,bs,gamma)
        #         block：使用瓶颈结构BottleNeck还是残差单元ResidualUnit
        #         layers：当前结构每层有多少个block
        #         num_classes：分类数
        #         lr：学习率
        #         epochs：训练次数
        #         bs：batch_size
        #         gamma：SGD参数
        # """
        # """
        #     若想使用resnet其他层数结构，若为深层resnet：
        #     1.将第一个参数残差块ResidualUnit改为瓶颈结构BottleNeck
        #     2.根据论文填写第二个参数层次[layer1,layer2...]
        # """
        # clients = [
        #     Client(clients_data, clients_testdata,ResNet(ResidualUnit, [2, 2, 2, 2], 10, lr, epochs, local_epochs, bs, gamma))]
        clients = Client(clients_data, clients_testdata, ResNet(BottleNeck, [2, 2, 2, 2], 10, lr, epochs, local_epochs, bs, gamma)) 

        # for client in clients:
        #     client.neighbors = [neighbor for neighbor in clients if neighbor != client]
        #tensorboard 配置    

        # 6.开始训练，多线程
        print("train start!")
        # executor = ThreadPoolExecutor(max_workers=client_num + 1)
        # tasks = [executor.submit(train, client) for client in clients]
        clients.train()
        # executor = ProcessPoolExecutor(max_workers=client_num)
        # tasks = [executor.submit(train, client) for client in clients]
        # 等待所有任务完成
        times = 0
        loss_list = []
        accuracy_list = []
        idx_list = []
        for task in tasks:
            times, loss, accuracy, idx = task.result()
            loss_list.append(loss)
            accuracy_list.append(accuracy)
            idx_list.append("client-" + str(idx))
        print("train end bye!")

        # 7.画图
        # 7.1 loss图
        plt.figure(1)
        x = [i for i in range(times)]
        y_list = []
        for loss in loss_list:
            y_list.append(loss)
        plt.title('loss')  # 折线图标题
        plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号
        plt.xlabel('times')  # x轴标题
        plt.ylabel('loss')  # y轴标题
        for y in y_list:
            plt.plot(x, y, marker='o', markersize=3)
        plt.legend(idx_list)  # 设置折线名称
        plt.savefig(os.getcwd() + os.sep + 'res' + os.sep + 'horizontal_loss_res_new.png')

        # 7.2 accuracy图
        plt.figure(2)
        x = [i for i in range(times)]
        y_list = []
        for accuracy in accuracy_list:
            y_list.append(accuracy)
        plt.title('accuracy')  # 折线图标题
        plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号
        plt.xlabel('times')  # x轴标题
        plt.ylabel('accuracy')  # y轴标题
        for y in y_list:
            plt.plot(x, y, marker='o', markersize=3)
        plt.legend(idx_list)  # 设置折线名称
        plt.savefig(os.getcwd() + os.sep + 'res' + os.sep + 'horizontal_accuracy_res_new.png')
        
    except KeyboardInterrupt:
        print("Training interrupted by user.")
        executor.shutdown(wait=False)  # 立即关闭所有线程
        print("All threads have been terminated.")