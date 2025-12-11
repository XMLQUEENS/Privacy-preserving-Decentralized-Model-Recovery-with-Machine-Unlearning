import pickle
import torch
import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import DataLoader
from model.model.resnet import ResNet
import pdb
import pickle
import time


# # 替换此处的'your_file.pkl'为你的pkl文件路径
# with open('client_0_all_gradients_epoch_0.pkl', 'rb') as file:
#     data = pickle.load(file)
#     all_weights = data['all_weights']  # Dictionary: Client IDs to their weights
#     aggregated_weights = data['aggregated_weights']  # List: Aggregated weights at each epoch

#     # Step 2: Access specific weights
#     # For example, to access the weights of client 2
#     client_2_weights = all_weights[2]

#     #To access the aggregated weights at the end of epoch 5
#     epoch_5_aggregated_weights = aggregated_weights[5]
#     #print(client_2_weights)
#     print(f"Loaded data type: {type(data)}")
#     if isinstance(data, dict):
#         for key, value in data.items():
#             print(f"Key: {key}, Value type: {type(value)}")
#             if isinstance(value, list):
#                 # If the value is a list, check the type of the list elements
#                 for item in value:
#                     print(f"List item type: {type(item)}")
#                     # If the item is a tensor, print its size
#                     if hasattr(item, 'size'):
#                         print(f"Tensor size: {item.size()}")




# # 替换此处的'your_file.pkl'为你的pkl文件路径
# with open('client_0_all_gradients_epoch_5.pkl', 'rb') as file:
#     data = pickle.load(file)
#     print(f"Loaded data type: {type(data)}")

#     # 确保数据是字典类型，并且包含梯度信息
#     if isinstance(data, dict):
#         for key, value in data.items():
#             print(f"Client ID: {key}, Value type: {type(value)}")
#             if isinstance(value, dict):
#                 # 如果值是字典，遍历该字典（假设它包含梯度）
#                 for param_name, grad in value.items():
#                     print(f"Parameter: {param_name}, Gradient type: {type(grad)}")
#                     if isinstance(grad, torch.Tensor):
#                         print(f"Gradient size: {grad.size()}")
#                         # 如果需要，还可以打印出具体的梯度值
#                         # print(grad)
#     for client_id, gradients in data.items():
#         print(f"\nClient ID: {client_id}, Total Parameters: {len(gradients)}")
#     for param_name, grad in gradients.items():
#         print(f"  Parameter: {param_name}, Gradient type: {type(grad)}, Gradient size: {grad.size()}")
#         # 打印梯度的前几个值作为示例
#         print(f"  Gradient sample values: {grad.flatten()[:5]}")  # 打印扁平化后的前5个梯度值


import pickle

num_epochs = 2  # 假设总共有50轮epoch

# for epoch in range(1, num_epochs + 1):
#     # 读取保存的梯度信息文件
#     file_name = f'client_1_all_gradients_epoch_{epoch}.pkl'
#     with open(file_name, 'rb') as f:
#         all_gradients = pickle.load(f)
    
#     # 打印当前epoch的第一个客户端的梯度信息
#     print(f"Epoch {epoch} gradients for client 1:")
#     gradients = all_gradients[1]  # 假设第一个客户端的索引是1
#     for param_name, gradient in gradients.items():
#         print(f"\tParameter: {param_name}, Gradient: {gradient}")
for epoch in range(1, num_epochs + 1):
    # 读取保存的梯度信息文件
    file_name = f'client_1_all_gradients_epoch_{epoch}.pkl'
    with open(file_name, 'rb') as f:
        all_gradients = pickle.load(f)
    
    # 计算当前epoch的总体梯度数目
    total_gradients = sum(len(gradients) for gradients in all_gradients.values())
    
    # 打印当前epoch的总体梯度数目
    print(f"Epoch {epoch} total gradients: {total_gradients}")














# weights_path = 'client_0_updated_weights_epoch_0.pth'  # Adjust the path as necessary
# loaded_weights = torch.load(weights_path)

# # Now, print out the data structure of the loaded weights
# print(f"Type of loaded weights: {type(loaded_weights)}")
# for param_name, weight in loaded_weights.items():
#     print(f"Parameter name: {param_name}")
#     print(f"Weight shape: {weight.shape}")
#     print(f"Weight data type: {weight.dtype}")
#     # Optionally, print the first few weights for inspection
#     print(f"Sample weights: {weight.flatten()[:5]}")
# print("___________________________________________________________________________________________")
# print("___________________________________________________________________________________________")
# print("___________________________________________________________________________________________")
# print("___________________________________________________________________________________________")
# print("___________________________________________________________________________________________")
# print("___________________________________________________________________________________________")
# print("___________________________________________________________________________________________")
# print("___________________________________________________________________________________________")
# print("___________________________________________________________________________________________")
# weights_path = 'client_1_updated_weights_epoch_0.pth'  # Adjust the path as necessary
# loaded_weights = torch.load(weights_path)
# # Now, print out the data structure of the loaded weights
# print(f"Type of loaded weights: {type(loaded_weights)}")
# for param_name, weight in loaded_weights.items():
#     print(f"Parameter name: {param_name}")
#     print(f"Weight shape: {weight.shape}")
#     print(f"Weight data type: {weight.dtype}")
#     # Optionally, print the first few weights for inspection
#     print(f"Sample weights: {weight.flatten()[:5]}")
# print("___________________________________________________________________________________________")
# print("___________________________________________________________________________________________")
# print("___________________________________________________________________________________________")
# print("___________________________________________________________________________________________")
# print("___________________________________________________________________________________________")
# print("___________________________________________________________________________________________")
# print("___________________________________________________________________________________________")
# print("___________________________________________________________________________________________")
# print("___________________________________________________________________________________________")






# # 加载聚合梯度
# with open('client_1_aggregated_gradients_epoch_0.pkl', 'rb') as f:
#     aggregated_gradients = pickle.load(f)

# # 输出聚合梯度的类型和内容
# print(f"Type of aggregated gradients: {type(aggregated_gradients)}")
# for param_name, grad in aggregated_gradients.items():
#     print(f"Parameter: {param_name}, Gradient type: {type(grad)}, Gradient size: {grad.size()}")
#     print(f"Gradient sample values: {grad.flatten()[:5]}")  # 打印前5个梯度值



