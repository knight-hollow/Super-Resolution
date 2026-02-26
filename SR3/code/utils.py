import os

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data.distributed import DistributedSampler

# Train utility functions
class Utils():
    def _gen_path(self, path):
        os.makedirs(path, exist_ok=True)
        return path + '/last.pt', path + '/old.pt'

    def exec_ema(self, train_net, sample_net, decay=0.9999):
        with torch.no_grad():
            for p_train, p_sample in zip(train_net.parameters(), sample_net.parameters()):
                p_sample.data.mul_(decay).add_(p_train.data, alpha=1 - decay)

    def get_states(self, path):
        """从本地加载最新的断点文件"""
        last_path = os.path.join(path, 'last.pt') #
        if not os.path.exists(last_path):
            return None
        # 使用 map_location='cpu' 确保跨设备（如从不同 GPU 到 MPS）加载的兼容性
        return torch.load(last_path, map_location='cpu') 

    def define_model(self, net, ngpus_per_node, virtual_device, device, master, mgpu, addr, port):
        """定义模型并移动到指定设备，支持单卡与分布式"""
        if mgpu:
            import torch.distributed as dist
            dist.init_process_group(backend='gloo', store=dist.TCPStore(addr, port, ngpus_per_node, master), world_size=ngpus_per_node, rank=virtual_device)
            net = torch.nn.parallel.DistributedDataParallel(net.to(device), device_ids=[device])
        else:
            net = net.to(device) #
        return net
    
    def load_model(self, net, weight):
        # 移除多余的 mgpu 参数，简化单卡加载逻辑
        net.load_state_dict(weight, strict=False)
        
    
    def is_divisible(self, dataset, ngpus_per_node):
        return len(dataset) % ngpus_per_node == 0