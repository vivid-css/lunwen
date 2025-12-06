import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

class GCNNet(nn.Module):
    def __init__(self, data, args):
        super(GCNNet, self).__init__()
        self.args = args
        # 动态获取输入维度
        input_dim = data.num_features
        # 动态获取输出维度 (适配 PyG 2.x data.num_classes 可能不存在的情况)
        if hasattr(data, 'num_classes'):
            output_dim = data.num_classes
        else:
            # 简单的 fallback，通常 Cora 是 7
            output_dim = 7 
            
        hidden_dim = args.dim
        
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, output_dim)
        self.dropout = 0.5

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        
        # Layer 1
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        
        # Layer 2
        x = self.conv2(x, edge_index)
        
        return F.log_softmax(x, dim=1)

    # 辅助函数：获取节点嵌入用于计算相似度
    def get_embedding(self, data):
        x, edge_index = data.x, data.edge_index
        with torch.no_grad():
            x = self.conv1(x, edge_index)
            return x # 返回第一层经过变换后的特征