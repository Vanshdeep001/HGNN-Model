import torch
import torch.nn as nn
import torch.nn.functional as F
from models.layers import HGNN_conv


class DeepHGNN(nn.Module):
    """Deeper HGNN with configurable number of layers"""
    def __init__(self, in_ch, n_class, n_hid, dropout=0.5, num_layers=3):
        super(DeepHGNN, self).__init__()
        self.dropout = dropout
        self.num_layers = num_layers
        
        # Create layers dynamically
        self.layers = nn.ModuleList()
        
        # First layer
        self.layers.append(HGNN_conv(in_ch, n_hid))
        
        # Hidden layers
        for _ in range(num_layers - 2):
            self.layers.append(HGNN_conv(n_hid, n_hid))
        
        # Output layer
        self.layers.append(HGNN_conv(n_hid, n_class))
        
    def forward(self, x, G):
        # Forward through all layers except the last one
        for i, layer in enumerate(self.layers[:-1]):
            x = F.relu(layer(x, G))
            x = F.dropout(x, self.dropout, training=self.training)
        
        # Final layer without activation
        x = self.layers[-1](x, G)
        return x


class ResidualHGNN(nn.Module):
    """HGNN with residual connections for deeper networks"""
    def __init__(self, in_ch, n_class, n_hid, dropout=0.5, num_layers=4):
        super(ResidualHGNN, self).__init__()
        self.dropout = dropout
        self.num_layers = num_layers
        
        # Input projection
        self.input_proj = HGNN_conv(in_ch, n_hid)
        
        # Residual blocks
        self.residual_blocks = nn.ModuleList()
        for _ in range(num_layers - 2):
            self.residual_blocks.append(ResidualBlock(n_hid, dropout))
        
        # Output layer
        self.output_layer = HGNN_conv(n_hid, n_class)
        
    def forward(self, x, G):
        # Input projection
        x = F.relu(self.input_proj(x, G))
        x = F.dropout(x, self.dropout, training=self.training)
        
        # Residual blocks
        for block in self.residual_blocks:
            x = block(x, G)
        
        # Output layer
        x = self.output_layer(x, G)
        return x


class ResidualBlock(nn.Module):
    """Residual block for HGNN"""
    def __init__(self, n_hid, dropout=0.5):
        super(ResidualBlock, self).__init__()
        self.dropout = dropout
        self.hgc1 = HGNN_conv(n_hid, n_hid)
        self.hgc2 = HGNN_conv(n_hid, n_hid)
        
    def forward(self, x, G):
        residual = x
        
        x = F.relu(self.hgc1(x, G))
        x = F.dropout(x, self.dropout, training=self.training)
        x = self.hgc2(x, G)
        
        # Residual connection
        x = x + residual
        x = F.relu(x)
        
        return x


class AttentionHGNN(nn.Module):
    """HGNN with attention mechanism"""
    def __init__(self, in_ch, n_class, n_hid, dropout=0.5, num_layers=3, num_heads=4):
        super(AttentionHGNN, self).__init__()
        self.dropout = dropout
        self.num_layers = num_layers
        self.num_heads = num_heads
        
        # Input projection
        self.input_proj = HGNN_conv(in_ch, n_hid)
        
        # Attention layers
        self.attention_layers = nn.ModuleList()
        for _ in range(num_layers - 1):
            self.attention_layers.append(
                MultiHeadAttention(n_hid, num_heads, dropout)
            )
        
        # Output layer
        self.output_layer = HGNN_conv(n_hid, n_class)
        
    def forward(self, x, G):
        # Input projection
        x = F.relu(self.input_proj(x, G))
        x = F.dropout(x, self.dropout, training=self.training)
        
        # Attention layers
        for attention_layer in self.attention_layers:
            x = attention_layer(x, G)
        
        # Output layer
        x = self.output_layer(x, G)
        return x


class MultiHeadAttention(nn.Module):
    """Multi-head attention for HGNN"""
    def __init__(self, n_hid, num_heads, dropout=0.5):
        super(MultiHeadAttention, self).__init__()
        self.n_hid = n_hid
        self.num_heads = num_heads
        self.head_dim = n_hid // num_heads
        
        assert n_hid % num_heads == 0, "n_hid must be divisible by num_heads"
        
        self.query = HGNN_conv(n_hid, n_hid)
        self.key = HGNN_conv(n_hid, n_hid)
        self.value = HGNN_conv(n_hid, n_hid)
        self.out_proj = HGNN_conv(n_hid, n_hid)
        
        self.dropout = dropout
        
    def forward(self, x, G):
        batch_size, seq_len, _ = x.shape
        
        # Linear projections
        Q = self.query(x, G)  # [batch_size, seq_len, n_hid]
        K = self.key(x, G)   # [batch_size, seq_len, n_hid]
        V = self.value(x, G) # [batch_size, seq_len, n_hid]
        
        # Reshape for multi-head attention
        Q = Q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = F.dropout(attn_weights, self.dropout, training=self.training)
        
        # Apply attention to values
        out = torch.matmul(attn_weights, V)
        
        # Reshape back
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, self.n_hid)
        
        # Output projection
        out = self.out_proj(out, G)
        
        # Residual connection and layer norm
        out = out + x
        out = F.relu(out)
        
        return out


class WideHGNN(nn.Module):
    """Wide HGNN with multiple parallel branches"""
    def __init__(self, in_ch, n_class, n_hid, dropout=0.5, num_branches=3):
        super(WideHGNN, self).__init__()
        self.dropout = dropout
        self.num_branches = num_branches
        
        # Input projection
        self.input_proj = HGNN_conv(in_ch, n_hid)
        
        # Parallel branches
        self.branches = nn.ModuleList()
        for _ in range(num_branches):
            branch = nn.Sequential(
                HGNN_conv(n_hid, n_hid),
                nn.ReLU(),
                nn.Dropout(dropout),
                HGNN_conv(n_hid, n_hid)
            )
            self.branches.append(branch)
        
        # Fusion layer
        self.fusion = HGNN_conv(n_hid * num_branches, n_hid)
        
        # Output layer
        self.output_layer = HGNN_conv(n_hid, n_class)
        
    def forward(self, x, G):
        # Input projection
        x = F.relu(self.input_proj(x, G))
        x = F.dropout(x, self.dropout, training=self.training)
        
        # Process through parallel branches
        branch_outputs = []
        for branch in self.branches:
            branch_out = branch[0](x, G)  # First HGNN_conv
            branch_out = F.relu(branch_out)
            branch_out = F.dropout(branch_out, self.dropout, training=self.training)
            branch_out = branch[3](branch_out, G)  # Second HGNN_conv
            branch_outputs.append(branch_out)
        
        # Concatenate branch outputs
        x = torch.cat(branch_outputs, dim=-1)
        
        # Fusion
        x = F.relu(self.fusion(x, G))
        x = F.dropout(x, self.dropout, training=self.training)
        
        # Output
        x = self.output_layer(x, G)
        return x


class AdaptiveHGNN(nn.Module):
    """Adaptive HGNN that adjusts layer connections based on input"""
    def __init__(self, in_ch, n_class, n_hid, dropout=0.5, num_layers=4):
        super(AdaptiveHGNN, self).__init__()
        self.dropout = dropout
        self.num_layers = num_layers
        
        # Input projection
        self.input_proj = HGNN_conv(in_ch, n_hid)
        
        # Adaptive layers
        self.adaptive_layers = nn.ModuleList()
        for _ in range(num_layers - 1):
            self.adaptive_layers.append(AdaptiveLayer(n_hid, dropout))
        
        # Output layer
        self.output_layer = HGNN_conv(n_hid, n_class)
        
    def forward(self, x, G):
        # Input projection
        x = F.relu(self.input_proj(x, G))
        x = F.dropout(x, self.dropout, training=self.training)
        
        # Adaptive layers
        for layer in self.adaptive_layers:
            x = layer(x, G)
        
        # Output layer
        x = self.output_layer(x, G)
        return x


class AdaptiveLayer(nn.Module):
    """Adaptive layer that learns to skip or use connections"""
    def __init__(self, n_hid, dropout=0.5):
        super(AdaptiveLayer, self).__init__()
        self.dropout = dropout
        
        # Main path
        self.main_path = HGNN_conv(n_hid, n_hid)
        
        # Skip path
        self.skip_path = HGNN_conv(n_hid, n_hid)
        
        # Gating mechanism
        self.gate = nn.Sequential(
            nn.Linear(n_hid, n_hid),
            nn.Sigmoid()
        )
        
    def forward(self, x, G):
        # Main path
        main_out = F.relu(self.main_path(x, G))
        main_out = F.dropout(main_out, self.dropout, training=self.training)
        
        # Skip path
        skip_out = self.skip_path(x, G)
        
        # Gating
        gate_weights = self.gate(x)
        
        # Adaptive combination
        out = gate_weights * main_out + (1 - gate_weights) * skip_out
        out = F.relu(out)
        
        return out
