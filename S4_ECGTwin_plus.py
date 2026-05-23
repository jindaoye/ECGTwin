import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor 
from typing import List
from einops import rearrange, repeat
from module.Embedder import TimestepEmbedder, RoPEEmbedder, PositionalEmbedder

# ==========================================
# 0. JIT 加速扫描函数 (纯实数算术版)
# ==========================================
@torch.jit.script
def s4_scan_jit(u_t: Tensor, 
                A_bar_real: Tensor, A_bar_imag: Tensor, 
                B_bar_real: Tensor, B_bar_imag: Tensor, 
                C_real: Tensor, C_imag: Tensor, 
                x_init_real: Tensor, x_init_imag: Tensor) -> Tensor:
    """
    手动实现复数运算，彻底避开 PyTorch Complex Autograd 的 Bug。
    所有输入输出均为 FP32 实数。
    """
    L = u_t.shape[0]
    ys = torch.jit.annotate(List[Tensor], [])
    
    x_real = x_init_real
    x_imag = x_init_imag
    
    for t in range(L):
        u_val = u_t[t] # [B, D]
        u_expanded = u_val.unsqueeze(-1)
        
        # === 1. B_bar * u ===
        # (Br + iBi) * u = (Br*u) + i(Bi*u)
        Bu_real = B_bar_real * u_expanded
        Bu_imag = B_bar_imag * u_expanded
        
        # === 2. A_bar * x ===
        # (Ar + iAi) * (xr + ixi) = (Ar*xr - Ai*xi) + i(Ar*xi + Ai*xr)
        Ax_real = A_bar_real * x_real - A_bar_imag * x_imag
        Ax_imag = A_bar_real * x_imag + A_bar_imag * x_real
        
        # === 3. Update State ===
        x_real = Ax_real + Bu_real
        x_imag = Ax_imag + Bu_imag
        
        # === 4. Output y = C * x (只取实部) ===
        # y = (Cr + iCi) * (xr + ixi)
        # Real(y) = Cr*xr - Ci*xi
        y_val_real = (C_real * x_real - C_imag * x_imag).sum(dim=-1)
        
        ys.append(y_val_real)
        
    y = torch.stack(ys, dim=2) # [B, D, L]
    return y

# ==========================================
# 1. 核心组件: HyperS4Layer
# ==========================================
class HyperS4Layer(nn.Module):
    def __init__(self, d_model, d_state=64, dropout=0.0):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state

        self.A_real = nn.Parameter(-0.5 * torch.ones(d_model, d_state))
        self.A_imag = nn.Parameter(torch.arange(d_state).float() * torch.pi) 
        
        self.hyper_dt = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, d_model)
        )
        self.hyper_C_real = nn.Linear(d_model, d_model * d_state)
        self.hyper_C_imag = nn.Linear(d_model, d_model * d_state)

        self.B_real = nn.Parameter(torch.randn(d_model, d_state))
        self.B_imag = nn.Parameter(torch.randn(d_model, d_state))

        self.dropout = nn.Dropout(dropout)

    def forward(self, u, identity):
        B_size, D, L = u.shape
        
        # === 1. 参数生成 ===
        dt_bias = torch.rand(D).to(u.device) * 3 - 4 
        log_dt = self.hyper_dt(identity) + dt_bias
        dt = torch.exp(log_dt).to(torch.float32)
        dt = torch.clamp(dt, min=0.001, max=0.1) 
        
        # 准备 C (拆分实虚部)
        C_real = self.hyper_C_real(identity).view(B_size, D, self.d_state).to(torch.float32)
        C_imag = self.hyper_C_imag(identity).view(B_size, D, self.d_state).to(torch.float32)
        
        # 准备 B (拆分实虚部)
        B_real = self.B_real.to(torch.float32)
        B_imag = self.B_imag.to(torch.float32)

        # 准备 A (拆分实虚部) - 强制 A_real 为负
        A_real_clamped = -torch.abs(self.A_real).to(torch.float32)
        A_imag = self.A_imag.to(torch.float32)
        
        # === 2. 离散化 (拆分计算) ===
        # Complex A = Ar + iAi
        # Complex dt = dt + i0
        # exp(A * dt) = exp(Ar*dt + i*Ai*dt) = exp(Ar*dt) * (cos(Ai*dt) + i*sin(Ai*dt))
        
        dt_unsqueeze = dt.unsqueeze(-1)
        exp_real = torch.exp(A_real_clamped.unsqueeze(0) * dt_unsqueeze) # 衰减项
        phase = A_imag.unsqueeze(0) * dt_unsqueeze                      # 相位项
        
        A_bar_real = exp_real * torch.cos(phase)
        A_bar_imag = exp_real * torch.sin(phase)
        
        # B_bar = (Br + iBi) * dt
        B_bar_real = B_real.unsqueeze(0) * dt_unsqueeze
        B_bar_imag = B_imag.unsqueeze(0) * dt_unsqueeze

        # === 3. 状态空间扫描 (调用纯实数 JIT) ===
        u_fp32 = u.to(torch.float32) 
        u_t = u_fp32.permute(2, 0, 1).contiguous() 
        
        # 初始化状态 (实部和虚部分开)
        x_init_real = torch.zeros(B_size, D, self.d_state, device=u.device)
        x_init_imag = torch.zeros(B_size, D, self.d_state, device=u.device)
        
        # 传入所有拆解后的 Tensor
        out = s4_scan_jit(u_t, 
                          A_bar_real, A_bar_imag, 
                          B_bar_real, B_bar_imag, 
                          C_real, C_imag, 
                          x_init_real, x_init_imag)
        
        # 兼容性处理
        if u.dtype == torch.float16 or u.dtype == torch.bfloat16:
            out = out.to(u.dtype)

        return out + u * self.dropout(out)

# ==========================================
# (Block 和 S4_ECGTwin 类保持不变)
# ==========================================
class S4DiTBlock_Hyper(nn.Module):
    def __init__(self, hidden_size, mlp_ratio=4.0, d_state=16):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size)
        self.hyper_s4 = HyperS4Layer(d_model=hidden_size, d_state=d_state)
        self.norm2 = nn.LayerNorm(hidden_size)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(mlp_hidden_dim, hidden_size)
        )

    def forward(self, x, c):
        res = x
        x = self.norm1(x).transpose(1, 2) 
        x = self.hyper_s4(x, c)           
        x = x.transpose(1, 2)             
        x = x + res
        res = x
        x = self.mlp(self.norm2(x))
        x = x + res
        return x

class S4_ECGTwin(nn.Module):
    def __init__(
        self,
        in_channels=12,
        hidden_size=256,
        text_embed_dim=768,
        pat_info_length=3,
        base_vector_dim=256,
        depth=6,
        num_heads=8, 
        mlp_ratio=4.0,
        d_state=16, 
        dropout=0.1,
        l_max=5000   
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = in_channels 
        self.x_embedder = nn.Linear(in_channels, hidden_size, bias=True)
        self.t_embedder = TimestepEmbedder(hidden_size)
        self.pos_embed = RoPEEmbedder(dim=hidden_size)
        self.ib_projector = nn.Linear(base_vector_dim, hidden_size)
        self.text_projector = nn.Linear(text_embed_dim + pat_info_length, hidden_size)
        self.blocks = nn.ModuleList([
            S4DiTBlock_Hyper(hidden_size=hidden_size, mlp_ratio=mlp_ratio, d_state=d_state) 
            for _ in range(depth)
        ])
        self.final_layer = nn.Linear(hidden_size, self.out_channels)
        self.initialize_weights()

    def initialize_weights(self):
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        for name, module in self.named_modules():
            if "hyper_s4" in name: 
                continue
            _basic_init(module)

    def forward(self, x, t, text_embed, text_embed_mask, p, base_vector, need_weights=False):
        x = x.transpose(2, 1) 
        x = self.x_embedder(x) 
        x = self.pos_embed(x) 
        t_emb = self.t_embedder(t) 
        b_emb = self.ib_projector(base_vector) 
        p_expanded = p.unsqueeze(1).repeat(1, text_embed.shape[1], 1)
        text_combined = torch.cat([text_embed, p_expanded], dim=-1)
        text_feat = self.text_projector(text_combined) 
        if text_embed_mask is not None:
            mask = text_embed_mask.unsqueeze(-1)
            text_global = (text_feat * mask).sum(dim=1) / (mask.sum(dim=1) + 1e-6)
        else:
            text_global = text_feat.mean(dim=1)
        c = t_emb + b_emb + text_global 
        for block in self.blocks:
            x = block(x, c)
        x = self.final_layer(x).transpose(2, 1) 
        return x