import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

# ==================== 1. 超参数设置 ====================
class Config:
    # 训练参数
    batch_size = 128
    learning_rate = 1e-4
    epochs = 50
    
    # 扩散过程参数
    timesteps = 1000  # 总时间步数
    beta_start = 1e-4
    beta_end = 0.02
    
    # 模型参数
    image_size = 28  # MNIST图像大小
    channels = 1     # 灰度图
    hidden_dim = 128

config = Config()

# ==================== 2. 扩散过程参数计算 ====================
# 计算线性增长的beta序列
betas = torch.linspace(config.beta_start, config.beta_end, config.timesteps)
alphas = 1. - betas
alphas_cumprod = torch.cumprod(alphas, dim=0)  # α的连乘，用于直接计算任意t时刻的xt
alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)  # 对齐时间步

# 用于计算的常量
sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
sqrt_one_minus_alphas_cumprod = torch.sqrt(1. - alphas_cumprod)
reciprocal_sqrt_alphas = 1. / torch.sqrt(alphas)
sqrt_betas = torch.sqrt(betas)

# ==================== 3. 前向扩散过程函数 ====================
def forward_diffusion(x0, t, noise=None):
    """
    前向扩散过程：根据公式直接从x0计算xt
    x_t = sqrt(α_cumprod_t) * x0 + sqrt(1 - α_cumprod_t) * ε
    """
    if noise is None:
        noise = torch.randn_like(x0)
    
    # 获取对应时间步的系数
    sqrt_alpha_cumprod_t = sqrt_alphas_cumprod[t].reshape(-1, 1, 1, 1)
    sqrt_one_minus_alpha_cumprod_t = sqrt_one_minus_alphas_cumprod[t].reshape(-1, 1, 1, 1)
    
    # 计算加噪后的图像
    xt = sqrt_alpha_cumprod_t * x0 + sqrt_one_minus_alpha_cumprod_t * noise
    return xt, noise

# ==================== 4. 神经网络模型定义 ====================
class TimeEmbedding(nn.Module):
    """时间步嵌入层，将时间步t转换为向量表示"""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        
    def forward(self, t):
        # 正弦位置编码
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=t.device) * -emb)
        emb = t[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        return emb

class DenoisingModel(nn.Module):
    """去噪网络，预测添加到图像中的噪声"""
    def __init__(self):
        super().__init__()
        
        # 时间嵌入
        self.time_embed = nn.Sequential(
            TimeEmbedding(config.hidden_dim),
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.ReLU()
        )
        
        # 简单的UNet-like结构
        self.encoder = nn.Sequential(
            nn.Conv2d(config.channels, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, config.hidden_dim, 3, padding=1),
            nn.ReLU()
        )
        
        # 中间层融合时间信息
        self.middle = nn.Sequential(
            nn.Conv2d(config.hidden_dim, config.hidden_dim, 3, padding=1),
            nn.ReLU()
        )
        
        # 解码器
        self.decoder = nn.Sequential(
            nn.Conv2d(config.hidden_dim, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, config.channels, 3, padding=1)
        )
        
        # 时间投影层
        self.time_proj = nn.Linear(config.hidden_dim, config.hidden_dim)
        
    def forward(self, x, t):
        # 时间嵌入
        t_emb = self.time_embed(t)
        t_emb = self.time_proj(t_emb)
        t_emb = t_emb.view(-1, config.hidden_dim, 1, 1)
        
        # 编码
         
        # 融合时间信息
        h = h + t_emb  # 时间条件注入
        
        # 中间处理
        h = self.middle(h)
        
        # 解码
        return self.decoder(h)

# ==================== 5. 损失函数 ====================
def diffusion_loss(model, x0, t):
    """
    扩散模型的损失函数：预测噪声与真实噪声的MSE损失
    """
    # 生成随机噪声
    noise = torch.randn_like(x0)
    
    # 前向扩散过程：给x0添加噪声得到xt
    xt, true_noise = forward_diffusion(x0, t, noise)
    
    # 模型预测噪声
    predicted_noise = model(xt, t)
    
    # 计算均方误差损失
    loss = F.mse_loss(predicted_noise, true_noise)
    return loss

# ==================== 6. 反向采样过程 ====================
@torch.no_grad()
def sample(model, num_samples=16):
    """
    从随机噪声开始，通过反向过程生成样本
    """
    model.eval()
    
    # 从标准正态分布采样初始噪声
    x = torch.randn((num_samples, config.channels, config.image_size, config.image_size))
    
    # 逐步去噪
    for i in reversed(range(config.timesteps)):
        t = torch.full((num_samples,), i, dtype=torch.long)
        
        # 预测噪声
        predicted_noise = model(x, t)
        
        # 计算均值（去噪方向）
        alpha_t = alphas[t].reshape(-1, 1, 1, 1)
        alpha_cumprod_t = alphas_cumprod[t].reshape(-1, 1, 1, 1)
        beta_t = betas[t].reshape(-1, 1, 1, 1)
        
        if i > 0:
            noise = torch.randn_like(x)
        else:
            noise = torch.zeros_like(x)
        
        # 根据公式计算x_{t-1}
        x = (1 / torch.sqrt(alpha_t)) * (
            x - ((1 - alpha_t) / torch.sqrt(1 - alpha_cumprod_t)) * predicted_noise
        ) + torch.sqrt(beta_t) * noise
    
    model.train()
    return x

# ==================== 7. 训练循环 ====================
def train_diffusion_model():
    # 数据加载（以MNIST为例）
    transform = transforms.Compose([
        transforms.Resize(config.image_size),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    
    dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
    dataloader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True)
    
    # 初始化模型和优化器
    model = DenoisingModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    
    # 训练循环
    for epoch in range(config.epochs):
        total_loss = 0
        for batch_idx, (x0, _) in enumerate(dataloader):
            optimizer.zero_grad()
            
            # 随机选择时间步
            t = torch.randint(0, config.timesteps, (x0.size(0),))
            
            # 计算损失
            loss = diffusion_loss(model, x0, t)
            
            # 反向传播
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
            if batch_idx % 100 == 0:
                print(f'Epoch {epoch} [{batch_idx}/{len(dataloader)}] Loss: {loss.item():.4f}')
        
        # 每个epoch结束后采样查看生成效果
        if epoch % 5 == 0:
            samples = sample(model, 16)
            # 这里可以添加保存生成样本的代码
            print(f'Epoch {epoch} Average Loss: {total_loss/len(dataloader):.4f}')
    
    return model

# ==================== 8. 使用示例 ====================
if __name__ == "__main__":
    # 训练模型
    trained_model = train_diffusion_model()
    
    # 生成新样本
    generated_images = sample(trained_model, 16)
    
    # 可视化生成结果
    fig, axes = plt.subplots(4, 4, figsize=(8, 8))
    for i, ax in enumerate(axes.flat):
        ax.imshow(generated_images[i].squeeze().cpu().numpy(), cmap='gray')
        ax.axis('off')
    plt.tight_layout()
    plt.savefig('generated_samples.png')
    plt.show()