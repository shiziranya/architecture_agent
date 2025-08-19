import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Dataset, DataLoader
import math

# 1. 布局数据表示和处理
class LayoutDataset(Dataset):
    def __init__(self, data, max_num_elements=10):
        """
        data: 包含布局数据的列表，每个元素是一个字典，包含类别和几何参数
        """
        self.data = data
        self.max_num_elements = max_num_elements
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        layout = self.data[idx]
        # 处理布局数据，将其转换为模型可接受的格式
        # 例如，将每个元素的类别和几何参数转换为向量
        elements = []
        for element in layout['elements']:
            # 类别嵌入
            category_emb = F.one_hot(torch.tensor(element['category']), num_classes=10)
            # 几何参数 (x, y, width, height)
            geom_params = torch.tensor(element['geometry'])
            # 组合类别和几何信息
            element_repr = torch.cat([category_emb, geom_params])
            elements.append(element_repr)
        
        # 填充到固定长度
        if len(elements) < self.max_num_elements:
            padding = torch.zeros(self.max_num_elements - len(elements), elements[0].shape[0])
            elements = torch.cat([torch.stack(elements), padding])
        else:
            elements = torch.stack(elements[:self.max_num_elements])
        
        return {
            'elements': elements,
            'attributes': torch.tensor(layout['attributes'])  # 布局属性，如风格、主题等
        }

# 2. 时间步嵌入
class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        # 正弦余弦嵌入的频率参数
        self.pe = torch.zeros(1, dim)
        position = torch.arange(0, dim, dtype=torch.float).unsqueeze(0)
        div_term = torch.exp(torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim))
        self.pe[0, 0::2] = torch.sin(position * div_term)
        self.pe[0, 1::2] = torch.cos(position * div_term)
        self.pe = nn.Parameter(self.pe, requires_grad=False)
    
    def forward(self, t):
        # 将时间步t映射到嵌入空间
        return self.pe[:, t:t+1].repeat(1, self.dim)

# 3. 条件布局去噪器 (cLayoutDenoiser)
class cLayoutDenoiser(nn.Module):
    def __init__(self, element_dim, attr_dim, time_dim, num_layers=6, num_heads=8):
        super().__init__()
        self.element_embedding = nn.Linear(element_dim, element_dim)
        self.attr_embedding = nn.Linear(attr_dim, element_dim)
        self.time_embedding = TimeEmbedding(time_dim)
        self.time_proj = nn.Linear(time_dim, element_dim)
        
        # Transformer编码器层
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=element_dim, 
            nhead=num_heads, 
            dim_feedforward=4*element_dim,
            dropout=0.1,
            activation="gelu"
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # 输出层预测噪声
        self.output_proj = nn.Linear(element_dim, element_dim)
    
    def forward(self, x, t, attributes):
        """
        x: 带噪声的布局表示 [batch_size, num_elements, element_dim]
        t: 时间步 [batch_size]
        attributes: 布局属性 [batch_size, attr_dim]
        """
        batch_size, num_elements, _ = x.shape
        
        # 嵌入处理
        x_emb = self.element_embedding(x)
        attr_emb = self.attr_embedding(attributes).unsqueeze(1).repeat(1, num_elements, 1)
        time_emb = self.time_proj(self.time_embedding(t))
        time_emb = time_emb.unsqueeze(1).repeat(1, num_elements, 1)
        
        # 组合所有嵌入
        x_input = x_emb + attr_emb + time_emb
        
        # Transformer处理 (需要调整为序列格式)
        x_seq = x_input.permute(1, 0, 2)  # [num_elements, batch_size, element_dim]
        output = self.transformer_encoder(x_seq)
        output = output.permute(1, 0, 2)  # [batch_size, num_elements, element_dim]
        
        # 预测噪声
        noise_pred = self.output_proj(output)
        return noise_pred

# 4. 扩散过程和模型
class LayoutDM(nn.Module):
    def __init__(self, element_dim, attr_dim, time_dim, T=1000):
        super().__init__()
        self.denoiser = cLayoutDenoiser(element_dim, attr_dim, time_dim)
        self.T = T
        
        # 预计算扩散过程参数
        self.betas = torch.linspace(1e-4, 0.02, T)
        self.alphas = 1. - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1. - self.alphas_cumprod)
        
    def forward_process(self, x_0, t, noise=None):
        """执行前向扩散过程，将x_0转换为x_t"""
        if noise is None:
            noise = torch.randn_like(x_0)
            
        # 使用重参数化技巧
        return (
            self.sqrt_alphas_cumprod[t].unsqueeze(-1).unsqueeze(-1) * x_0 +
            self.sqrt_one_minus_alphas_cumprod[t].unsqueeze(-1).unsqueeze(-1) * noise
        )
    
    def training_step(self, x_0, attributes):
        """执行一个训练步骤"""
        batch_size = x_0.shape[0]
        
        # 随机采样时间步
        t = torch.randint(0, self.T, (batch_size,), device=x_0.device)
        
        # 前向扩散过程
        noise = torch.randn_like(x_0)
        x_t = self.forward_process(x_0, t, noise)
        
        # 预测噪声
        noise_pred = self.denoiser(x_t, t, attributes)
        
        # 计算损失 (MSE损失)
        loss = F.mse_loss(noise_pred, noise)
        return loss
    
    @torch.no_grad()
    def sample(self, attributes, num_elements):
        """从噪声中采样生成布局"""
        batch_size = attributes.shape[0]
        device = attributes.device
        
        # 从标准正态分布开始
        x_t = torch.randn(batch_size, num_elements, attributes.shape[1], device=device)
        
        # 反向过程
        for t in reversed(range(0, self.T)):
            t_tensor = torch.full((batch_size,), t, device=device, dtype=torch.long)
            
            # 预测噪声
            noise_pred = self.denoiser(x_t, t_tensor, attributes)
            
            if t > 0:
                # 添加随机噪声 (除了最后一步)
                noise = torch.randn_like(x_t)
            else:
                noise = 0
                
            # 计算alpha和sigma
            alpha_t = self.alphas[t]
            alpha_t_prev = self.alphas_cumprod[t-1] if t > 0 else torch.tensor(1.0, device=device)
            sigma_t = torch.sqrt(self.betas[t])
            
            # 反向步骤
            x_t = (
                1.0 / torch.sqrt(alpha_t) * 
                (x_t - (1 - alpha_t) / torch.sqrt(1 - self.alphas_cumprod[t]) * noise_pred) +
                sigma_t * noise
            )
            
        return x_t

# 5. 训练函数
def train_layoutdm(model, dataloader, optimizer, num_epochs, device):
    model.train()
    for epoch in range(num_epochs):
        total_loss = 0.0
        for batch in dataloader:
            elements = batch['elements'].to(device)
            attributes = batch['attributes'].to(device)
            
            # 零梯度
            optimizer.zero_grad()
            
            # 计算损失
            loss = model.training_step(elements, attributes)
            
            # 反向传播
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        # 打印训练进度
        avg_loss = total_loss / len(dataloader)
        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {avg_loss:.6f}")

# 6. 主函数示例
def main():
    # 示例参数
    element_dim = 256  # 元素表示维度
    attr_dim = 128     # 属性维度
    time_dim = 256     # 时间嵌入维度
    max_num_elements = 10  # 最大元素数量
    batch_size = 32
    num_epochs = 100
    
    # 设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 创建模型
    model = LayoutDM(element_dim, attr_dim, time_dim).to(device)
    
    # 优化器
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    
    # 数据加载
    # dataset = LayoutDataset(...)
    # dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # 训练模型
    # train_layoutdm(model, dataloader, optimizer, num_epochs, device)
    
    # 示例：生成布局
    # attributes = torch.randn(1, attr_dim).to(device)  # 示例属性
    # generated_layout = model.sample(attributes, max_num_elements)
    # print("Generated layout shape:", generated_layout.shape)

if __name__ == "__main__":
    main()