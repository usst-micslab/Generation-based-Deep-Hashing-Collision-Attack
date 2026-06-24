import torch
import torch.nn as nn
import torch.nn.functional as F


# -----哈希-噪声网络（第二版）----- #
class HashToNoise(nn.Module):
    def __init__(self, hash_dim, label_dim=1000, noise_dim=128):
        super(HashToNoise, self).__init__()

        self.hash_dim = hash_dim
        self.noise_dim = noise_dim

        # 哈希值预处理层(50-->100)
        self.hash_preprocess = nn.Sequential(
            nn.Linear(hash_dim, 100),
            nn.BatchNorm1d(100),
            nn.ReLU(),
        )

        # 标签预处理层(1000-->100)
        self.label_preprocess = nn.Sequential(
            nn.Linear(label_dim, 100),
            nn.BatchNorm1d(100),
            nn.ReLU(),
        )

        # 哈希值嵌入层(200-->128)
        self.hash_embedding = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),

            nn.Conv1d(32, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),

            nn.Conv1d(128, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(512),
            nn.ReLU(),

            nn.Conv1d(512, 1024, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(1024),
            nn.ReLU(),

            nn.Conv1d(1024, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(512),
            nn.ReLU(),

            nn.Conv1d(512, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),

            nn.Conv1d(128, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),

            nn.Conv1d(32, 1, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
        )

        # 跳跃连接后处理层(1000-->100)
        self.final_linear = nn.Sequential(
            nn.Linear(200, noise_dim),
            nn.Tanh()  # 使用Tanh激活函数使输出具有一定的高斯分布特征
        )

    def forward(self, hash_input, label_input):
        # 哈希值预处理
        hash_100 = self.hash_preprocess(hash_input)
        # 标签预处理
        label_100 = self.label_preprocess(label_input)
        # 特征融合
        cat_200 = torch.cat([hash_100, label_100], dim=1)
        # 特征嵌入
        noise_emb = self.hash_embedding(cat_200.unsqueeze(1))
        # 跳跃连接
        noise_emb = noise_emb.squeeze(1) + cat_200
        # 最终输出
        noise_output = self.final_linear(noise_emb)

        return noise_output


# -----判别器网络（第二版有条件）----- #
class Discriminator(nn.Module):
    def __init__(self, hash_dim):
        super(Discriminator, self).__init__()

        self.features = nn.Sequential(
            nn.Conv2d(4, 64, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(256, 512, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.hash_linear = nn.Linear(hash_dim, 1 * 128 * 128)
        self.fc = nn.Linear(512 * 8 * 8, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, hash):
        hash = F.relu(self.hash_linear(hash))  # 将哈希值变为图像大小，为了和图像合并
        hash = hash.view(-1, 1, 128, 128)  # 扩展第0维度
        x = torch.cat([x, hash], 1)  # 合并图像和哈希值特征，特征图(batch, 4, 128, 128)
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        x = self.sigmoid(x)
        return x


# -----哈希-噪声网络（适用于stylegan2）----- #
class HashToNoiseStyleGAN(nn.Module):
    def __init__(self, hash_dim, label_dim=1000, noise_dim=512):
        super(HashToNoiseStyleGAN, self).__init__()

        self.hash_dim = hash_dim
        self.noise_dim = noise_dim

        # 哈希值预处理层(50-->100)
        self.hash_preprocess = nn.Sequential(
            nn.Linear(hash_dim, 200),
            nn.BatchNorm1d(200),
            nn.ReLU(),
        )

        # # 标签预处理层(1000-->100)
        # self.label_preprocess = nn.Sequential(
        #     nn.Linear(label_dim, 100),
        #     nn.BatchNorm1d(100),
        #     nn.ReLU(),
        # )

        # 哈希值嵌入层(200-->128)
        self.hash_embedding = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),

            nn.Conv1d(32, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),

            nn.Conv1d(128, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(512),
            nn.ReLU(),

            nn.Conv1d(512, 1024, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(1024),
            nn.ReLU(),

            nn.Conv1d(1024, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(512),
            nn.ReLU(),

            nn.Conv1d(512, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),

            nn.Conv1d(128, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),

            nn.Conv1d(32, 1, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
        )

        # 跳跃连接后处理层(1000-->100)
        self.final_linear = nn.Sequential(
            nn.Linear(200, noise_dim),
            nn.Tanh()  # 使用Tanh激活函数使输出具有一定的高斯分布特征
        )

    def forward(self, hash_input):
        # 哈希值预处理
        hash_100 = self.hash_preprocess(hash_input)
        # # 标签预处理
        # label_100 = self.label_preprocess(label_input)
        # # 特征融合
        # cat_200 = torch.cat([hash_100, label_100], dim=1)
        # 特征嵌入
        noise_emb = self.hash_embedding(hash_100.unsqueeze(1))
        # 跳跃连接
        noise_emb = noise_emb.squeeze(1) + hash_100
        # 最终输出
        noise_output = self.final_linear(noise_emb)

        return noise_output


class SelfAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        self.query = nn.Conv2d(channels, channels // 8, 1)
        self.key = nn.Conv2d(channels, channels // 8, 1)
        self.value = nn.Conv2d(channels, channels, 1)
        self.gamma = nn.Parameter(torch.tensor(0.0))  # 可学习的注意力权重

    def forward(self, x):
        batch_size, C, H, W = x.shape
        # 计算 Query, Key, Value
        query = self.query(x).view(batch_size, -1, H * W).permute(0, 2, 1)  # (B, HW, C//8)
        key = self.key(x).view(batch_size, -1, H * W)  # (B, C//8, HW)
        value = self.value(x).view(batch_size, -1, H * W)  # (B, C, HW)

        # 计算注意力得分
        attention = torch.bmm(query, key)  # (B, HW, HW)
        attention = F.softmax(attention, dim=-1)

        # 应用注意力机制
        out = torch.bmm(value, attention.permute(0, 2, 1))  # (B, C, HW)
        out = out.view(batch_size, C, H, W)

        # 加权输出
        return self.gamma * out + x  # 残差连接

class ResidualBlock_HTNN(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding="same")
        self.bn1 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(channels, channels, 3, padding="same")
        self.bn2 = nn.BatchNorm2d(channels)
        self.attention = SelfAttention(channels)  # 加入 Self-Attention

    def forward(self, x):
        orig_x = x
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.attention(x)  # 应用注意力机制
        x = x + orig_x
        return x

class HTNN_New(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear_in = nn.Linear(512, 16*16)
        self.linear_out = nn.Linear(16*16, 512)
        self.conv1 = nn.Conv2d(1, 64, 3, padding='same')
        self.res1 = ResidualBlock_HTNN(64)
        self.res2 = ResidualBlock_HTNN(64)
        self.res3 = ResidualBlock_HTNN(64)
        self.res4 = ResidualBlock_HTNN(64)
        self.conv2 = nn.Conv2d(64, 1, 3, padding='same')
        self.tanh = nn.Tanh()

    def forward(self, x):
        x = self.linear_in(x)
        x = x.view(x.size(0), 1, 16, 16)
        x = self.conv1(x)
        x = self.res1(x)
        x = self.res2(x)
        x = self.res3(x)
        x = self.res4(x)
        x = self.conv2(x)
        x = x.view(x.size(0), -1)  # Flatten
        x = self.linear_out(x)
        x = self.tanh(x)
        return x


class ResidualDiscriminatorBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding="same")
        self.bn1 = nn.BatchNorm2d(channels)
        self.leaky_relu = nn.LeakyReLU(0.2, inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding="same")
        self.bn2 = nn.BatchNorm2d(channels)
        self.attention = SelfAttention(channels)  # 加入 Self-Attention

    def forward(self, x):
        orig_x = x
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.leaky_relu(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.attention(x)  # 应用注意力机制
        x = x + orig_x
        return x

class Discriminator_New(nn.Module):
    def __init__(self, hash_dim):
        super(Discriminator_New, self).__init__()

        # 初始下采样层
        self.initial_conv = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True)
        )

        # 残差块部分
        self.res_blocks = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),

            ResidualDiscriminatorBlock(64),
            nn.Conv2d(64, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),

            ResidualDiscriminatorBlock(64),
            nn.Conv2d(64, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
        )

        self.hash_linear = nn.Linear(hash_dim, 1 * 128 * 128)
        self.fc = nn.Linear(64 * 8 * 8, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, hash):
        # 处理哈希输入
        hash = F.relu(self.hash_linear(hash))
        hash = hash.view(-1, 1, 128, 128)

        # 合并图像和哈希特征
        x = torch.cat([x, hash], 1)  # (batch, 4, 128, 128)

        # 特征提取
        x = self.initial_conv(x)
        x = self.res_blocks(x)

        # 分类
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        x = self.sigmoid(x)
        return x


