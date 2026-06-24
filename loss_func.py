import torch
import lpips
import torch.nn as nn
import torch.nn.functional as F
from utils import *


loss_BCE = torch.nn.BCELoss()
loss_MSE = torch.nn.MSELoss()
loss_L1 = torch.nn.L1Loss()
lpips_loss = lpips.LPIPS(net='vgg').to(device)


'''-------余弦相似度损失-------'''
class CosineSimilarityLoss(nn.Module):
    def __init__(self):
        super(CosineSimilarityLoss, self).__init__()

    def forward(self, input_vectors, target_vectors):
        cos = F.cosine_similarity(input_vectors, target_vectors, dim=1)
        loss = 1 - cos.mean()  # 最小化余弦相似度等价于最大化余弦距离，因此取1-cosine_similarity
        return loss

loss_cos = CosineSimilarityLoss()


'''-------铰链损失-------'''
def hinge_loss(outputs, target_hash_bin, distance=0):
    """
    Loss is based in the Hinge loss for binary classification.
    It uses the signs y in {-1, 1} of the targets and the model logit x for the source as inputs.
    Distance d specifies the minimal distance to the boundary one wants to achieve.
    By setting distance=0, only the signs are targeted to match.
    It then computes -min{0, d - x * y} as the loss function.
    """
    # target_signs = torch.sign(target_hash_bin - 0.5)
    # outputs = output_signs.squeeze().unsqueeze(1)
    product = torch.mul(outputs, target_hash_bin)
    loss = torch.max(torch.zeros_like(target_hash_bin), distance - product).mean()
    return loss


'''-------汉明距离-------'''
class HammingDistanceCalculator:
    """
    B1 = torch.randn(10, 64)  # 示例输入数据，batch size为10
    B2 = torch.randn(10, 64)  # 示例输入数据，batch size为10
    avg_distance = hamming_calc.average_hamming_dist(B1, B2)
    """
    def __init__(self):
        pass

    def calc_hamming_dist(self, B1, B2):
        B1_sign = torch.sign(B1)
        B2_sign = torch.sign(B2)
        distH = (B1_sign != B2_sign).sum(dim=1)  # 计算每个样本的汉明距离
        return distH

    def average_hamming_dist(self, B1, B2):
        distH = self.calc_hamming_dist(B1, B2)
        avg_dist = distH.float().mean()
        return avg_dist

hamming_calc = HammingDistanceCalculator()


'''-------SSIM损失-------'''
class SSIMLoss(torch.nn.Module):
    def __init__(self, window_size=11, sigma=1.5, data_range=1.0, channel=3):
        super(SSIMLoss, self).__init__()
        self.window_size = window_size
        self.sigma = sigma
        self.data_range = data_range
        self.channel = channel  # 支持多通道图像
        self.window = self.create_window(window_size, self.channel)

    def gaussian(self, window_size, sigma):
        """生成高斯核"""
        gauss = torch.exp(torch.Tensor([-(x - window_size // 2) ** 2 / float(2 * sigma ** 2) for x in range(window_size)]))
        return gauss / gauss.sum()

    def create_window(self, window_size, channel):
        """创建滑动窗口"""
        _1D_window = self.gaussian(window_size, self.sigma).unsqueeze(1)
        _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
        window = _2D_window.expand(channel, 1, window_size, window_size).contiguous()
        return window

    def forward(self, img1, img2):
        # 确保窗口在相同的设备上
        if self.window.device != img1.device:
            self.window = self.window.to(img1.device)

        # 计算局部均值、方差和协方差
        mu1 = F.conv2d(img1, self.window, padding=self.window_size // 2, groups=self.channel)
        mu2 = F.conv2d(img2, self.window, padding=self.window_size // 2, groups=self.channel)

        mu1_sq = mu1.pow(2)
        mu2_sq = mu2.pow(2)
        mu1_mu2 = mu1 * mu2

        sigma1_sq = F.conv2d(img1 * img1, self.window, padding=self.window_size // 2, groups=self.channel) - mu1_sq
        sigma2_sq = F.conv2d(img2 * img2, self.window, padding=self.window_size // 2, groups=self.channel) - mu2_sq
        sigma12 = F.conv2d(img1 * img2, self.window, padding=self.window_size // 2, groups=self.channel) - mu1_mu2

        # SSIM 公式
        C1 = (0.01 * self.data_range) ** 2
        C2 = (0.03 * self.data_range) ** 2

        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

        # 返回 SSIM 的负值作为损失（因为我们要最大化 SSIM）
        return 1 - ssim_map.mean()

ssim_loss = SSIMLoss()
