import torch
import math
import torch.nn as nn
from timm.models.layers import trunc_normal_
import torch.nn.functional as F


class ConvReluBn(nn.Module):
    def __init__(self, inp, outp, stride=1):
        super(ConvReluBn, self).__init__()

        self.conv = nn.Conv2d(inp, outp, kernel_size=3, stride=stride, bias=False)
        self.bn = nn.BatchNorm2d(outp)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        out = self.conv(x)
        out = self.relu(out)
        out = self.bn(out)

        return out


# Wide Bottleneck
class Bottleneck(nn.Module):
    expansion = 1

    def __init__(
        self,
        inplanes,
        planes,
        stride=1,
        downsample=None,
        baseWidth=26,
        scale=4,
        stype="normal",
    ):
        super(Bottleneck, self).__init__()

        width = int(math.floor(planes * (baseWidth / 64.0)))
        self.conv1 = nn.Conv2d(inplanes, width * scale, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(width * scale)

        if scale == 1:
            self.nums = 1
        else:
            self.nums = scale - 1
        if stype == "stage":
            self.pool = nn.AvgPool2d(kernel_size=3, stride=stride, padding=1)
        convs = []
        bns = []
        for i in range(self.nums):
            convs.append(
                nn.Conv2d(
                    width, width, kernel_size=3, stride=stride, padding=1, bias=False
                )
            )
            bns.append(nn.BatchNorm2d(width))
        self.convs = nn.ModuleList(convs)
        self.bns = nn.ModuleList(bns)

        self.conv3 = nn.Conv2d(
            width * scale, planes * self.expansion, kernel_size=1, bias=False
        )
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)

        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stype = stype
        self.scale = scale
        self.width = width

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        spx = torch.split(out, self.width, 1)
        for i in range(self.nums):
            if i == 0 or self.stype == "stage":
                sp = spx[i]
            else:
                sp = sp + spx[i]
            sp = self.convs[i](sp)
            sp = self.relu(self.bns[i](sp))
            if i == 0:
                out = sp
            else:
                out = torch.cat((out, sp), 1)
        if self.scale != 1 and self.stype == "normal":
            out = torch.cat((out, spx[self.nums]), 1)
        elif self.scale != 1 and self.stype == "stage":
            out = torch.cat((out, self.pool(spx[self.nums])), 1)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out


# Window Attention. For detail, see swin transformer
def window_partition(x, window_size):
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = (
        x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    )
    return windows


def window_reverse(windows, window_size, H, W):
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(
        B, H // window_size, W // window_size, window_size, window_size, -1
    )
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


class WindowAttention(nn.Module):
    def __init__(
        self,
        dim,
        window_size=(2, 2),
        num_heads=8,
        qkv_bias=True,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
    ):
        super().__init__()
        self.dim = dim
        self.window_size = window_size  # Wh, Ww
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim**-0.5

        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads)
        )

        coords_h = torch.arange(self.window_size[0])
        coords_w = torch.arange(self.window_size[1])
        coords = torch.stack(torch.meshgrid([coords_h, coords_w]))  # 2, Wh, Ww
        coords_flatten = torch.flatten(coords, 1)  # 2, Wh*Ww
        relative_coords = (
            coords_flatten[:, :, None] - coords_flatten[:, None, :]
        )  # 2, Wh*Ww, Wh*Ww
        relative_coords = relative_coords.permute(
            1, 2, 0
        ).contiguous()  # Wh*Ww, Wh*Ww, 2
        relative_coords[:, :, 0] += self.window_size[0] - 1  # shift to start from 0
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
        relative_position_index = relative_coords.sum(-1)  # Wh*Ww, Wh*Ww
        self.register_buffer("relative_position_index", relative_position_index)

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        trunc_normal_(self.relative_position_bias_table, std=0.02)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, mask=None):
        """
        Args:
            x: input features with shape of (num_windows*B, N, C)
            mask: (0/-inf) mask with shape of (num_windows, Wh*Ww, Wh*Ww) or None
        """
        B_, N, C = x.shape
        qkv = (
            self.qkv(x)
            .reshape(B_, N, 3, self.num_heads, C // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = (
            qkv[0],
            qkv[1],
            qkv[2],
        )  # make torchscript happy (cannot use tensor as tuple)

        q = q * self.scale
        attn = q @ k.transpose(-2, -1)

        relative_position_bias = self.relative_position_bias_table[
            self.relative_position_index.view(-1)
        ].view(
            self.window_size[0] * self.window_size[1],
            self.window_size[0] * self.window_size[1],
            -1,
        )  # Wh*Ww,Wh*Ww,nH
        relative_position_bias = relative_position_bias.permute(
            2, 0, 1
        ).contiguous()  # nH, Wh*Ww, Wh*Ww
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(
                1
            ).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
            attn = self.softmax(attn)
        else:
            attn = self.softmax(attn)

        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


# Deep Hashing Model
class DeepHash(nn.Module):
    def __init__(self, window_size=2, hash_len=128):
        super(DeepHash, self).__init__()
        self.win_size = window_size

        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = ConvReluBn(64, 128)
        self.layer2 = ConvReluBn(128, 256)
        self.layer3 = Bottleneck(256, 256)
        self.layer4 = ConvReluBn(256, 512, 2)
        self.layer5 = ConvReluBn(512, 1024)

        self.pool = nn.AdaptiveAvgPool2d(1)

        self.win_attn = WindowAttention(256, window_size=(self.win_size, self.win_size))
        self.local_layer = nn.Conv2d(
            256, 256, kernel_size=self.win_size, stride=self.win_size
        )

        self.dense1 = nn.Linear(1024, 512)
        self.dense2 = nn.Linear(512, 256)

        # change add 1 dense
        self.dense3 = nn.Linear(9472, 1024)
        self.dense4 = nn.Linear(1024, hash_len)  # 8448 -> 37888 -> 9472 -> 33536

        self.dense5 = nn.Linear(hash_len, 63)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        local_ = x
        B, local_dim, local_h, local_w = local_.size()
        local_ = local_.permute(0, 2, 3, 1)
        local_win = window_partition(local_, self.win_size)
        local_win = local_win.view(-1, self.win_size * self.win_size, local_dim)
        local_attn = self.win_attn(local_win)
        local_feat = window_reverse(local_attn, self.win_size, local_h, local_w)
        local_feat = local_feat.permute(0, 3, 1, 2)
        local_feat = self.local_layer(local_feat)
        local_feat = local_feat.view(
            B, local_dim, local_feat.size(2) * local_feat.size(3)
        )
        local_feat = local_feat.permute(0, 2, 1)

        x = self.layer4(x)
        x = self.layer5(x)

        x = self.pool(x)
        global_feat = x.view(x.size(0), -1)
        global_feat = self.dense1(global_feat)
        global_feat = self.dense2(global_feat)
        global_feat = torch.unsqueeze(global_feat, 1)
        importance = local_feat * global_feat
        importance = torch.mean(importance, -1)
        indices = torch.argsort(importance, -1, True)
        mask_num = int(importance.size(1) * 3 // 4)  # 2/3 -> 3/4
        local_feat = torch.gather(
            local_feat, 1, indices.unsqueeze(-1).expand_as(local_feat)
        )
        local_feat = local_feat[:, :mask_num, :]
        feat = torch.cat((local_feat, global_feat), 1)
        feat = feat.view(B, -1)

        feat = self.dense3(feat)

        out = self.dense4(feat)

        cls = self.dense5(out)

        return feat, out, cls


# Without Window Attention
class DeepHashWithoutWinAttn(nn.Module):
    def __init__(self, hash_len=128):
        super(DeepHashWithoutWinAttn, self).__init__()

        self.hashlen = hash_len

        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = ConvReluBn(64, 128)
        self.layer2 = ConvReluBn(128, 256)
        self.layer3 = Bottleneck(256, 256)
        self.layer4 = ConvReluBn(256, 512, 2)
        self.layer5 = ConvReluBn(512, 1024)

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dense1 = nn.Linear(1024, 512)
        self.dense2 = nn.Linear(512, self.hashlen)

    def forward(self, inputs):
        x = inputs
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)

        x = self.layer4(x)
        x = self.layer5(x)

        x = self.pool(x)
        feat = x.view(x.size(0), -1)
        feat_bef = self.dense1(feat)
        feat = self.dense2(feat_bef)

        return feat_bef, feat
