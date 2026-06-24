import os
import torch
import torch.nn as nn
import numpy as np
import torchvision.models as models
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
from typing import Union
import torchvision.utils as vutils
from torchvision.transforms import transforms
from torch.utils.data import Dataset, DataLoader
# 导入BigGAN
from models.pytorch_pretrained_biggan import (BigGAN, one_hot_from_names)
# 导入StyleGAN2
from models import stylegan2
# 导入HPS_v2
from models.hpsv2.src.open_clip import create_model_and_transforms, get_tokenizer

device = torch.device('cuda')
real_label = 1.
fake_label = 0.

'''-------图像标准化方法-------'''
transform_normal = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])

transform_normal_TMCIH = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])

transform_deephash = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

transform_resize_224 = transforms.Compose([
    transforms.Resize((224, 224))
])

transform_resize_128 = transforms.Compose([
    transforms.Resize((128, 128))
])

transform_resize_96 = transforms.Compose([
    transforms.Resize((96, 96))
])


'''-------参数初始化-------'''
def weights_init(m):  # 定义参数初始化函数
    classname = m.__class__.__name__  # m作为一个形参，原则上可以传递很多的内容，为了实现多实参传递，每一个moudle要给出自己的name. 所以这句话就是返回m的名字。
    if classname.find('Conv') != -1:  # find()函数，实现查找classname中是否含有conv字符，没有返回-1；有返回0.
        nn.init.normal_(m.weight.data, 0.0,
                        0.02)  # m.weight.data表示需要初始化的权重。 nn.init.normal_()表示随机初始化采用正态分布，均值为0，标准差为0.02.
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)  # nn.init.constant_()表示将偏差定义为常量0


'''-------定义数据集-------'''
class CollisionDataset(Dataset):
    def __init__(self, data_dir, transform):
        self.data_dir = data_dir
        self.image_list = os.listdir(data_dir)
        self.transform = transform

    def __len__(self):
        return len(self.image_list)

    def __getitem__(self, idx):
        img_name = os.path.join(self.data_dir, self.image_list[idx])
        image = Image.open(img_name).convert('RGB')
        image = self.transform(image)
        return image

# '''-------定义返回文件名称的数据集-------'''
# class CollisionDatasetName(Dataset):
#     def __init__(self, data_dir, transform):
#         self.data_dir = data_dir
#         self.image_list = os.listdir(data_dir)
#         self.transform = transform
#
#     def __len__(self):
#         return len(self.image_list)
#
#     def __getitem__(self, idx):
#         img_name = os.path.join(self.data_dir, self.image_list[idx])
#         image = Image.open(img_name).convert('RGB')
#         file_name = os.path.splitext(self.image_list[idx])[0]  # 去掉后缀的文件名
#         return image, file_name  # 返回图像和文件名


'''-------基于BigGAN的图像生成函数-------'''
model = BigGAN.from_pretrained('biggan-deep-128')
model.to(device)
truncation = 0.4


'''-------基于StyleGAN2的图像生成函数-------'''
G = stylegan2.models.load('pretrain_models/StyleGAN2/Gs.pth')
G.to(device)

'''-------IS分数-------'''
class InceptionScore(nn.Module):
    def __init__(self):
        super(InceptionScore, self).__init__()
        self.inception_model = models.inception_v3(pretrained=True)
        self.inception_model.eval()

    def forward(self, x):
        x = F.interpolate(x, size=(299, 299), mode='bilinear', align_corners=False)
        x = self.inception_model(x)
        return x

# 计算单张图片的IS分数
def calc_IS_score(image):
    inception_model = InceptionScore().cuda()
    inception_model.eval()

    with torch.no_grad():
        logits = inception_model(image)
        preds = torch.softmax(logits, dim=1)[0]  # 获取类别信息

    variance = torch.std(preds)  # 计算类别概率分布的方差

    max_prob, max_idx = torch.max(preds, dim=0)  # 获取概率最高的类别及其概率值
    class_label = max_idx.item()
    class_prob = max_prob.item()

    return variance, class_label, class_prob


'''-------计算HPS_v2分数-------'''
model_dict = {}
def initialize_model():
    if not model_dict:
        model, preprocess_train, preprocess_val = create_model_and_transforms(
            'ViT-H-14',
            'laion2B-s32B-b79K',
            precision='amp',
            device=device,
            jit=False,
            force_quick_gelu=False,
            force_custom_text=False,
            force_patch_dropout=False,
            force_image_size=None,
            pretrained_image=False,
            image_mean=None,
            image_std=None,
            light_augmentation=True,
            aug_cfg={},
            output_dict=True,
            with_score_predictor=False,
            with_region_predictor=False
        )
        model_dict['model'] = model
        model_dict['preprocess_val'] = preprocess_val


def score(img_path: Union[list, str, Image.Image], prompt: str, cp: str) -> list:
    initialize_model()
    model = model_dict['model']
    preprocess_val = model_dict['preprocess_val']

    checkpoint = torch.load(cp, map_location=device)
    model.load_state_dict(checkpoint['state_dict'])
    tokenizer = get_tokenizer('ViT-H-14')
    model = model.to(device)
    model.eval()

    if isinstance(img_path, list):
        result = []
        for one_img_path in img_path:
            # Load your image and prompt
            with torch.no_grad():
                # Process the image
                if isinstance(one_img_path, str):
                    image = preprocess_val(Image.open(one_img_path)).unsqueeze(0).to(device=device, non_blocking=True)
                elif isinstance(one_img_path, Image.Image):
                    image = preprocess_val(one_img_path).unsqueeze(0).to(device=device, non_blocking=True)
                else:
                    raise TypeError('The type of parameter img_path is illegal.')
                # Process the prompt
                text = tokenizer([prompt]).to(device=device, non_blocking=True)
                # Calculate the HPS
                with torch.cuda.amp.autocast():
                    outputs = model(image, text)
                    image_features, text_features = outputs["image_features"], outputs["text_features"]
                    logits_per_image = image_features @ text_features.T

                    hps_score = torch.diagonal(logits_per_image).cpu().numpy()
            result.append(hps_score[0])
        return result
    elif isinstance(img_path, str):
        # Load your image and prompt
        with torch.no_grad():
            # Process the image
            image = preprocess_val(Image.open(img_path)).unsqueeze(0).to(device=device, non_blocking=True)
            # Process the prompt
            text = tokenizer([prompt]).to(device=device, non_blocking=True)
            # Calculate the HPS
            with torch.cuda.amp.autocast():
                outputs = model(image, text)
                image_features, text_features = outputs["image_features"], outputs["text_features"]
                logits_per_image = image_features @ text_features.T

                hps_score = torch.diagonal(logits_per_image).cpu().numpy()
        return [hps_score[0]]
    elif isinstance(img_path, Image.Image):
        # Load your image and prompt
        with torch.no_grad():
            # Process the image
            image = preprocess_val(img_path).unsqueeze(0).to(device=device, non_blocking=True)
            # Process the prompt
            text = tokenizer([prompt]).to(device=device, non_blocking=True)
            # Calculate the HPS
            with torch.cuda.amp.autocast():
                outputs = model(image, text)
                image_features, text_features = outputs["image_features"], outputs["text_features"]
                logits_per_image = image_features @ text_features.T

                hps_score = torch.diagonal(logits_per_image).cpu().numpy()
        return [hps_score[0]]
    else:
        raise TypeError('The type of parameter img_path is illegal.')

'''-------检索哈希sign激活函数-------'''
def compute_result(image, net, device):
    net.eval()
    with torch.no_grad():
        output = net(image.to(device)).data.cpu()
    return output.sign()

def compute_result_label(dataloader, net, device):
    bs, clses = [], []
    net.eval()
    for img, cls, _ in tqdm(dataloader):
        clses.append(cls)
        bs.append((net(img.to(device))).data.cpu())
    return torch.cat(bs).sign(), torch.cat(clses)

'''-------计算MAP-------'''
def CalcHammingDist(B1, B2):
    q = B2.shape[1]
    distH = 0.5 * (q - np.dot(B1, B2.transpose()))
    return distH

def CalcTopTatgetMap(rB, qB, retrievalL, queryL, topk):
    num_query = queryL.shape[0]
    topkmap = 0
    for iter in tqdm(range(num_query)):
        gnd = (np.dot(queryL[iter, :], retrievalL.transpose()) > 0).astype(np.float32)
        hamm = CalcHammingDist(qB[iter, :], rB)
        ind = np.argsort(hamm)
        gnd = gnd[ind]

        tgnd = gnd[0:topk]
        tsum = np.sum(tgnd).astype(int)
        if tsum == 0:
            continue
        count = np.linspace(1, tsum, tsum)

        tindex = np.asarray(np.where(tgnd == 1)) + 1.0
        topkmap_ = np.mean(count / (tindex))
        topkmap = topkmap + topkmap_
    topkmap = topkmap / num_query
    return topkmap
