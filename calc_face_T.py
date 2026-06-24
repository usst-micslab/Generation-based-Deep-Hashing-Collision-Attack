"""
    这段代码的目的是确定人脸哈希的攻击阈值T，
    将两种哈希方法分别计算人脸和非人脸图像汉明距离，并绘制柱状图
"""
# from Face_FaceNet_BigGAN import net
from val_OpenFace_StyleGAN2 import net
from loss_func import *
from utils import *
from tqdm import tqdm
import matplotlib.pyplot as plt

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

device = 'cuda' if torch.cuda.is_available() else 'cpu'
same_path = 'data/test/face/same'
others_path = 'data/test/face/others'
same_name_list = []
others_name_list = []
same_dist_list = []
others_dist_list = []

'''计算目标图像的哈希值'''
target_path = 'data/test/face/1.jpg'
# target_img = Image.open(target_path)
# target_img = transform_deephash(target_img)
# target_img = target_img.to(device)
# target_image_reshape = target_img.reshape(1, 3, 128, 128)
# target_hash = net(target_image_reshape)
target_img = Image.open(target_path)
target_img = transform_normal(target_img)
target_img = transform_resize_96(target_img)
target_img = target_img.to(device)
target_hash, _ = net(target_img.unsqueeze(0))

for filename in os.listdir(same_path):
    image_path = os.path.join(same_path, filename)
    same_name_list.append(image_path)

for filename in os.listdir(others_path):
    image_path = os.path.join(others_path, filename)
    others_name_list.append(image_path)

'''计算相同人脸的哈希距离'''
for image_name in tqdm(same_name_list):
    # target_img = Image.open(image_name)
    # target_img = transform_deephash(target_img)
    # target_img = target_img.to(device)
    # target_image_reshape = target_img.reshape(1, 3, 128, 128)
    # same_hash = net(target_image_reshape)

    target_img = Image.open(image_name)
    target_img = transform_normal(target_img)
    target_img = transform_resize_96(target_img)
    target_img = target_img.to(device)
    same_hash, _ = net(target_img.unsqueeze(0))

    cos_dist = loss_cos(target_hash, same_hash)
    same_dist_list.append(cos_dist.detach().cpu().numpy())

'''计算不同人脸的哈希距离'''
for image_name in tqdm(others_name_list):
    # target_img = Image.open(image_name)
    # target_img = transform_deephash(target_img)
    # target_img = target_img.to(device)
    # target_image_reshape = target_img.reshape(1, 3, 128, 128)
    # others_hash = net(target_image_reshape)

    target_img = Image.open(image_name)
    target_img = transform_normal(target_img)
    target_img = transform_resize_96(target_img)
    target_img = target_img.to(device)
    others_hash, _ = net(target_img.unsqueeze(0))

    cos_dist = loss_cos(target_hash, others_hash)
    others_dist_list.append(cos_dist.detach().cpu().numpy())

'''统计不同汉明距离的个数'''
same_class_count = {}
for distance in same_dist_list:
    same_class_count[distance] = same_class_count.get(distance, 0) + 1

different_class_count = {}
for distance in others_dist_list:
    different_class_count[distance] = different_class_count.get(distance, 0) + 1

'''提取同类别和不同类别汉明距离及其个数 '''
same_class_distances = list(same_class_count.keys())
same_class_counts = list(same_class_count.values())
different_class_distances = list(different_class_count.keys())
different_class_counts = list(different_class_count.values())

'''绘制曲线图'''
plt.figure(figsize=(7, 5))
plt.bar(same_class_distances, same_class_counts, label='Same Class Distances', color='b', alpha=0.7)
plt.bar(different_class_distances, different_class_counts, label='Different Class Distances', color='r', alpha=0.7)
plt.title('CSQ 64bit')
plt.xlabel('Hamming Distance')
plt.ylabel('Count')
plt.legend()
plt.grid(False)
plt.savefig('output/FaceNet_T.svg', format='svg')
plt.show()


