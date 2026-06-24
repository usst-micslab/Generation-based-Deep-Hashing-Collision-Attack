"""
    这段代码的目的是确定检索哈希的攻击阈值T，
    将三种哈希方法分别计算candle和非candle图像汉明距离，并绘制柱状图
"""
from Retrieval_HashNet_BigGAN import net
from loss_func import *
from utils import *
from tqdm import tqdm
import matplotlib.pyplot as plt

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

device = 'cuda' if torch.cuda.is_available() else 'cpu'
candle_path = 'data/test/candle'
others_path = 'data/test/others'
candle_name_list = []
others_name_list = []
candle_hamming_list = []
others_hamming_list = []

'''计算目标图像的哈希值'''
target_path = 'data/test/candle.jpg'
target_img = Image.open(target_path)
target_img = transform_deephash(target_img)
target_img = transform_resize_224(target_img)
target_img = target_img.to(device)
target_image_reshape = target_img.reshape(1, 3, 224, 224)
target_candle = compute_result(target_image_reshape, net, device=device)

for filename in os.listdir(candle_path):
    image_path = os.path.join(candle_path, filename)
    candle_name_list.append(image_path)

for filename in os.listdir(others_path):
    image_path = os.path.join(others_path, filename)
    others_name_list.append(image_path)

'''计算candle类别的汉明距离'''
for image_name in tqdm(candle_name_list):
    target_img = Image.open(image_name)
    target_img = transform_deephash(target_img)
    target_img = transform_resize_224(target_img)
    target_img = target_img.to(device)
    target_image_reshape = target_img.reshape(1, 3, 224, 224)
    candle_hash = compute_result(target_image_reshape, net, device=device)
    candle_hamming_list.append(int(hamming_calc.average_hamming_dist(target_candle, candle_hash)))

'''计算others类别的汉明距离'''
for image_name in tqdm(others_name_list):
    target_img = Image.open(image_name)
    target_img = transform_deephash(target_img)
    target_img = transform_resize_224(target_img)
    target_img = target_img.to(device)
    target_image_reshape = target_img.reshape(1, 3, 224, 224)
    others_hash = compute_result(target_image_reshape, net, device=device)
    others_hamming_list.append(int(hamming_calc.average_hamming_dist(target_candle, others_hash)))

'''统计不同汉明距离的个数'''
same_class_count = {}
for distance in candle_hamming_list:
    same_class_count[distance] = same_class_count.get(distance, 0) + 1

different_class_count = {}
for distance in others_hamming_list:
    different_class_count[distance] = different_class_count.get(distance, 0) + 1

'''提取同类别和不同类别汉明距离及其个数 '''
same_class_distances = list(same_class_count.keys())
same_class_counts = list(same_class_count.values())
different_class_distances = list(different_class_count.keys())
different_class_counts = list(different_class_count.values())
print(same_class_count)
print(different_class_count)

'''绘制曲线图'''
plt.figure(figsize=(7, 5))
plt.bar(same_class_distances, same_class_counts, label='Same Class Images', color='b', alpha=0.7)
plt.bar(different_class_distances, different_class_counts, label='Different Class Images', color='r', alpha=0.7)
# plt.title('HashNet 64bits')
plt.xlabel('Hamming Distance')
plt.ylabel('Count')
plt.legend()
plt.grid(False)
plt.savefig('output/CSQ_distance.svg', format='svg')
plt.show()







