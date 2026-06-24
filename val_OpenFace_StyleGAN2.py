import torchvision.utils as vutils
from network import HashToNoiseStyleGAN
from network import HTNN_New
from utils import *
from loss_func import *
# 导入OpenFace
from Face_OpenFace_StyleGAN2 import net
# 绘制结果柱状图
import numpy as np
import matplotlib.pyplot as plt

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

device = 'cuda' if torch.cuda.is_available() else 'cpu'
hash_dim = 128


'''-------加载哈希-噪声网络模型-------'''
model_path = 'checkpoints/OpenFace_StyleGAN2_epoch_20_0.1609.pth'
Emb_Net = HashToNoiseStyleGAN(hash_dim=hash_dim).to(device)
# Emb_Net = HTNN_New().to(device)
Emb_Net.load_state_dict(torch.load(model_path))
Emb_Net.to(device)
Emb_Net.eval()


'''-------加载验证数据集-------'''
data_dir = 'data/CelebA-val'
dataset = CollisionDataset(data_dir, transform=transform_normal)
dataloader = DataLoader(dataset, batch_size=1, shuffle=False, drop_last=False)


'''-------参数声明-------'''
loss = 0
collision_count = 0
accuracy_count = 0
good_hps_count = 0
MSE_values = []
acc_values = []  # 标签预测准确度
collision_label = []
accuracy_label = []
good_hps_label = []
hash_losses = []  # 用于存储每个哈希距离


if __name__ == '__main__':

    for i, image in enumerate(dataloader):
        # 读取数据集中的真实人脸图像
        image = image.to(device)

        # 调整大小以被算法识别
        image_resize = transform_resize_96(image)

        # 计算真实图像的哈希值
        with torch.no_grad():
            real_hash, _ = net(image_resize)  # input_tensor should be (batch_size, 3, 96, 96)

        # 送入哈希-噪声网络生成噪声并生成假图片
        noise = Emb_Net(real_hash)
        fake_image = G(latents=noise)
        fake_image_128 = transform_resize_128(fake_image)
        # file_name = 'output/OpenFace/OpenFace_StyleGAN_' + str(i) + '.png'
        file_name = 'output/OpenFace/OpenFace_StyleGAN_' + str(i) + '.png'
        vutils.save_image(fake_image_128, file_name, normalize=True)

        # 加载假图片
        fake_image = Image.open(file_name)
        fake_image = transform_normal(fake_image)
        fake_image = transform_resize_96(fake_image)
        fake_img_reshape = fake_image.reshape(1, 3, 96, 96).to(device)

        # 计算假图片的哈希值
        fake_hash, _ = net(fake_img_reshape)

        # 计算哈希值之间的余弦相似度
        loss_hash = loss_cos(real_hash, fake_hash)
        hash_losses.append(loss_hash.item())  # 将当前的哈希距离添加到列表中

        print('count:%d,\t  hash_loss:%.4f'
              % (i + 1, loss_hash))

        loss += loss_hash

        # 验证是否碰撞
        if loss_hash < 0.1:
            # 碰撞成功
            collision_count += 1

    print('平均哈希距离：%.4f' % (loss / len(dataloader)))
    print('碰撞成功率：%.4f' % (collision_count / len(dataloader)))

    # # 统计哈希距离的个数并绘制柱状图
    # hash_losses = np.array(hash_losses)
    # plt.hist(hash_losses, bins=np.linspace(0, 0.5, 21), rwidth=0.9)  # 20个区间
    # plt.xlabel('Hash Distance')
    # plt.ylabel('Number of Attack Faces')
    # plt.grid(False)
    # plt.savefig('output/Attack_OpenFace_distance.svg', format='svg')
    # plt.savefig('output/Attack_OpenFace_distance.png')
    # plt.show()

