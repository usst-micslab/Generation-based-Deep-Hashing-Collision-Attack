import torchvision.utils as vutils
from network import HTNN_New
from utils import *
from loss_func import *
from Face_FaceNet_BigGAN import net
# 绘制结果柱状图
import numpy as np
import matplotlib.pyplot as plt

import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

device = 'cuda' if torch.cuda.is_available() else 'cpu'
hash_dim = 512
loss_MSE = torch.nn.MSELoss()


'''-------加载哈希-噪声网络模型-------'''
model_path = 'checkpoints/碰撞-FaceNet-CelebA-16x16/FaceNet_SSIM_epoch_18_0.4159.pth'
Emb_Net = HTNN_New().to(device)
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
    # # 计算单张目标图像的哈希值
    # target_path = 'data/test/face.jpg'
    # target_img = Image.open(target_path)
    # target_img = transform_normal(target_img)
    # target_img = target_img.to(device)
    # target_image_reshape = target_img.reshape(1, 3, 128, 128)
    #
    # # 计算这张真实图片的哈希值，作为目标哈希值
    # with torch.no_grad():
    #     real_hash = net(target_image_reshape)

    for i, image in enumerate(dataloader):
        # 读取数据集中的真实人脸图像
        image = image.to(device)

        # 计算真实图像的哈希值
        with torch.no_grad():
            real_hash = net(image)

        # 送入哈希-噪声网络生成噪声并生成假图片
        noise = Emb_Net(real_hash)
        fake_image = G(latents=noise)
        fake_image = transform_resize_128(fake_image)
        file_name = 'output/FaceNet/FaceNet_StyleGAN_' + str(i) + '.png'
        vutils.save_image(fake_image, file_name, normalize=True)

        # 加载假图片
        fake_img = Image.open(file_name)
        fake_img = transform_normal(fake_img)
        fake_img_reshape = fake_img.reshape(1, 3, 128, 128).to(device)

        # 计算假图片的哈希值
        fake_hash = net(fake_img_reshape)

        # 计算哈希值之间的余弦相似度
        loss_hash = loss_cos(real_hash, fake_hash)
        hash_losses.append(loss_hash.item())  # 将当前的哈希距离添加到列表中

        print('count:%d,\t  hash_loss:%.4f'
              % (i + 1, loss_hash))

        loss += loss_hash

        # 验证是否碰撞
        if loss_hash < 0.6:
            # 碰撞成功
            collision_count += 1

    print('平均哈希距离：%.4f' % (loss / len(dataloader)))
    print('碰撞成功率：%.4f' % (collision_count / len(dataloader)))

    # # 统计哈希距离的个数并绘制柱状图
    # hash_losses = np.array(hash_losses)
    # plt.hist(hash_losses, bins=np.linspace(0, 1, 21), rwidth=0.9)  # 20个区间
    # plt.xlabel('Hash Distance')
    # plt.ylabel('Number of Attack Faces')
    # plt.grid(False)
    # plt.savefig('output/Attack_FaceNet_distance.svg', format='svg')
    # plt.savefig('output/Attack_FaceNet_distance.png')
    # plt.show()

