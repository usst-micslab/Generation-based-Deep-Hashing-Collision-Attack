import pickle
from tqdm import tqdm
from utils import *
from loss_func import *
from network import *
# 导入哈希模型
from facenet_pytorch import InceptionResnetV1


'''-------设置训练参数-------'''
epochs = 20
batchsize = 10
hash_dim = 512

data_dir = 'data/FFHQ-10000'

Emb_Net = HTNN_New().to(device)
Dis_Net = Discriminator(hash_dim=hash_dim).to(device)

Emb_Net.apply(weights_init)
Dis_Net.apply(weights_init)

optimizer_Adam_Emb = torch.optim.Adam(Emb_Net.parameters(), lr=1e-4, betas=(0.9, 0.999), weight_decay=1e-3)
optimizer_Adam_Dis = torch.optim.Adam(Dis_Net.parameters(), lr=1e-6, betas=(0.9, 0.999))

dataset = CollisionDataset(data_dir, transform=transform_normal)
dataloader = DataLoader(dataset, batch_size=batchsize, shuffle=True, drop_last=True)


'''-------FaceNet-------'''
net = InceptionResnetV1(pretrained='vggface2').eval()
net = net.to(device)
net.eval()


'''-------开始碰撞训练-------'''
def main():
    for epoch in range(epochs):
        loss_epoch = 0.0
        loss_hash_epoch = 0.0
        loss_image_epoch = 0.0

        # 创建一个进度条对象
        progress_bar = tqdm(total=len(dataloader), ncols=120)

        for i, image in enumerate(dataloader):
            # 读取数据集中的真实人脸图像
            image = image.to(device)

            # 计算真实图像的哈希值
            with torch.no_grad():
                real_hash = net(image)

            # 将真实人脸图像哈希值送到HTNN中
            hash_z_FaceNet = Emb_Net(real_hash)

            # 生成假人脸图片
            fake_image = G(latents=hash_z_FaceNet)
            fake_image = transform_resize_128(fake_image)

            # 计算假图像的哈希值
            fake_hash = net(fake_image)

            # 用真实图片训练判别器
            Dis_Net.zero_grad()
            label = torch.full((batchsize, 1), real_label, dtype=torch.float, device=device)
            real_score = Dis_Net(image, real_hash.detach())
            real_loss = loss_BCE(real_score, label)
            real_loss.backward()

            # 用假图片训练判别器
            fake_score = Dis_Net(fake_image.detach(), fake_hash.detach())
            label.fill_(fake_label)
            fake_loss = loss_BCE(fake_score, label)
            fake_loss.backward()
            err_dis = real_loss + fake_loss

            optimizer_Adam_Dis.step()

            # 将假图像送入判别器得到真实性分数，训练哈希-噪声网络
            Emb_Net.zero_grad()
            label.fill_(real_label)
            fake_score = Dis_Net(fake_image, fake_hash.detach())
            loss_image = loss_BCE(fake_score, label)
            # # SSIM
            # loss_SSIM = ssim_loss(image, fake_image)
            # loss_image -= loss_SSIM
            # 重建损失
            loss_image_MSE = loss_MSE(image, fake_image)
            loss_image += loss_image_MSE
            loss_image_epoch += loss_image.item()

            # 余弦相似度损失
            loss_hash_cos = loss_cos(real_hash, fake_hash)

            # 损失结合
            loss_hash = loss_hash_cos
            loss_hash_epoch += loss_hash.item()

            # 总loss
            loss = 0.5 * loss_hash + 0.5 * loss_image
            loss_epoch += loss.item()

            # 反向传播和优化器更新
            loss.backward()
            optimizer_Adam_Emb.step()

            progress_bar.set_postfix(loss_dis=err_dis.item(),
                                     loss_total=loss.item(),
                                     loss_hash=loss_hash.item(),
                                     loss_image=loss_image.item())
            progress_bar.update(1)

        progress_bar.close()

        average_loss = loss_epoch / len(dataloader)
        average_hash_loss = loss_hash_epoch / len(dataloader)
        average_dis_score = loss_image_epoch / len(dataloader)

        print('Epoch:[%d/%d] finished! \t emb_loss:%.4f \t hash_loss:%.4f \t dis_loss:%.4f'
              % (epoch + 1, epochs, average_loss, average_hash_loss, average_dis_score))
        torch.save(Emb_Net.state_dict(), 'checkpoints/FaceNet_MSE5_epoch_%d_%.4f.pth' % (epoch + 1, average_hash_loss))
        # torch.save(Dis_Net.state_dict(), 'check/CNNhash_Dis_epoch_%d.pth' % (epoch + 1))

if __name__ == '__main__':
    main()

