import pickle
from tqdm import tqdm
from utils import *
from loss_func import *
from network import *
# 导入哈希模型
from models.DeepHash.network import *


'''-------设置训练参数-------'''
epochs = 20
batchsize = 60
hash_dim = 64

data_dir = 'data/ImageNet-100labels-50000'

Emb_Net = HashToNoise(hash_dim=hash_dim).to(device)
Dis_Net = Discriminator(hash_dim=hash_dim).to(device)

Emb_Net.apply(weights_init)
Dis_Net.apply(weights_init)

# optimizer_Adam_Emb = torch.optim.Adam(Emb_Net.parameters(), lr=1e-4, betas=(0.9, 0.999), weight_decay=1e-3)
optimizer_AdamW_Emb = torch.optim.AdamW(Emb_Net.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-08, weight_decay=1e-3)
optimizer_Adam_Dis = torch.optim.Adam(Dis_Net.parameters(), lr=1e-6, betas=(0.9, 0.999))

dataset = CollisionDataset(data_dir, transform=transform_deephash)
dataloader = DataLoader(dataset, batch_size=batchsize, shuffle=True, drop_last=True)


'''-------HashNet-------'''
net = ResNet(hash_dim).to(device)
net.load_state_dict(torch.load('pretrain_models/HashNet/model_64.pt'))
net = net.to(device)
net.eval()


'''-------开始碰撞训练-------'''
def main():
    # 指定一张图片
    target_path = 'data/test/candle.jpg'
    target_img = Image.open(target_path)
    target_img = transform_deephash(target_img)
    target_img = transform_resize_224(target_img)
    target_img = target_img.to(device)
    target_image_reshape = target_img.reshape(1, 3, 224, 224)

    # 计算这张真实图片的哈希值，作为目标哈希值
    real_HashNet = compute_result(target_image_reshape, net, device=device)
    # print(real_HashNet)

    # 扩展batchsize维度
    real_HashNet = real_HashNet.repeat(batchsize, 1)
    real_HashNet = real_HashNet.to(device)

    # 开始碰撞训练
    for epoch in range(epochs):
        loss_epoch = 0.0
        loss_hash_epoch = 0.0
        loss_image_epoch = 0.0
        loss_hamming_epoch = 0.0
        # 创建一个进度条对象
        progress_bar = tqdm(total=len(dataloader), ncols=140)

        for i, image in enumerate(dataloader):
            image = image.to(device)
            class_vector = one_hot_from_names([
                'dog', 'tree frog', 'desk', 'king penguin', 'goldfish',
                'cock', 'goose', 'slug', 'pier', 'plow',

                'street sign', 'hourglass', 'reel', 'knot', 'necklace',
                'Cardigan Welsh corgi', 'toy poodle', 'white shark', 'crampfish', 'white wolf',

                'red fox', 'tiger', 'goldfinch', 'reflex camera', 'robin',
                'pinwheel', 'jay', 'magpie', 'chickadee', 'paintbrush',

                # 'bullfrog', 'terrapin', 'jellyfish', 'kite', 'vulture',
                # 'tarantula', 'hummingbird', 'koala', 'wombat', 'cannon',

                'traffic light', 'menu', 'plate', 'icecream', 'cucumber',
                'strawberry', 'orange', 'lemon', 'airliner', 'triceratops',

                # 'water snake', 'trilobite', 'harvestman', 'toilet tissue', 'tick',
                # 'centipede', 'ptarmigan', 'agama', 'quail', 'macaw',

                # 'hornbill', 'black swan', 'echidna', 'window screen', 'ice bear',
                # 'weevil', 'bee', 'grasshopper', 'mantis', 'leafhopper',

                # 'lacewing', 'starfish', 'wood rabbit', 'hamster', 'fox squirrel',
                # 'beaver', 'wallet', 'vase', 'tub', 'toilet seat',

                'guinea pig', 'sorrel', 'warthog', 'basketball', 'hartebeest',
                'gazelle', 'polecat', 'macaque', 'howler monkey', 'earthstar',

                'water tower', 'acoustic guitar', 'valley', 'bubble', 'pizza',
                'wall clock', 'cheeseburger', 'candle', 'bolete', 'worm fence'
            ], batch_size=batchsize)
            class_vector = torch.from_numpy(class_vector)
            class_vector = class_vector.to(device)

            # 将真实图像哈希值送到噪声生成网络中
            hash_z_HashNet = Emb_Net(real_HashNet, class_vector)

            # 生成假图片
            fake = model(hash_z_HashNet, class_vector, truncation)

            # 假图片修改尺寸到224，为了生成假图片的哈希值
            fake_224 = transform_resize_224(fake)

            # 计算假图像的哈希值
            fake_HashNet = net(fake_224)
            fake_HashNet = torch.tanh(fake_HashNet)

            # 用真实图片训练判别器
            Dis_Net.zero_grad()
            label = torch.full((batchsize, 1), real_label, dtype=torch.float, device=device)
            real_score = Dis_Net(image, real_HashNet.detach())
            real_loss = loss_BCE(real_score, label)
            real_loss.backward()

            # 用假图片训练判别器
            fake_score = Dis_Net(fake.detach(), fake_HashNet.detach())
            label.fill_(fake_label)
            fake_loss = loss_BCE(fake_score, label)
            fake_loss.backward()
            err_dis = real_loss + fake_loss

            optimizer_Adam_Dis.step()

            # 将假图像送入判别器得到真实性分数，训练哈希-噪声网络
            Emb_Net.zero_grad()
            label.fill_(real_label)
            fake_score = Dis_Net(fake, fake_HashNet.detach())
            loss_image = loss_BCE(fake_score, label)
            loss_image_epoch += loss_image.item()

            # MSE loss
            loss_hash_mse = loss_MSE(real_HashNet, fake_HashNet)
            # Hinge loss
            loss_hash_hinge = hinge_loss(fake_HashNet, real_HashNet)
            # 损失结合
            loss_hash = loss_hash_mse + loss_hash_hinge
            loss_hash_epoch += loss_hash.item()

            # 总loss
            loss = 0.9 * loss_hash + 0.1 * loss_image
            loss_epoch += loss.item()

            # 反向传播和优化器更新
            loss.backward()
            optimizer_AdamW_Emb.step()

            # 验证汉明距离
            hamming = hamming_calc.average_hamming_dist(real_HashNet, fake_HashNet)
            loss_hamming_epoch += hamming

            progress_bar.set_postfix(loss_dis=err_dis.item(),
                                     loss_total=loss.item(),
                                     loss_hash=loss_hash.item(),
                                     loss_image=loss_image.item(),
                                     hamming=hamming.item())
            progress_bar.update(1)

        progress_bar.close()

        average_loss = loss_epoch / len(dataloader)
        average_hash_loss = loss_hash_epoch / len(dataloader)
        average_dis_score = loss_image_epoch / len(dataloader)
        average_hamming_dist = loss_hamming_epoch / len(dataloader)

        print('Epoch:[%d/%d] finished! \t total_loss:%.4f \t hash_loss:%.4f \t dis_loss:%.4f \t hamming_dist:%.2f'
              % (epoch + 1, epochs, average_loss, average_hash_loss, average_dis_score, average_hamming_dist))

        torch.save(Emb_Net.state_dict(), 'checkpoints/HashNet16_bridge_epoch_%d_%.2f.pth' % (epoch + 1, average_hamming_dist))
        # torch.save(Dis_Net.state_dict(), 'checkpoints/DSH_Dis_epoch_%d.pth' % epochs)

if __name__ == '__main__':
    main()

