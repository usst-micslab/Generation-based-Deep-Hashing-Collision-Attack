import pickle
from tqdm import tqdm
from utils import *
from loss_func import *
from network import *
# 导入哈希模型
from models.PAHash.hashmodel import DeepHash


'''-------设置训练参数-------'''
epochs = 20
batchsize = 80
hash_dim = 128

data_dir = 'data/ImageNet-50000'

Emb_Net = HashToNoise(hash_dim=hash_dim).to(device)
Dis_Net = Discriminator(hash_dim=hash_dim).to(device)

Emb_Net.apply(weights_init)
Dis_Net.apply(weights_init)

optimizer_Adam_Emb = torch.optim.Adam(Emb_Net.parameters(), lr=1e-4, betas=(0.5, 0.999), weight_decay=1e-4)
optimizer_Adam_Dis = torch.optim.Adam(Dis_Net.parameters(), lr=1e-5, betas=(0.5, 0.999))

dataset = CollisionDataset(data_dir, transform=transform_normal)
dataloader = DataLoader(dataset, batch_size=batchsize, shuffle=True, drop_last=True)


'''-------PAhash方法-------'''
model_PAHash = DeepHash(4, 128)
model_PAHash.load_state_dict(torch.load('pretrain_models/PAHash/weights.pth'))
model_PAHash.to(device)
model_PAHash.eval()


'''-------开始碰撞训练-------'''
def main():
    for epoch in range(epochs):
        loss_epoch = 0.0
        loss_hash_epoch = 0.0
        loss_image_epoch = 0.0

        # 创建一个进度条对象
        progress_bar = tqdm(total=len(dataloader), ncols=120)

        for i, image in enumerate(dataloader):
            # 加载一个batch的图片，作为真实图片，生成其哈希值
            image = image.to(device)
            with torch.no_grad():
                _, real_PAHash, _ = model_PAHash(image)

            # 生成标签向量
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

                'hornbill', 'black swan', 'echidna', 'window screen', 'ice bear',
                'weevil', 'bee', 'grasshopper', 'mantis', 'leafhopper',

                'lacewing', 'starfish', 'wood rabbit', 'hamster', 'fox squirrel',
                'beaver', 'wallet', 'vase', 'tub', 'toilet seat',

                'guinea pig', 'sorrel', 'warthog', 'basketball', 'hartebeest',
                'gazelle', 'polecat', 'macaque', 'howler monkey', 'earthstar',

                'water tower', 'acoustic guitar', 'valley', 'bubble', 'pizza',
                'wall clock', 'cheeseburger', 'candle', 'bolete', 'worm fence'
            ], batch_size=batchsize)
            class_vector = torch.from_numpy(class_vector)
            class_vector = class_vector.to(device)

            # 将真实图像哈希值送到噪声生成网络中
            hash_z_PAHash = Emb_Net(real_PAHash, class_vector)

            # 生成假图片
            fake = model(hash_z_PAHash, class_vector, truncation)

            # 计算假图像的哈希值
            _, fake_PAHash, _ = model_PAHash(fake)

            # 用真实图片训练判别器
            Dis_Net.zero_grad()
            label = torch.full((batchsize, 1), real_label, dtype=torch.float, device=device)
            real_score = Dis_Net(image, real_PAHash.detach())
            real_loss = loss_BCE(real_score, label)
            real_loss.backward()

            # 用假图片训练判别器
            fake_score = Dis_Net(fake.detach(), fake_PAHash.detach())
            label.fill_(fake_label)
            fake_loss = loss_BCE(fake_score, label)
            fake_loss.backward()
            err_dis = real_loss + fake_loss

            optimizer_Adam_Dis.step()

            # 将假图像送入判别器得到真实性分数，训练哈希-噪声网络
            Emb_Net.zero_grad()
            label.fill_(real_label)
            fake_score = Dis_Net(fake, fake_PAHash.detach())
            loss_image = loss_BCE(fake_score, label)
            loss_image_epoch += loss_image.item()

            # loss_hash:哈希值之间的距离损失
            loss_hash = loss_MSE(real_PAHash, fake_PAHash)
            loss_hash_epoch += loss_hash.item()

            # 总loss
            loss = 0.9 * loss_hash + 0.1 * loss_image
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

        torch.save(Emb_Net.state_dict(), 'checkpoints/PAhash_0.95_0.05_epoch_%d_%.2f.pth' % (epoch + 1, average_hash_loss))
        # torch.save(Dis_Net.state_dict(), 'checkpoints/PAhash_Dis_epoch_%d.pth' % (epoch + 1))

if __name__ == '__main__':
    main()

