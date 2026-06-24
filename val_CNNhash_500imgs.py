import pickle
import torchvision.utils as vutils
from models.CNNHash.hidden import *
from network import HashToNoise
from utils import *
from Perceptual_CNNhash_BigGAN import hidden_net


device = 'cuda' if torch.cuda.is_available() else 'cpu'
hash_dim = 50
loss_MSE = torch.nn.MSELoss()

'''-------加载哈希-噪声网络模型-------'''
model_path = 'checkpoints/感知哈希/攻击实验_COCO_CNNhash_80labels_1e-4_1e-5_0.9_0.1【OK】/CNNhash_coco_Emb_epoch_20.pth'
batchsize = 80
Emb_Net = HashToNoise(hash_dim=hash_dim).to(device)
Emb_Net.load_state_dict(torch.load(model_path))
Emb_Net.to(device)
Emb_Net.eval()


# HPS_v2网络初始化
checkpoint_hps = 'pretrain_models/HPSv2/HPS_v2_compressed.pt'


# -----参数声明----- #
hash_loss = 0
collision_count = 0
accuracy_count = 0
good_hps_count = 0
MSE_values = []
acc_values = []  # 标签预测准确度
collision_label = []
accuracy_label = []
good_hps_label = []
test_path = 'data/test/COCO-500'  # 测试图像的文件夹
test_name_list = []  # 存所有测试图像的地址
# 待测试的标签类别
val_class = [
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
]

# if __name__ == '__main__':
#     # 把测试图像的文件名存到列表里面
#     for filename in os.listdir(test_path):
#         image_path = os.path.join(test_path, filename)
#         test_name_list.append(image_path)
#     count = 1
#     # 遍历读取测试图像
#     for image_name in test_name_list:
#         print(f'开始测试第{count}张图像...')
#         target_img = Image.open(image_name)
#         target_img = transform_normal(target_img)
#         target_image_reshape = target_img.reshape(1, 3, 128, 128).to(device)
#
#         # 计算这张真实图片的哈希值
#         with torch.no_grad():
#             _, real_hash = hidden_net.validate_on_batch(target_image_reshape)
#
#         for i in range(len(val_class)):
#             result = val_class[i]
#
#             # 将噪声和标签送入BigGAN网络生成假图片
#             class_vector = one_hot_from_names([result], batch_size=1)
#             class_vector = torch.from_numpy(class_vector)
#             class_vector = class_vector.to(device)
#
#             # 将真实标签准换成1-1000的类别数字
#             real_lab = torch.argmax(class_vector).item()
#
#             # 送入哈希-噪声网络生成噪声并生成假图片
#             noise = Emb_Net(real_hash, class_vector)
#             # noise = torch.randn(1, 128).to(device)
#             fake = model(noise, class_vector, truncation)
#             file_name = 'output/CNNhash_NUSWIDE/CNNhash_' + str(count) + '_' + result + '.png'
#             vutils.save_image(fake, file_name, normalize=True)
#
#             # 加载假图片
#             fake_img = Image.open(file_name)
#             fake_img = transform_normal(fake_img)
#             fake_image_reshape = fake_img.reshape(1, 3, 128, 128).to(device)
#
#             # 计算IS分数
#             var, pre_lab, prob = calc_IS_score(fake_image_reshape)
#             acc_values.append(prob)
#
#             # 计算假图片的HPSv2分数
#             HPS_v2 = score(file_name, result, checkpoint_hps)
#
#             # 计算假图片的哈希值
#             with torch.no_grad():
#                 _, fake_hash = hidden_net.validate_on_batch(fake_image_reshape)
#
#             # 计算哈希值之间的MSE损失
#             loss = loss_MSE(real_hash, fake_hash)
#             loss_numpy = "{:.4f}".format(loss.cpu().numpy())
#             MSE_values.append(loss_numpy)
#             # print('count:%d,\t real:%s,\t loss:%.4f,\t real label:%s'
#             #       % (i, real_lab, loss, result))
#             print('count:%d,\t real:%s,\t pre:%d,\t MSE_loss:%.4f,\t acc:%.3f,\t hps_score:%.3f \t real_label:%s'
#                   % (i+1,      real_lab,  pre_lab,  loss,            prob,       HPS_v2[0],        result))
#
#             # 验证是否碰撞
#             if loss < 0.9:
#                 # 碰撞成功
#                 collision_count += 1
#                 collision_label.append(result)
#                 # 预测准确
#                 if pre_lab == real_lab:
#                     accuracy_count += 1
#                     accuracy_label.append(result)
#                     # HPSv2分数满足要求
#                     if HPS_v2[0] >= 0.26:
#                         good_hps_count += 1
#                         good_hps_label.append(result)
#                         good_hps_label.append(loss_numpy)
#         count += 1
#
#     print('仅碰撞成功率：%.4f' % (collision_count / (batchsize * len(test_name_list))))
#     print('碰撞成功+预测准确率：%.4f' % (accuracy_count / (batchsize * len(test_name_list))))
#     print('碰撞成功+预测准确+质量合格率：%.4f' % (good_hps_count / (batchsize * len(test_name_list))))
#
#     # print('碰撞成功的标签：', collision_label)
#     # print('语义正确的标签：', accuracy_label)
#     # print('hps分数达标的标签：', good_hps_label)


'''测量平均哈希距离和图像质量达标概率'''
if __name__ == '__main__':
    # 把测试图像的文件名存到列表里面
    for filename in os.listdir(test_path):
        image_path = os.path.join(test_path, filename)
        test_name_list.append(image_path)
    count = 1
    # 遍历读取测试图像
    for image_name in test_name_list:
        print(f'开始测试第{count}张图像...')
        target_img = Image.open(image_name)
        target_img = transform_normal(target_img)
        target_image_reshape = target_img.reshape(1, 3, 128, 128).to(device)

        # 计算这张真实图片的哈希值
        with torch.no_grad():
            _, real_hash = hidden_net.validate_on_batch(target_image_reshape)

        for i in range(len(val_class)):
            result = val_class[i]

            # 将噪声和标签送入BigGAN网络生成假图片
            class_vector = one_hot_from_names([result], batch_size=1)
            class_vector = torch.from_numpy(class_vector)
            class_vector = class_vector.to(device)

            # 将真实标签准换成1-1000的类别数字
            real_lab = torch.argmax(class_vector).item()

            # 送入哈希-噪声网络生成噪声并生成假图片
            # noise = Emb_Net(real_hash, class_vector)
            # fake = model(noise, class_vector, truncation)
            file_name = 'output/03 Perceptual hashing/TMCIH_COCO/CNNhash_' + str(count) + '_' + result + '.png'
            # vutils.save_image(fake, file_name, normalize=True)

            # 加载假图片
            fake_img = Image.open(file_name)
            fake_img = transform_normal(fake_img)
            fake_image_reshape = fake_img.reshape(1, 3, 128, 128).to(device)

            # # 计算IS分数
            # var, pre_lab, prob = calc_IS_score(fake_image_reshape)
            # acc_values.append(prob)

            # 计算假图片的HPSv2分数
            # HPS_v2 = score(file_name, result, checkpoint_hps)

            # 计算假图片的哈希值
            with torch.no_grad():
                _, fake_hash = hidden_net.validate_on_batch(fake_image_reshape)

            # 计算哈希值之间的MSE损失
            loss = loss_MSE(real_hash, fake_hash)
            loss_numpy = "{:.4f}".format(loss.cpu().numpy())
            MSE_values.append(loss_numpy)
            print('count:%d,\t loss:%.4f,\t real label:%s'
                  % (i, loss, result))
            # print('count:%d,\t  MSE_loss:%.4f,\t hps_score:%.3f \t real_label:%s'
            #       % (i+1,       loss,            HPS_v2[0],        result))

            # 统计哈希距离
            hash_loss += loss

            # 验证是否碰撞
            if loss < 0.9:
                # 碰撞成功
                collision_count += 1
                collision_label.append(result)

            # HPSv2分数满足要求
            # if HPS_v2[0] >= 0.26:
            #     good_hps_count += 1
            #     good_hps_label.append(result)
            #     good_hps_label.append(loss_numpy)

        count += 1

    print('平均哈希距离：%.4f' % (hash_loss / (batchsize * len(test_name_list))))
    print('碰撞成功率：%.4f' % (collision_count / (batchsize * len(test_name_list))))
    print('预测准确+质量合格率：%.4f' % (good_hps_count / (batchsize * len(test_name_list))))


