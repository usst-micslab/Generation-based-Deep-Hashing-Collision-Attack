from utils import *
import torch.utils.data as util_data
from Retrieval_CSQ_BigGAN import net  # 别忘了改这个
from draw_PR_curve import CalcTopMapWithPR
import json
import os
os.environ['KMP_DUPLICATE_LIB_OK'] ='TRUE'

class ImageList(object):

    def __init__(self, data_path, image_list, transform):
        self.imgs = [(data_path + val.split()[0], np.array([int(la) for la in val.split()[1:]])) for val in image_list]
        self.transform = transform

    def __getitem__(self, index):
        path, target = self.imgs[index]
        img = Image.open(path).convert('RGB')
        img = self.transform(img)
        return img, target, index

    def __len__(self):
        return len(self.imgs)

def image_transform(resize_size, crop_size, data_set):
    if data_set == "train_set":
        step = [transforms.RandomHorizontalFlip(), transforms.RandomCrop(crop_size)]
    else:
        step = [transforms.CenterCrop(crop_size)]
    return transforms.Compose([transforms.Resize(resize_size)]
                              + step +
                              [transforms.ToTensor(),
                               transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                                    std=[0.229, 0.224, 0.225])
                               ])

if __name__ == "__main__":
    test_path = 'data/val_CSQ/val_image_good64'  # 攻击图像的路径
    test_name_list = []  # 存所有攻击图像的地址
    hash_values_list = []

    # 只保留database的loader，因为需要用到攻击图像带着待攻击的标签（目标类别标签）在database中进行查询。得到t-MAP
    dataset_database = ImageList(data_path='C:\\YLY\\DeepLearning\\DeepHash\\DeepHash-pytorch-master\\data\\imagenet\\',
                                 image_list=open('C:\\YLY\\DeepLearning\\DeepHash\\DeepHash-pytorch-master\\data\\imagenet\\database.txt').readlines(),
                                 transform=image_transform(resize_size=256, crop_size=224, data_set='database'))
    print('数据库图像数量:', len(dataset_database))

    dataloader_database = util_data.DataLoader(dataset_database, batch_size=128, num_workers=6)

    # 读取攻击图像，计算哈希值
    for filename in os.listdir(test_path):
        image_path = os.path.join(test_path, filename)
        test_name_list.append(image_path)
    for image_name in test_name_list:
        fake_img = Image.open(image_name)
        transform = transforms.Compose([transforms.ToTensor()])
        fake_img = transform(fake_img)
        fake_img_reshape = fake_img.reshape(1, 3, 224, 224).to(device)
        fake_img_reshape = fake_img_reshape * 2 - 1
        attack_hash = compute_result(fake_img_reshape, net, device=device)
        hash_values_list.append(attack_hash)
    tst_binary = torch.cat(hash_values_list, dim=0)

    # 测试图像的标签-candle（因为要攻击到同一个类别，标签都是一样的）
    label_str = '0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 ' \
                '1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0'
    label_list = [int(num) for num in label_str.split()]
    label_tensor = torch.tensor(label_list)
    tst_label = label_tensor.repeat(len(test_name_list), 1)
    print('攻击图像的哈希值和标签生成完毕...')

    # # 计算数据库图像的哈希值和标签
    # trn_binary, trn_label = compute_result_label(dataloader_database, net, device=device)
    # # 保存pt文件
    # torch.save(trn_binary, 'data/val_HashNet/trn_binary_16.pt')
    # torch.save(trn_label, 'data/val_HashNet/trn_label.pt')
    trn_binary = torch.load('data/val_CSQ/trn_binary_64.pt')
    trn_label = torch.load('data/val_CSQ/trn_label.pt')
    print('数据库图像哈希值和标签计算完毕，开始计算t-MAP...')
    # 计算top1000的t-MAP
    MAP = CalcTopTatgetMap(trn_binary.numpy(), tst_binary.numpy(), trn_label.numpy(), tst_label.numpy(), topk=1000)
    print('t-map:', MAP)


    # # Draw PR curve
    # mAP, cum_prec, cum_recall = CalcTopMapWithPR(tst_binary.numpy(), tst_label.numpy(),
    #                                              trn_binary.numpy(), trn_label.numpy(),
    #                                              topk=1000)
    # num_dataset = 128503
    # index_range = num_dataset // 100
    # index = [i * 100 - 1 for i in range(1, index_range + 1)]
    # max_index = max(index)
    # overflow = num_dataset - index_range * 100
    # index = index + [max_index + i for i in range(1, overflow + 1)]
    # c_prec = cum_prec[index]
    # c_recall = cum_recall[index]
    #
    # pr_data = {
    #     "index": index,
    #     "P": c_prec.tolist(),
    #     "R": c_recall.tolist()
    # }
    #
    # pr_curve_path = f"output/PR_curve/HTNN_HashNet32.json"
    # os.makedirs(os.path.dirname(pr_curve_path), exist_ok=True)
    # with open(pr_curve_path, 'w') as f:
    #     f.write(json.dumps(pr_data))
    # print("pr curve save to:", pr_curve_path)

