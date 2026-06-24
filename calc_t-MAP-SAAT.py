from utils import *
import torch.utils.data as util_data
from Retrieval_CSQ_BigGAN import net
from draw_PR_curve import CalcTopMapWithPR
import json
from models.SAAT.adv_generator.pgd import PGDGenerator
import os
os.environ['KMP_DUPLICATE_LIB_OK'] ='TRUE'

# 读取目标图像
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

# class HashingDataset(Dataset):
#     def __init__(
#             self,
#             data_path,
#             img_filename,
#             label_filename,
#             transform=transforms.Compose([
#                 transforms.Resize(256),
#                 transforms.CenterCrop(224),
#                 transforms.ToTensor(),
#                 # transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
#             ])):
#         self.img_path = data_path
#         self.transform = transform
#         img_filepath = os.path.join(data_path, img_filename)
#         fp = open(img_filepath, 'r')
#         self.img_filename = [x.strip() for x in fp]
#         fp.close()
#         label_filepath = os.path.join(data_path, label_filename)
#         self.label = np.loadtxt(label_filepath, dtype=np.int64)
#
#     def __getitem__(self, index):
#         img = Image.open(os.path.join(self.img_path, self.img_filename[index]))
#         img = img.convert('RGB')
#         if self.transform is not None:
#             img = self.transform(img)
#         label = torch.from_numpy(self.label[index]).float()
#         return img, label, index
#
#     def __len__(self):
#         return len(self.img_filename)
#
#
# def get_dataset_filename(split):
#     filename = {
#         'train': ('train_img.txt', 'train_label.txt'),
#         'test': ('test_img.txt', 'test_label.txt'),
#         'database': ('database_img.txt', 'database_label.txt')
#     }
#     return filename[split]
#
#
# def get_data_loader(data_dir, dataset_name, split, batch_size, shuffle=False, num_workers=4):
#     """
#     return dataloader and data number
#     :param num_workers:
#     :param shuffle:
#     :param batch_size:
#     :param data_dir:
#     :param dataset_name:
#     :param split: choice from ('train, 'test', 'database')
#     :return:
#     """
#     file_name, label_name = get_dataset_filename(split)
#     dataset = HashingDataset(os.path.join(data_dir, dataset_name), file_name, label_name)
#     data_loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)
#     return data_loader, len(dataset)

if __name__ == "__main__":
    attack_query_hash = []

    # 待攻击的类别标签(candle)（因为要攻击到同一个类别，标签都是一样的）
    label_str = '0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 ' \
                '1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0'
    label_list = [int(num) for num in label_str.split()]

    # candle的种子哈希
    seed_candle_DSH64 = torch.tensor([[
        1., -1., -1., 1., 1., -1., -1., -1., -1., 1., 1., -1., -1., -1.,
        -1., 1., -1., -1., -1., 1., 1., 1., 1., -1., 1., 1., -1., -1.,
        -1., 1., 1., 1., 1., -1., 1., 1., 1., 1., 1., 1., -1., 1.,
        -1., -1., 1., -1., 1., -1., -1., 1., 1., 1., -1., 1., -1., -1.,
        1., 1., -1., -1., 1., -1., -1., -1.
    ]], device=device)

    seed_candle_DSH32 = torch.tensor([[
        1., -1., -1., 1., -1., -1., -1., 1., 1., -1., -1., 1., -1., -1.,
        1., 1., 1., -1., 1., 1., 1., -1., -1., -1., -1., -1., 1., -1.,
        1., 1., 1., -1.
    ]], device=device)

    seed_candle_DSH16 = torch.tensor([[
        1., 1., -1., -1., -1., 1., -1., -1., -1., 1., 1., -1., 1., 1.,
        1., 1.
    ]], device=device)

    # candle的种子哈希
    seed_candle_HashNet64 = torch.tensor([[
        1., 1., 1., 1., -1., 1., 1., 1., -1., -1., -1., -1., 1., 1.,
        -1., 1., -1., -1., -1., -1., -1., -1., 1., -1., -1., 1., -1., -1.,
        1., -1., -1., -1., 1., -1., -1., -1., 1., -1., 1., -1., 1., 1.,
        -1., -1., 1., 1., 1., -1., 1., -1., -1., -1., 1., -1., 1., 1.,
        1., -1., -1., -1., -1., 1., 1., 1.
    ]], device=device)

    seed_candle_HashNet32 = torch.tensor([[
        -1., 1., 1., -1., 1., 1., -1., -1., -1., 1., -1., 1., -1., 1.,
        1., 1., -1., -1., -1., -1., 1., -1., -1., -1., -1., -1., -1., -1.,
        1., -1., -1., -1.
    ]], device=device)

    seed_candle_HashNet16 = torch.tensor([[
        1., -1., -1., -1., -1., -1., -1., -1., 1., -1., 1., 1., -1., 1.,
        1., -1.
    ]], device=device)

    seed_candle_CSQ64 = torch.tensor([[
        1., 1., -1., -1., 1., 1., -1., -1., 1., 1., -1., -1., 1., 1.,
        -1., -1., -1., -1., 1., 1., -1., -1., 1., 1., -1., -1., 1., 1.,
        -1., -1., 1., 1., -1., -1., 1., 1., -1., -1., 1., 1., -1., -1.,
        1., 1., -1., -1., 1., 1., 1., 1., -1., -1., 1., 1., -1., -1.,
        1., 1., -1., -1., 1., 1., -1., -1.
    ]], device=device)

    seed_candle_CSQ32 = torch.tensor([[
        -1., -1., 1., 1., -1., -1., 1., 1., -1., -1., 1., 1., -1., -1.,
        1., 1., 1., 1., -1., -1., 1., 1., -1., -1., 1., 1., -1., -1.,
        1., 1., -1., -1.
    ]], device=device)

    seed_candle_CSQ16 = torch.tensor([[
        -1., 1., 1., -1., 1., -1., -1., 1., -1., -1., 1., -1., 1., 1.,
        -1., 1.
    ]], device=device)

    # 将测试标签作为添加对抗样本的原始图片
    dataset_test = ImageList(
        data_path='C:\\YLY\\DeepLearning\\DeepHash\\DeepHash-pytorch-master\\data\\imagenet\\',
        image_list=open('C:\\YLY\\DeepLearning\\DeepHash\\DeepHash-pytorch-master\\data\\imagenet\\test_1.txt').readlines(),
        transform=image_transform(resize_size=256, crop_size=224, data_set='test'))
    dataloader_test = util_data.DataLoader(dataset_test, batch_size=1, num_workers=6)

    # data_path = 'C:\\YLY\\DeepLearning\\DeepHash\\DeepHash-pytorch-master\\data\\'
    # test_loader, num_test = get_data_loader(data_path, 'imagenet', 'test', batch_size=128, shuffle=False)

    # 读取攻击图像，进行对抗样本攻击，返回攻击后的查询哈希值
    # adv_generator = PGDGenerator(net, eps=0.314)
    # for img, cls, _ in tqdm(dataloader_test):
    #     img = img.to(device)
    #     adv_query = adv_generator(img, seed_candle_CSQ64)
    #     attack_hash = torch.sign(net(adv_query)).data.cpu()
    #     attack_query_hash.append(attack_hash)
    # tst_binary = torch.cat(attack_query_hash, dim=0)

    tst_binary = seed_candle_CSQ64.cpu()
    tst_binary = np.repeat(tst_binary, len(dataloader_test), axis=0)

    # 测试图像的标签（因为要攻击到同一个类别，标签都是一样的）
    label_tensor = torch.tensor(label_list)
    tst_label = label_tensor.repeat(len(dataloader_test), 1)

    # 计算数据库图像的哈希值和标签
    # trn_binary, trn_label = compute_result_label(dataloader_database, net, device=device)
    trn_binary = torch.load('data/val_CSQ/trn_binary_64.pt')
    trn_label = torch.load('data/val_CSQ/trn_label.pt')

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
    # pr_curve_path = f"output/06 PR_curve/SAAT_HashNet32.json"
    # os.makedirs(os.path.dirname(pr_curve_path), exist_ok=True)
    # with open(pr_curve_path, 'w') as f:
    #     f.write(json.dumps(pr_data))
    # print("pr curve save to:", pr_curve_path)
