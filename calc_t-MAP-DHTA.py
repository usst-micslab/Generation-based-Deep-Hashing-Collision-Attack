from utils import *
import torch.utils.data as util_data
from Retrieval_HashNet_BigGAN import net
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

'''-------DHTA攻击算法-------'''
# loss function of DHTA
def target_adv_loss(clean_output, noisy_output, target_hash):

    k = clean_output.shape[-1]
    loss = -(noisy_output).mm(target_hash.t()).sum() / (k*len(target_hash))

    return loss

# according to the number of iterations, return the alpha
def get_factor(n):
    if n < 1000:
        return 0.1
    elif 1000 <= n < 1200:
        return 0.2
    elif 1200 <= n < 1400:
        return 0.3
    elif 1400 <= n < 1600:
        return 0.5
    elif 1600 <= n < 1800:
        return 0.7
    elif 1800 <= n < 2000:
        return 1

# clamp delta to image space
def clamp(delta, clean_imgs):
    MEAN = torch.tensor([[[0.485]], [[0.456]], [[0.406]]]).cuda()
    STD = torch.tensor([[[0.229]], [[0.224]], [[0.225]]]).cuda()

    clamp_imgs = (((delta.data + clean_imgs.data) * STD + MEAN) * 255).clamp(0, 255)
    clamp_delta = (clamp_imgs/255 - MEAN) / STD - clean_imgs.data

    return clamp_delta

# targeted attack for single query
def target_adv(model, query, target_hash, epsilon=0.032, alpha=1, num_iter=2000):
    delta = torch.zeros_like(query, requires_grad=True)
    clean_output = model(query)
    for i in range(num_iter):

        factor = get_factor(i)
        loss = target_adv_loss(clean_output, model.forward_factor(query+delta, factor), target_hash)
        loss.backward(retain_graph=True)

        delta.data = delta - alpha * delta.grad.detach() / torch.norm(delta.grad.detach(), 2)

        delta.data = clamp(delta, query).clamp(-epsilon, epsilon)
        delta.grad.zero_()

    return delta.detach()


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
        image_list=open('C:\\YLY\\DeepLearning\\DeepHash\\DeepHash-pytorch-master\\data\\imagenet\\test.txt').readlines(),
        transform=image_transform(resize_size=256, crop_size=224, data_set='test'))
    dataloader_test = util_data.DataLoader(dataset_test, batch_size=1, num_workers=6)

    # 读取攻击图像，进行对抗样本攻击，返回攻击后的查询哈希值
    for img, cls, _ in tqdm(dataloader_test):
        input_var = torch.autograd.Variable(img).cuda()
        delta = target_adv(net, input_var, seed_candle_HashNet32, epsilon=0.032)
        attack_hash = torch.sign(net(input_var+delta).data.cpu())
        attack_query_hash.append(attack_hash)
    tst_binary = torch.cat(attack_query_hash, dim=0)
    # # print('攻击图像哈希值计算完毕...')
    # tst_binary = seed_candle_DSH64.cpu()
    # tst_binary = np.repeat(tst_binary, 5000, axis=0)

    # 测试图像的标签（因为要攻击到同一个类别，标签都是一样的）
    label_tensor = torch.tensor(label_list)
    tst_label = label_tensor.repeat(len(dataloader_test), 1)
    # tst_label = label_tensor.repeat(1, 1)
    # print('攻击图像标签生成完毕...')

    # 计算数据库图像的哈希值和标签
    # trn_binary, trn_label = compute_result_label(dataloader_database, net, device=device)
    trn_binary = torch.load('data/val_DSH/trn_binary_64.pt')
    trn_label = torch.load('data/val_DSH/trn_label.pt')
    # print('数据库图像哈希值和标签计算完毕，开始计算t-MAP...')

    # 计算top1000的t-MAP
    MAP = CalcTopTatgetMap(trn_binary.numpy(), tst_binary.numpy(), trn_label.numpy(), tst_label.numpy(), topk=1000)
    print('t-map:', MAP)

    # Draw PR curve
    mAP, cum_prec, cum_recall = CalcTopMapWithPR(tst_binary.numpy(), tst_label.numpy(),
                                                 trn_binary.numpy(), trn_label.numpy(),
                                                 topk=1000)
    num_dataset = 128503
    index_range = num_dataset // 100
    index = [i * 100 - 1 for i in range(1, index_range + 1)]
    max_index = max(index)
    overflow = num_dataset - index_range * 100
    index = index + [max_index + i for i in range(1, overflow + 1)]
    c_prec = cum_prec[index]
    c_recall = cum_recall[index]

    pr_data = {
        "index": index,
        "P": c_prec.tolist(),
        "R": c_recall.tolist()
    }

    pr_curve_path = f"output/PR_curve/Origin_DSH64.json"
    os.makedirs(os.path.dirname(pr_curve_path), exist_ok=True)
    with open(pr_curve_path, 'w') as f:
        f.write(json.dumps(pr_data))
    print("pr curve save to:", pr_curve_path)
