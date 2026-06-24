import torch
import torch.nn as nn
from models.CNNHash.encoder import Deephash
from options import HiDDenConfiguration

class Hidden:
    def __init__(self, configuration: HiDDenConfiguration, device: torch.device):

        super(Hidden, self).__init__()
        self.deephash = Deephash(configuration).to(device)
        self.optimizer = torch.optim.Adam(self.deephash.parameters(),lr=0.001)
        self.config = configuration
        self.device = device
        self.mse_loss = nn.MSELoss().to(device)


    def train_on_batch(self, images):

        attack_num = 49

        with torch.enable_grad():

            before, after, hash_code = self.deephash(images)

            loss_sim_sum = 0
            loss_dif_sum = 0
            loss_dif_avg_sum = 0

            self.optimizer.zero_grad()

            for num_in_fea in range(1, attack_num + 1):

                loss_sim = self.mse_loss(hash_code[0], hash_code[num_in_fea])
                loss_dif = self.mse_loss(hash_code[0], hash_code[num_in_fea + attack_num])
                loss_dif_avg = self.mse_loss(after[0], after[num_in_fea + attack_num])

                loss_sim = torch.sigmoid(loss_sim)
                loss_dif = torch.sigmoid(loss_dif)
                loss_dif_avg = torch.sigmoid(loss_dif_avg)

                loss_sim_sum = loss_sim_sum + loss_sim
                loss_dif_sum = loss_dif_sum + loss_dif
                loss_dif_avg_sum = loss_dif_avg_sum + loss_dif_avg

            #将平均池化前后的特征图谱设置一个loss，使它们的距离尽可能接近
            # loss_b_avg_a = self.mse_loss(before, after)
            # loss_b_avg_a = F.sigmoid(loss_b_avg_a)
            ######
            # loss2
            loss =  (loss_sim_sum/attack_num) - (loss_dif_sum/attack_num) - 0.05*(loss_dif_avg_sum/attack_num)
            #loss1


            loss.backward(retain_graph=True)

            self.optimizer.step()

        losses = {
            'similar_loss    ': (loss_sim_sum/attack_num).item(),
            'different_loss  ': (loss_dif_sum/attack_num).item(),
            'avgpool_loss_ba ': (loss_dif_avg_sum/attack_num).item(),
            'loss            ': loss.item()
        }

        return losses, hash_code


    def validate_on_batch(self, images):

        batch_size = images.shape[0]
        loss = []

        _, _, hash_code = self.deephash(images)
        # with torch.no_grad():
        #
        #     _, _, hash_code = self.deephash(images)
        #
        #     for num_in_fea in range(1, batch_size):
        #         # 计算哈希距离的部分
        #         loss.append(self.mse_loss(hash_code[0], hash_code[num_in_fea]))

        return loss, hash_code

    def test_single(self,images):

        with torch.no_grad():

            before_a,after_a,hash_code = self.deephash(images)

        return before_a,after_a,hash_code

    def to_stirng(self):
        return '{}\n'.format(str(self.deephash))



