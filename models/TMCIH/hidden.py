import torch
import torch.nn as nn
from models.TMCIH.encoder import Deephash
from options import HiDDenConfiguration


class Hidden:
    def __init__(self, configuration: HiDDenConfiguration, device: torch.device):
        super(Hidden, self).__init__()
        self.deephash = Deephash(configuration).to(device)
        self.optimizer = torch.optim.Adam(self.deephash.parameters(), lr=0.001)
        self.config = configuration
        self.device = device
        self.mse_loss = nn.MSELoss().to(device)

    def validate_on_batch(self, images):
        batch_size = images.shape[0]
        loss = []

        hash_code, _ = self.deephash(images)
        # with torch.no_grad():
        #     hash_code, _ = self.deephash(images)
        #
        #     for num_in_fea in range(1, batch_size):
        #         # 计算哈希距离的部分
        #         loss.append(self.mse_loss(hash_code[0], hash_code[num_in_fea]))

        return loss, hash_code
