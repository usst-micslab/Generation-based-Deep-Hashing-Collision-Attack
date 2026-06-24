import torch
import torch.nn as nn
from model.hashmodel import DeepHash


# model config
class Hidden:
    def __init__(self, winsz, hash_len, device) -> None:
        super(Hidden, self).__init__()

        self.deephash = DeepHash(winsz, hash_len).to(device)
        self.optimizer = torch.optim.SGD(
            self.deephash.parameters(), lr=0.01, momentum=0.9
        )
        self.mse_loss = nn.MSELoss().to(device)
        self.scheduler = torch.optim.lr_scheduler.StepLR(
            self.optimizer, step_size=20, gamma=0.1
        )
        self.cross_loss = nn.CrossEntropyLoss().to(device)
        self.device = device

    def train_on_batch(self, images):
        with torch.enable_grad():
            feats, hashcodes, preds = self.deephash(images)

            loss_sim_sum = 0
            loss_dif_sum = 0
            loss_dif_bef_sum = 0

            self.optimizer.zero_grad()

            for num_in_fea in range(1, 68):
                loss_sim = self.mse_loss(hashcodes[0], hashcodes[num_in_fea])
                loss_dif = self.mse_loss(hashcodes[0], hashcodes[num_in_fea + 62])
                loss_dif_bef = self.mse_loss(feats[0], feats[num_in_fea + 62])

                loss_sim = torch.sigmoid(loss_sim)
                loss_dif = torch.sigmoid(loss_dif)
                loss_dif_bef = torch.sigmoid(loss_dif_bef)

                loss_sim_sum = loss_sim_sum + loss_sim
                loss_dif_sum = loss_dif_sum + loss_dif
                loss_dif_bef_sum = loss_dif_bef_sum + loss_dif_bef

            label1 = torch.empty(68, dtype=torch.long).random_(68)
            label2 = torch.ones(67, dtype=torch.long) * label1[0]
            labels = torch.cat([label2, label1], dim=0).to(self.device)
            cross_loss = self.cross_loss(preds, labels)

            loss = (
                (loss_sim_sum / 67)
                - (loss_dif_sum / 67)
                - 0 * (loss_dif_bef_sum / 67)
                + 0.01 * cross_loss
            )

            loss.backward(retain_graph=True)

            self.optimizer.step()

        losses = {
            "sim_loss": (loss_sim_sum / 67).item(),
            "dif_loss": (loss_dif_sum / 67).item(),
            "bef_loss": (loss_dif_bef_sum / 67).item(),
            "cro_loss": 0.01 * cross_loss.item(),
            "loss    ": loss.item(),
        }

        return losses, hashcodes

    def validate_on_batch(self, images):
        batch_size = images.shape[0]
        loss = []

        with torch.no_grad():
            _, hashcodes, _ = self.deephash(images)

            for num_in_fea in range(1, batch_size):
                loss.append(self.mse_loss(hashcodes[0], hashcodes[num_in_fea]))

        return loss, hashcodes

    def test_single(self, images):
        with torch.no_grad():
            _, hashcodes, _ = self.deephash(images)

        return hashcodes

    def to_stirng(self):
        return "{}\n".format(str(self.deephash))
