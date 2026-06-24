import torch.nn as nn
from models.TMCIH.pvt_v2 import pvt_v2_b0 as Pvt
from options import HiDDenConfiguration


class Deephash(nn.Module):

    def __init__(self, config: HiDDenConfiguration):
        super(Deephash, self).__init__()
        self.Pvt = Pvt()
        self.avgpool0 = nn.AvgPool2d(56)
        self.avgpool1 = nn.AvgPool2d(28)
        self.avgpool2 = nn.AvgPool2d(14)
        self.avgpool3 = nn.AvgPool2d(7)
        self.faltten = nn.Flatten()
        self.fc = nn.Linear(256, config.L)

    def forward(self, image):
        after_avg = []
        fea = self.Pvt(image)
        after_avg0 = self.avgpool0(fea[0])
        after_avg.append(after_avg0)
        after_avg1 = self.avgpool1(fea[1])
        after_avg.append(after_avg1)
        after_avg2 = self.avgpool2(fea[2])
        after_avg.append(after_avg2)
        after_avg3 = self.avgpool3(fea[3])
        after_avg.append(after_avg3)
        hash_faltten = self.faltten(after_avg3)
        hash = self.fc(hash_faltten)

        return hash, after_avg
