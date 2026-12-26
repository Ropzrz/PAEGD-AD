import torch
import torch.nn as nn
import torch.nn.functional as F

class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc1 = nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        return self.sigmoid(avg_out + max_out)

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        padding = 3 if kernel_size == 7 else 1
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x_cat = torch.cat([avg_out, max_out], dim=1)
        return self.sigmoid(self.conv1(x_cat))

class CBAMBlock(nn.Module):
    def __init__(self, in_channels):
        super(CBAMBlock, self).__init__()
        self.ca = ChannelAttention(in_channels)
        self.sa = SpatialAttention()

    def forward(self, x):
        x = x * self.ca(x)
        x = x * self.sa(x)
        return x

class UNetDown(nn.Module):
    def __init__(self, in_size, out_size, normalize=True, use_cbam=True):
        super(UNetDown, self).__init__()
        layers = [nn.Conv2d(in_size, out_size, 4, 2, 1, bias=False)]
        if normalize:
            layers.append(nn.BatchNorm2d(out_size))
        layers.append(nn.LeakyReLU(0.2))
        self.model = nn.Sequential(*layers)
        self.use_cbam = use_cbam
        if use_cbam:
            self.cbam = CBAMBlock(out_size)

    def forward(self, x):
        out = self.model(x)
        if self.use_cbam:
            out = self.cbam(out)
        return out

class UNetUp(nn.Module):
    def __init__(self, in_size, out_size, use_dropout=False):
        super(UNetUp, self).__init__()
        layers = [
            nn.ConvTranspose2d(in_size, out_size, 4, 2, 1, bias=False),
            nn.BatchNorm2d(out_size),
            nn.ReLU(inplace=True)
        ]
        if use_dropout:
            layers.append(nn.Dropout(0.5))
        self.model = nn.Sequential(*layers)

    def forward(self, x, skip_input):
        x = self.model(x)
        # 动态对齐，防止除法陷阱
        diffY = skip_input.size()[2] - x.size()[2]
        diffX = skip_input.size()[3] - x.size()[3]
        if diffY > 0 or diffX > 0:
            x = F.pad(x, [diffX // 2, diffX - diffX // 2,
                          diffY // 2, diffY - diffY // 2])
        x = torch.cat((x, skip_input), 1)
        return x

class PRN(nn.Module):
    def __init__(self):
        super(PRN, self).__init__()
        self.down1 = UNetDown(7, 64, normalize=False)
        self.down2 = UNetDown(64, 128)
        self.down3 = UNetDown(128, 256)
        self.down4 = UNetDown(256, 512)
        self.down5 = UNetDown(512, 512)
        self.down6 = UNetDown(512, 512)
        self.down7 = UNetDown(512, 512, normalize=False)

        self.up1 = UNetUp(512, 512, use_dropout=True)
        self.up2 = UNetUp(1024, 512, use_dropout=True)
        self.up3 = UNetUp(1024, 512, use_dropout=True)
        self.up4 = UNetUp(1024, 256)
        self.up5 = UNetUp(512, 128)
        self.up6 = UNetUp(256, 64)

        self.final = nn.Sequential(
            nn.ConvTranspose2d(128, 3, 4, 2, 1),
            nn.Sigmoid() 
        )

    def forward(self, x_raw, x_gray, x_d):
        if x_raw.ndim != 4 or x_gray.ndim != 4 or x_d.ndim != 4:
            raise ValueError("PRN inputs must be BCHW tensors")
        if x_raw.shape[0] != x_gray.shape[0] or x_raw.shape[0] != x_d.shape[0]:
            raise ValueError("PRN inputs must have the same batch size")
        if x_raw.shape[-2:] != x_gray.shape[-2:] or x_raw.shape[-2:] != x_d.shape[-2:]:
            raise ValueError("Raw, gray, and depth inputs must have the same spatial size")

        original_height, original_width = x_raw.shape[-2:]
        # Seven stride-2 encoder stages require dimensions divisible by 2**7.
        # Pad at the bottom/right and crop the prediction back after decoding.
        multiple = 128
        pad_height = (-original_height) % multiple
        pad_width = (-original_width) % multiple
        if pad_height or pad_width:
            padding = (0, pad_width, 0, pad_height)
            x_raw = F.pad(x_raw, padding, mode="replicate")
            x_gray = F.pad(x_gray, padding, mode="replicate")
            x_d = F.pad(x_d, padding, mode="replicate")

        x = torch.cat([x_raw, x_gray, x_d], dim=1)
        d1 = self.down1(x)
        d2 = self.down2(d1)
        d3 = self.down3(d2)
        d4 = self.down4(d3)
        d5 = self.down5(d4)
        d6 = self.down6(d5)
        d7 = self.down7(d6)

        u1 = self.up1(d7, d6)
        u2 = self.up2(u1, d5)
        u3 = self.up3(u2, d4)
        u4 = self.up4(u3, d3)
        u5 = self.up5(u4, d2)
        u6 = self.up6(u5, d1)
        
        output = self.final(u6)
        return output[..., :original_height, :original_width]
