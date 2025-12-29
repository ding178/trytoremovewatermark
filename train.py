import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
import os
import random
from tqdm import tqdm

# --- 1. 定義資料集 (維持不變) ---
class WatermarkDataset(Dataset):
    def __init__(self, wm_dir, clean_dir, mask_dir, transform=None, limit=None):
        self.wm_dir = wm_dir
        self.clean_dir = clean_dir
        self.mask_dir = mask_dir
        self.transform = transform
        
        all_files = [f for f in os.listdir(wm_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
        
        if limit and len(all_files) > limit:
            print(f"[硬體限制模式] 原始資料有 {len(all_files)} 張，精選隨機抽取 {limit} 張...")
            random.seed(42) 
            self.files = random.sample(all_files, limit)
        else:
            print(f"載入全部 {len(all_files)} 張圖片進行訓練...")
            self.files = all_files

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        file_name = self.files[idx]
        wm_path = os.path.join(self.wm_dir, file_name)
        clean_path = os.path.join(self.clean_dir, file_name)
        file_base = os.path.splitext(file_name)[0]
        mask_name = file_base + ".png" 
        mask_path = os.path.join(self.mask_dir, mask_name)

        wm_img = Image.open(wm_path).convert("RGB")
        clean_img = Image.open(clean_path).convert("RGB")
        
        if os.path.exists(mask_path):
            mask_img = Image.open(mask_path).convert("L")
        else:
            mask_img = Image.new('L', wm_img.size, 0)

        if self.transform:
            wm_img = self.transform(wm_img)
            clean_img = self.transform(clean_img)
            mask_img = self.transform(mask_img)

        return wm_img, clean_img, mask_img

# --- 2. 定義 ResNet Block (用於解碼器) ---
class ConvBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.conv(x)

# --- 3. 修正後的模型：ResNet34-UNet (已修復尺寸匹配問題) ---
class ResUNet(nn.Module):
    def __init__(self):
        super(ResUNet, self).__init__()
        
        # 載入預訓練的 ResNet34
        # 注意：在 test.py 中如果沒有網路，可將 weights 設為 None，或保持不變 (它會嘗試快取)
        self.base_model = models.resnet34(weights=models.ResNet34_Weights.DEFAULT)
        self.base_layers = list(self.base_model.children())
        
        # Encoder (下採樣路徑)
        # layer0: Conv1, BN, ReLU -> 輸出尺寸 (N, 64, H/2, W/2)
        self.layer0 = nn.Sequential(*self.base_layers[:3]) 
        
        # 修正點：加入 MaxPool 層 -> 輸出尺寸 (N, 64, H/4, W/4)
        self.maxpool = self.base_layers[3]                 
        
        # layer1: 接收 MaxPool 的輸出 -> 輸出尺寸 (N, 64, H/4, W/4)
        self.layer1 = nn.Sequential(*self.base_layers[4])  
        self.layer2 = nn.Sequential(*self.base_layers[5])  # (N, 128, H/8, W/8)
        self.layer3 = nn.Sequential(*self.base_layers[6])  # (N, 256, H/16, W/16)
        self.layer4 = nn.Sequential(*self.base_layers[7])  # (N, 512, H/32, W/32)
        
        # Decoder (上採樣路徑)
        self.up4 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec4 = ConvBlock(256 + 256, 256)
        
        self.up3 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec3 = ConvBlock(128 + 128, 128)
        
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec2 = ConvBlock(64 + 64, 64)
        
        self.up1 = nn.ConvTranspose2d(64, 64, 2, stride=2)
        self.dec1 = ConvBlock(64 + 64, 64) 
        
        self.up0 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec0 = ConvBlock(32, 32)
        
        self.final = nn.Conv2d(32, 3, kernel_size=1)

    def forward(self, x):
        # Encoder
        x0 = self.layer0(x)      # 128x128 (假設輸入 256)
        x_pool = self.maxpool(x0)# 64x64  <-- 修正點：這裡會把尺寸變小
        x1 = self.layer1(x_pool) # 64x64
        x2 = self.layer2(x1)     # 32x32
        x3 = self.layer3(x2)     # 16x16
        x4 = self.layer4(x3)     # 8x8
        
        # Decoder
        d4 = self.up4(x4)        # 8->16
        d4 = torch.cat((d4, x3), dim=1)
        d4 = self.dec4(d4)
        
        d3 = self.up3(d4)        # 16->32
        d3 = torch.cat((d3, x2), dim=1)
        d3 = self.dec3(d3)
        
        d2 = self.up2(d3)        # 32->64
        d2 = torch.cat((d2, x1), dim=1)
        d2 = self.dec2(d2)
        
        d1 = self.up1(d2)        # 64->128
        # 現在 d1 是 128x128，x0 也是 128x128，可以成功拼接了
        d1 = torch.cat((d1, x0), dim=1) 
        d1 = self.dec1(d1)
        
        d0 = self.up0(d1)        # 128->256
        d0 = self.dec0(d0)
        
        return self.final(d0)

# --- 4. 感知損失 (VGG Perceptual Loss) ---
# 這能讓模型學會「紋理」而不只是像素顏色，讓結果更清晰
class VGGPerceptualLoss(nn.Module):
    def __init__(self, resize=True):
        super(VGGPerceptualLoss, self).__init__()
        blocks = []
        # 使用 VGG16 的前幾層來提取特徵
        blocks.append(models.vgg16(weights=models.VGG16_Weights.DEFAULT).features[:4].eval())
        blocks.append(models.vgg16(weights=models.VGG16_Weights.DEFAULT).features[4:9].eval())
        blocks.append(models.vgg16(weights=models.VGG16_Weights.DEFAULT).features[9:16].eval())
        blocks.append(models.vgg16(weights=models.VGG16_Weights.DEFAULT).features[16:23].eval())
        
        for bl in blocks:
            for p in bl.parameters():
                p.requires_grad = False
        self.blocks = nn.ModuleList(blocks)
        self.transform = nn.functional.interpolate
        self.mean = torch.nn.Parameter(torch.tensor([0.485, 0.456, 0.406]).view(1,3,1,1))
        self.std = torch.nn.Parameter(torch.tensor([0.229, 0.224, 0.225]).view(1,3,1,1))
        self.resize = resize

    def forward(self, input, target):
        if input.shape[1] != 3:
            input = input.repeat(1, 3, 1, 1)
            target = target.repeat(1, 3, 1, 1)
        input = (input-self.mean) / self.std
        target = (target-self.mean) / self.std
        if self.resize:
            input = self.transform(input, mode='bilinear', size=(224, 224), align_corners=False)
            target = self.transform(target, mode='bilinear', size=(224, 224), align_corners=False)
        loss = 0.0
        x = input
        y = target
        for block in self.blocks:
            x = block(x)
            y = block(y)
            loss += torch.nn.functional.l1_loss(x, y)
        return loss

# --- 5. 綜合損失函數 (L1 + Mask加權 + 感知損失) ---
class HybridLoss(nn.Module):
    def __init__(self, mask_weight=10.0, perceptual_weight=0.1):
        super().__init__()
        self.l1 = nn.L1Loss(reduction='none') 
        self.perceptual = VGGPerceptualLoss().to("cuda" if torch.cuda.is_available() else "cpu")
        self.mask_weight = mask_weight
        self.perceptual_weight = perceptual_weight

    def forward(self, output, target, mask):
        # 1. Pixel Loss (Mask 加權)
        pixel_loss = self.l1(output, target)
        weight_map = 1 + mask * (self.mask_weight - 1)
        weighted_pixel_loss = (pixel_loss * weight_map).mean()
        
        # 2. Perceptual Loss
        perc_loss = self.perceptual(output, target)
        
        return weighted_pixel_loss + (self.perceptual_weight * perc_loss)

# --- 6. 訓練主程式 ---
def train():
    BATCH_SIZE = 8       
    EPOCHS = 50          
    LR = 0.0002
    LIMIT_NUM = 5000     
    
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用裝置: {DEVICE} | 模型架構: ResNet34-UNet (Transfer Learning)")

    TRAIN_WM = 'train/watermarkimage'
    TRAIN_CLEAN = 'train/nowatermarkimage'
    TRAIN_MASK = 'train/mark'

    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
    ])

    dataset = WatermarkDataset(TRAIN_WM, TRAIN_CLEAN, TRAIN_MASK, transform, limit=LIMIT_NUM)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    # 初始化新模型
    model = ResUNet().to(DEVICE)
    
    # 使用 AdamW 優化器 (比 Adam 更好一點)
    optimizer = optim.AdamW(model.parameters(), lr=LR)
    
    # 使用混合損失函數
    criterion = HybridLoss(mask_weight=10.0, perceptual_weight=0.1)

    # 學習率排程器 (讓學習率慢慢下降，收斂更穩)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    for epoch in range(EPOCHS):
        model.train()
        loop = tqdm(dataloader, total=len(dataloader), leave=True)
        total_loss = 0

        for wm_imgs, clean_imgs, mask_imgs in loop:
            wm_imgs = wm_imgs.to(DEVICE)
            clean_imgs = clean_imgs.to(DEVICE)
            mask_imgs = mask_imgs.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(wm_imgs)
            
            loss = criterion(outputs, clean_imgs, mask_imgs)
            
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            loop.set_description(f"Epoch [{epoch+1}/{EPOCHS}]")
            loop.set_postfix(loss=loss.item())
        
        scheduler.step() # 更新學習率

        if (epoch + 1) % 10 == 0:
            torch.save(model.state_dict(), f"watermark_remover_ep{epoch+1}.pth")

    torch.save(model.state_dict(), "watermark_remover_final.pth")
    print("訓練完成！使用 ResNet34 作為核心，效果應有顯著提升。")

if __name__ == "__main__":
    train()