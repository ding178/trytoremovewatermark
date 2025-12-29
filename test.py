import torch
import torch.nn as nn
import os
import random  # 記得加回 random
import numpy as np
from torchvision import transforms, models
from torchvision.utils import save_image
from PIL import Image

# 引入計算相似度的套件
try:
    from skimage.metrics import structural_similarity as ssim
    has_skimage = True
except ImportError:
    print("警告：未安裝 scikit-image，將無法計算 SSIM。請執行 pip install scikit-image")
    has_skimage = False

# ==========================================
# 模型定義 (ResUNet)
# ==========================================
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

class ResUNet(nn.Module):
    def __init__(self):
        super(ResUNet, self).__init__()
        self.base_model = models.resnet34(weights=models.ResNet34_Weights.DEFAULT)
        self.base_layers = list(self.base_model.children())
        
        self.layer0 = nn.Sequential(*self.base_layers[:3]) 
        self.maxpool = self.base_layers[3]                 
        self.layer1 = nn.Sequential(*self.base_layers[4])  
        self.layer2 = nn.Sequential(*self.base_layers[5]) 
        self.layer3 = nn.Sequential(*self.base_layers[6]) 
        self.layer4 = nn.Sequential(*self.base_layers[7]) 
        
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
        x0 = self.layer0(x)
        x_pool = self.maxpool(x0)
        x1 = self.layer1(x_pool)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)
        
        d4 = self.up4(x4)
        d4 = torch.cat((d4, x3), dim=1)
        d4 = self.dec4(d4)
        
        d3 = self.up3(d4)
        d3 = torch.cat((d3, x2), dim=1)
        d3 = self.dec3(d3)
        
        d2 = self.up2(d3)
        d2 = torch.cat((d2, x1), dim=1)
        d2 = self.dec2(d2)
        
        d1 = self.up1(d2)
        d1 = torch.cat((d1, x0), dim=1) 
        d1 = self.dec1(d1)
        
        d0 = self.up0(d1)
        d0 = self.dec0(d0)
        
        return self.final(d0)

# ==========================================
# 工具函式
# ==========================================
def calculate_similarity(tensor_out, path_gt):
    """計算 SSIM 相似度"""
    if not has_skimage: return 0.0
    if not os.path.exists(path_gt): return 0.0
        
    img_gt = Image.open(path_gt).convert("RGB").resize((256, 256))
    img_gt = np.array(img_gt)

    out_img = tensor_out.squeeze(0).cpu().detach()
    out_img = torch.clamp(out_img, 0, 1)
    out_img = out_img.permute(1, 2, 0).numpy()
    out_img = (out_img * 255).astype(np.uint8)

    score = ssim(out_img, img_gt, channel_axis=2, data_range=255)
    return score

def test():
    # 路徑設定
    TEST_DIR = 'test/Watermarked_image'
    GT_DIR = 'test/Watermark_free_image'
    OUTPUT_DIR = 'result1'
    SUCCESS_DIR = os.path.join(OUTPUT_DIR, 'success')
    FAIL_DIR = os.path.join(OUTPUT_DIR, 'fail')
    
    MODEL_PATH = 'watermark_remover_final.pth'
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    
    # 建立輸出資料夾
    for d in [OUTPUT_DIR, SUCCESS_DIR, FAIL_DIR]:
        if not os.path.exists(d):
            os.makedirs(d)

    # 載入模型
    model = ResUNet().to(DEVICE)
    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
        print(f"模型載入成功 ({DEVICE})")
    else:
        print("錯誤：找不到模型檔案")
        return

    model.eval()
    
    # 定義轉換 (保持一致)
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
    ])

    # 取得檔案列表
    all_files = os.listdir(TEST_DIR)
    valid_files = [f for f in all_files if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

    # 隨機抽取
    sample_num = 100
    if len(valid_files) > sample_num:
        selected_files = random.sample(valid_files, sample_num)
        print(f"隨機抽取 {sample_num} 張進行測試...")
    else:
        selected_files = valid_files
        print(f"測試全部 {len(valid_files)} 張圖片...")

    print(f"{'檔名':<30} {'相似度(SSIM)':<15} {'結果'}")
    print("-" * 60)

    success_count = 0
    
    with torch.no_grad():
        for file_name in selected_files:
            img_path = os.path.join(TEST_DIR, file_name)
            gt_path = os.path.join(GT_DIR, file_name)
            
            # 1. 處理輸入圖 (Input)
            img = Image.open(img_path).convert("RGB")
            input_tensor = transform(img).unsqueeze(0).to(DEVICE)
            
            # 2. 模型推論 (Output)
            output = model(input_tensor)
            
            # 3. 計算相似度 & 準備 GT Tensor
            score = 0.0
            has_gt = os.path.exists(gt_path)
            
            gt_tensor = None
            if has_gt:
                # 計算分數
                score = calculate_similarity(output, gt_path)
                # 載入 GT 用於拼圖
                gt_img = Image.open(gt_path).convert("RGB")
                gt_tensor = transform(gt_img).unsqueeze(0).to(DEVICE)
            
            # 4. 製作對比圖 (Input | Output | GT) 
            # 確保 output 數值在 0-1 之間，避免存圖異常
            output_clamped = torch.clamp(output, 0, 1)
            
            if has_gt:
                # 拼接順序：有浮水印圖 | 去除後結果 | 正確解答(GT)
                # dim=3 代表在寬度方向拼接
                comparison_img = torch.cat([input_tensor, output_clamped, gt_tensor], dim=3)
            else:
                # 如果沒有 GT，只拼 Input | Output
                comparison_img = torch.cat([input_tensor, output_clamped], dim=3)

            # 5. 判斷與存檔
            if score > 0.95:
                status = "成功"
                save_folder = SUCCESS_DIR
                success_count += 1
            else:
                status = "失敗"
                save_folder = FAIL_DIR
            
            # 檔名加上前綴 (例如: comp_檔名.jpg)
            save_path = os.path.join(save_folder, f"comp_{file_name}")
            save_image(comparison_img, save_path)
            
            print(f"{file_name:<30} {score:.4f}           {status}")
            
    print("-" * 60)
    print(f"測試完成！成功率: {success_count / len(selected_files) * 100:.2f}% ({success_count}/{len(selected_files)})")
    print(f"圖片格式說明：左邊=有浮水印輸入 | 中間=模型去除結果 | 右邊=無浮水印原圖(GT)")

if __name__ == "__main__":
    test()