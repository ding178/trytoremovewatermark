import cv2
import os
import numpy as np

# --- 設定路徑 ---
path_wm = 'train/watermarkimage'      # 有浮水印
path_clean = 'train/nowatermarkimage' # 無浮水印 (原圖)
path_output = 'train/mymask'           # 輸出結果

if not os.path.exists(path_output):
    os.makedirs(path_output)

# 取得檔案列表
files = os.listdir(path_wm)
print(f"發現 {len(files)} 張圖片，開始製作精準 Mask...")

for filename in files:
    # 組合完整路徑
    file_wm = os.path.join(path_wm, filename)
    file_clean = os.path.join(path_clean, filename)
    
    # 檢查對應的原圖是否存在
    if not os.path.exists(file_clean):
        print(f"[跳過] 找不到對應的原圖: {filename}")
        continue
        
    # 1. 讀取兩張圖片
    img_wm = cv2.imread(file_wm)
    img_clean = cv2.imread(file_clean)
    
    if img_wm is None or img_clean is None:
        continue
        
    # 檢查尺寸是否一致 (有些資料集可能會裁切，必須防呆)
    if img_wm.shape != img_clean.shape:
        print(f"[跳過] 尺寸不符: {filename}")
        continue

    # --- 核心邏輯：計算絕對差值 (Absolute Difference) ---
    # 這行程式碼會算出每一個像素的差異。
    # 相同的背景相減會變成 0 (黑色)，有浮水印的地方會有數值。
    diff = cv2.absdiff(img_wm, img_clean)
    
    # 2. 轉成灰階
    diff_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    
    # 3. 二值化 (生成 Mask)
    # 這裡的門檻值 (Threshold) 設為 10 而不是 0，為什麼？
    # 因為 JPG 壓縮會產生肉眼看不見的「雜訊」。
    # 如果設為 0，背景會有很多細小的白點（壓縮雜訊）。
    # 設為 10~15 可以過濾掉這些雜訊，只保留真正的浮水印。
    _, mask = cv2.threshold(diff_gray, 15, 255, cv2.THRESH_BINARY)
    
    # 4. (可選) 形態學清理
    # 如果還是有雜訊，可以用「開運算」去除小白點
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    
    # (可選) 讓 Mask 稍微飽滿一點，確保覆蓋
    mask = cv2.dilate(mask, kernel, iterations=1)

    # 5. 儲存
    # 建議存成 PNG 格式，確保 Mask 邊緣不會再有 JPG 雜訊
    save_name = os.path.splitext(filename)[0] + ".png"
    cv2.imwrite(os.path.join(path_output, save_name), mask)

print("全部完成！Mask 已生成於 masks 資料夾。")