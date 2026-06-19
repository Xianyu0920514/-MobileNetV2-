import os
from PIL import Image
import numpy as np
import shutil
import glob

# --- 萬用路徑設定 ---
FOLDER_PATH = r"C:\Users\ss745\OneDrive\Desktop\深度學習\archive\Potato Leaf Disease Dataset in Uncontrolled Environment\Random_pictures"

GREEN_THRESHOLD = 0.15 

def clean_folder(folder_path):
    print(f"🕵️ 正在深層掃描資料夾：{folder_path}")
    
    # 🌟 修改點 1：使用 glob 進行遞迴掃描 (包含子資料夾)
    # 會抓取 .jpg, .jpeg, .png 不論大小寫
    files = []
    for ext in ('/**/*.jpg', '/**/*.jpeg', '/**/*.png', '/**/*.JPG', '/**/*.JPEG', '/**/*.PNG'):
        files.extend(glob.glob(folder_path + ext, recursive=True))

        # 🌟 新增這一行：利用 set 刪除重複的路徑，再轉回 list
    files = list(set(files)) 
   
    total_files = len(files)
    
    if total_files == 0:
        print("❌ 警告：依然找不到任何圖片！")
        print(f"💡 請檢查：該路徑下是否真的有圖片檔案？")
        # 幫你印出該目錄下到底有什麼，方便除錯
        if os.path.exists(folder_path):
            print(f"📁 資料夾內實際內容：{os.listdir(folder_path)}")
        else:
            print("📁 錯誤：連這個資料夾路徑都找不到，請確認路徑是否拼錯。")
        return

    print(f"📊 共找到 {total_files} 張圖片，開始進行綠色篩選...")

    trash_folder = os.path.join(os.path.dirname(folder_path), "Isolated_Green_Plants")
    if not os.path.exists(trash_folder):
        os.makedirs(trash_folder)

    moved_count = 0
    for i, file_path in enumerate(files):
        try:
            img = Image.open(file_path).convert('RGB').resize((100, 100))
            img_array = np.array(img)
            r, g, b = img_array[:,:,0], img_array[:,:,1], img_array[:,:,2]
            
            green_mask = (g > r * 1.1) & (g > b * 1.1) & (g > 50)
            green_ratio = np.sum(green_mask) / (100 * 100)
            
            if green_ratio > GREEN_THRESHOLD:
                file_name = os.path.basename(file_path)
                shutil.move(file_path, os.path.join(trash_folder, file_name))
                moved_count += 1
        except Exception:
            continue

    print(f"\n✨ 清洗完成！移除了 {moved_count} 張，剩餘 {total_files - moved_count} 張。")

if __name__ == "__main__":
    clean_folder(FOLDER_PATH)