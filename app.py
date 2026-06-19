import gradio as gr
import tensorflow as tf
from PIL import Image
import numpy as np
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ==========================================================
# 1. 載入功力大增的二階段雙模型
# ==========================================================
try:
    model_gatekeeper = tf.keras.models.load_model(os.path.join(BASE_DIR, 'potato_detector_binary.keras'))          # 模型 A (魔鬼特訓保全)
    model_classifier = tf.keras.models.load_model(os.path.join(BASE_DIR, 'potato_disease_classifier_clean_V2.keras')) # 模型 B (30輪微調專家)
    print("✅ 成功載入二階段級聯雙模型！")
except Exception as e:
    print(f"❌ 載入模型失敗: {e}")

CLASS_NAMES_A = ['NotPotato', 'Potato']
CLASS_NAMES_B = ['Bacteria', 'Fungi', 'Healthy', 'Nematode', 'Pest', 'Phytopthora', 'Virus']
CHINESE_LABELS = {
    'Bacteria': '細菌性病害', 'Fungi': '真菌性病害', 'Healthy': '健康葉片',
    'Nematode': '線蟲病害', 'Pest': '蟲害痕跡', 'Phytopthora': '晚疫病 (疫病菌)', 'Virus': '病毒性病害'
}

# ==========================================================
# 2. 二階段黃金管線邏輯
# ==========================================================
def predict_potato_pipeline(img):
    if img is None: return "請上傳照片"
    
    # 影像預處理 (保持原始 0~255 餵給模型，模型內建 Rescaling 會處理)
    img = img.resize((224, 224))
    img_array = tf.keras.utils.img_to_array(img)
    img_array = np.expand_dims(img_array, 0)
    
    # 🚪 【第一階段：讓特訓後的保全 A 檢驗結構】
    pred_a = model_gatekeeper.predict(img_array)
    idx_a = np.argmax(pred_a[0])
    label_a = CLASS_NAMES_A[idx_a]
    conf_a = float(pred_a[0][idx_a])
    
    print(f"\n--- [第一階段防呆] Potato: {pred_a[0][1]*100:.2f}% | NotPotato: {pred_a[0][0]*100:.2f}%")
    
    if label_a == 'NotPotato':
        return (f"⚠️ 無法辨識：第一階段防呆過濾攔截！\n"
                f"AI 判定這【不是】馬鈴薯葉片 (判定為雜物信心度: {conf_a*100:.2f}%)\n\n"
                f"💡 提示：請重新拍攝清晰、背景單純的馬鈴薯葉正面照片。")
    
    # 🔬 【第二階段：交給精準病害專家 B 診斷】
    pred_b = model_classifier.predict(img_array)
    idx_b = np.argmax(pred_b[0])
    label_b = CLASS_NAMES_B[idx_b]
    conf_b = float(pred_b[0][idx_b])
    
    print(f"--- [第二階段診斷] 最高類別: {label_b} ({conf_b*100:.2f}%)")
    
    zh_label = CHINESE_LABELS.get(label_b, label_b)
    if label_b == 'Healthy':
        return f"✨ 診斷結果：\n這是一片【{zh_label}】\n(AI 信心度: {conf_b*100:.2f}%)\nAI系統可能出錯，結果僅供參考"
    else:
        return f"🚨 警告：成功通過防呆檢測！\n偵測到馬鈴薯【{zh_label}】({label_b}) 病徵！\n(AI 診斷信心度: {conf_b*100:.2f}%)"



custom_theme = gr.themes.Soft(
    primary_hue="green",     # 主色調：草綠色
    secondary_hue="amber",   # 輔助色：琥珀金
    neutral_hue="slate"      # 背景文字：石板灰
)

with gr.Blocks(theme=custom_theme, title="🥔 馬鈴薯病害 AI 影像診斷系統") as demo:
    
    # 標題與導言區 (HTML 居中排版)
    gr.HTML("""
    <div style='text-align: center; margin-bottom: 20px;'>
        <h1 style='color: #2e7d32; font-size: 2.5em; font-weight: 800; margin-bottom: 5px;'>基於 MobileNetV2 之 馬鈴薯病蟲害辨識系統</h1>
    </div>
    """)
    
    # 核心工作區：左右分欄
    with gr.Row():
        with gr.Column(scale=1):
            input_img = gr.Image(type="pil", label="📸 拍照或上傳葉片影像", height=350)
            with gr.Row():
                clear_btn = gr.Button("🗑️ 清除畫面", variant="secondary")
                submit_btn = gr.Button("🔍 開始 AI 診斷", variant="primary")
                
        with gr.Column(scale=1):
            output_txt = gr.Textbox(
                label="🔬 診斷結果", 
                placeholder="等待 AI 分析中...", 
                lines=10,
                interactive=False
            )
            
    # 建立按鈕與函數的邏輯綁定
    submit_btn.click(fn=predict_potato_pipeline, inputs=input_img, outputs=output_txt)
    clear_btn.click(fn=lambda: (None, ""), inputs=None, outputs=[input_img, output_txt])
    
    # 🌟 頁尾開發團隊區 (完全平鋪在網頁最下方)
    gr.HTML("""
    <div style='margin-top: 40px; border-top: 1px solid #e0e0e0; padding-top: 20px; text-align: center;'>
        <div style='display: inline-block; text-align: left; color: #555; font-size: 0.95em; line-height: 1.8;'>
            🧬 <b>指導教授</b>：林皇辰 教授<br>
            👥 <b>開發團隊</b>：蔡愷宸、江維祥、王晉豐<br>
        </div>
        <p style='font-size: 0.8em; color: #aaa; margin-top: 15px;'>© 2026 Potato Disease Cascade Diagnosis System v4.5. All Rights Reserved.</p>
    </div>
    """)

if __name__ == "__main__":
    demo.launch()