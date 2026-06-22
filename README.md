# 基於 MobileNetV2 之馬鈴薯葉病蟲害辨識

本專題使用 TensorFlow/Keras 建立馬鈴薯葉片病蟲害辨識模型，並透過 Gradio 建立 Web App 互動介面，讓使用者可以上傳葉片影像並取得 AI 診斷結果。

## 使用技術

- Python
- TensorFlow / Keras
- MobileNetV2
- Gradio
- NumPy
- Pillow

## 系統功能

1. 上傳或拍攝葉片影像
2. 第一階段判斷是否為馬鈴薯葉片
3. 第二階段辨識馬鈴薯病蟲害類別
4. 顯示中文診斷結果與 AI 信心度

## 執行方式

```bash
pip install -r requirements.txt
python app.py
