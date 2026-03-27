# 🤖 Deepfake Detector

A deep learning web app that detects whether a video is **real or fake** using a hybrid CNN + LSTM model.

## 🧠 Model Architecture
- **CNN Backbone**: ResNet50 (feature extraction)
- **LSTM**: Temporal sequence modeling across video frames
- **Dataset**: Celeb-DF-v2

## 📊 Results
| Metric | Score |
|--------|-------|
| Validation Accuracy | ~73% |
| AUC-ROC | 0.60 |

## 🚀 How to Run
```bash
pip install -r requirements.txt
python app.py
```
Then open `http://localhost:5000` in your browser.

## ⬇️ Download Model
Download `hybrid_model.h5` from [Google Drive](https://drive.google.com/file/d/1ky4JiPVz6HAksDkvclqmg5YsHoq34sNO/view?usp=sharing) and place it in the root folder.

## 🛠 Built With
Flask · TensorFlow · OpenCV · ResNet50
