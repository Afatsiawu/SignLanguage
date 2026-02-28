# Real-Time Hand Gesture Recognition (ASL)

A computer vision project that recognizes **American Sign Language (ASL)** hand gestures in real time using a deep learning CNN model and a webcam feed.

---

## Project Results
- **Model Accuracy**: 94.9% on the Sign Language MNIST test set
- **Dataset**: 27,455 training images / 7,172 test images (24 ASL classes)
- **Framework**: TensorFlow 2.20 / OpenCV 4.13

---

## Project Structure
```
aiproject/
├── data/                   # Sign Language MNIST CSV files
├── models/                 # Trained model (.keras) + training chart
├── notebooks/              # Jupyter notebook for data exploration
├── src/
│   ├── predict_realtime.py # ⭐ Main app — live ASL recognition
│   ├── train.py            # Model training script
│   ├── model.py            # CNN architecture definition
│   ├── preprocess.py       # Data loading and preprocessing
│   └── real_time_processing.py  # OpenCV pipeline (Week 3)
├── asl_env/                # Python virtual environment
└── requirements.txt        # All dependencies
```

---

## How to Run

### 1. Activate the virtual environment
```bash
.\asl_env\Scripts\activate
```

### 2. Run the live ASL recognizer
```bash
python src/predict_realtime.py
```

**Controls:**
- Place your **hand inside the green box** on screen
- The predicted ASL letter and confidence score will appear below the box
- Press **`q`** to quit

### 3. Retrain the model (optional)
```bash
python src/train.py
```

---

## Window Guide
| Window | Description |
|---|---|
| **ASL Recognition** | Main webcam feed with the green ROI box and predicted letter overlay |
| **Processed Hand (Model View)** | Black & white thresholded image that the AI actually sees |

---

## ASL Letter Map
The model recognizes 24 letters (J and Z are excluded as they require motion gestures):

`A B C D E F G H I K L M N O P Q R S T U V W X Y`

---

## Dependencies
Install all dependencies with:
```bash
pip install -r requirements.txt
```