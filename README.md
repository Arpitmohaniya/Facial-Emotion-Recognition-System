🎭 Facial Emotion Recognition System

A deep-learning based system that detects human emotions from facial images using Convolutional Neural Networks (CNN) and MobileNetV2.
This project supports 7 emotions:

😡 Angry

🤢 Disgust

😨 Fear

😀 Happy

😐 Neutral

😢 Sad

😮 Surprise

🚀 Features

Train a CNN or MobileNetV2 model on grayscale images

Real-time emotion detection using webcam

Predict emotion from a single input image

Organized dataset pipeline (train + val)

Model saved as model.h5 and labels as label_map.json

Fast training optimization (MobileNetV2)

📂 Project Structure
Facial-Emotion-Recognition-System
│
├── dataset/
│   ├── train/
│   │    ├── angry/
│   │    ├── disgust/
│   │    ├── fear/
│   │    ├── happy/
│   │    ├── neutral/
│   │    ├── sad/
│   │    └── surprise/
│   └── val/
│        ├── angry/
│        ├── disgust/
│        ├── fear/
│        ├── happy/
│        ├── neutral/
│        ├── sad/
│        └── surprise/
│
├── models/
│   ├── model.h5
│   └── label_map.json
│
├── train_model.py
├── detect_emotion.py
├── predict_image.py
└── README.md

🛠️ Installation
1️⃣ Clone the repository
git clone https://github.com/yourusername/Facial-Emotion-Recognition-System.git
cd Facial-Emotion-Recognition-System

2️⃣ Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

3️⃣ Install dependencies
pip install -r requirements.txt

🧠 Training the Model

Run:

python3 train_model.py


Training output includes:

Training accuracy

Validation accuracy

Saved model → models/model.h5

Saved emotion labels → models/label_map.json

🖼️ Predict Emotion from an Image
python3 predict_image.py --image path_to_image.jpg


Output:

Predicted Emotion: Happy

🎥 Real-Time Webcam Detection
python3 detect_emotion.py


A window opens showing live video + predicted emotion on your face.

⚡ Optimizations Included

MobileNetV2 for faster training

Data augmentation

Batch normalization

Dropout layers

Efficient grayscale → RGB conversion

Adjustable epochs and batch sizes

📦 Dataset

This project works with any dataset structured as:

dataset/train/<emotion_name>/*.jpg  
dataset/val/<emotion_name>/*.jpg


Common recommended datasets:

FER2013

Custom grayscale datasets

🧪 Results

(Example — update with your accuracy after training)

Metric	Score
Training Accuracy	82%
Validation Accuracy	77%
Loss	0.65
💡 Future Enhancements

Add GUI interface

Deploy using Flask or FastAPI

Add age/gender recognition

Use TensorRT or ONNX for faster inference

🤝 Contributing

Pull requests are welcome!
If you're improving model accuracy or adding new features, feel free to contribute.

📜 License

This project is licensed under the MIT License.
You are free to use it in academic projects and research.

⭐ Don’t forget to star the repo if you find it helpful!

Your support motivates future improvements 😊