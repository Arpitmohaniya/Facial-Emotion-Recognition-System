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
1️⃣ Clone the Repository
git clone https://github.com/Arpitmohaniya/Facial-Emotion-Recognition-System.git
cd Facial-Emotion-Recognition-System

2️⃣ Create & Activate Virtual Environment
python3 -m venv venv
source venv/bin/activate

3️⃣ Install Dependencies
pip install -r requirements.txt

🧠 Training the Model

Run the training script:

python3 train_model.py


This will:

Train the model

Save weights to models/model.h5

Save label map to models/label_map.json

🖼️ Predict Emotion from Image
python3 predict_image.py --image path_to_image.jpg


Output:

Predicted Emotion: Happy

🎥 Real-Time Webcam Detection
python3 detect_emotion.py


A live window opens with emotion predictions on your face.

⚡ Optimizations Included

MobileNetV2-based fast training

Data augmentation

Batch normalization

Dropout regularization

Efficient gray → RGB conversion

Reduced epochs for faster training

🧪 Results

(Update these after training your model)

Metric	Value
Training Accuracy	82%
Validation Accuracy	77%
Loss	0.65
💡 Future Improvements

Add GUI (Tkinter / PyQt / Streamlit)

Deploy using Flask/FastAPI

Add age & gender detection

Optimize model with ONNX / TensorRT

🤝 Contributing

Pull requests are welcome!
If you want to add improvements, feel free to contribute.

📜 License

This project is licensed under the MIT License.

⭐ If you like this project, please star the repository!

Your support motivates more open-source contributions 😊