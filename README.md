# EmoSphere: Multimodal Emotion & Stress Detection System

EmoSphere is a real-time multimodal emotion and physiological stress detection platform designed for embedded execution on the **Raspberry Pi 5**. 

By fusing visual expression analysis with real-time biometric telemetry, EmoSphere overcomes traditional limitations like facial masking and ambient lighting variations.

---

🌟 Architecture & Key Features

 **Visual Facial Emotion Recognition (FER):**
  * Powered by Raspberry Pi Camera Module 3 (`Picamera2`), OpenCV face detection, and a quantized TensorFlow Lite (`emotions.tflite`) model.
  * Classifies 7 discrete facial expressions: *Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral*.

 **Biometric Telemetry Engine:**
  * Body Temperature: LM35D analog sensor sampled via ADS1115 ADC with trimmed mean noise filtering.
  * Skin Conductance (GSR): Detects galvanic skin response changes caused by sympathetic nervous system activation.
  * Cardiac Rhythm: PPG heart rate signal acquisition using MAX30102 via I2C interface.
  * Consensus Engine: Rule-based 2/3 majority vote evaluating physiological stress state.

---

 📂 Project Structure


EmoSphere/
│
├── main.py                     # Unified multimodal execution script
├── camera_emotion.py           # Standalone visual FER script
├── biometric_stress.py         # Standalone biometric diagnostic script
├── max30102.py                 # Sensor driver
├── hrcalc.py                   # PPG algorithm
├── haarcascade_frontalface_default.xml
├── emotions.tflite             # Model file
├── requirements.txt            # Dependencies
└── README.md                   # Documentation