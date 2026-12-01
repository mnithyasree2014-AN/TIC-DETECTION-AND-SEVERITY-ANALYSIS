# Camera-Based Tic Detection and Severity Analysis System

## About the Project
The Camera-Based Tic Detection and Severity Analysis System is a web-based application designed to monitor and analyze tic movements using a webcam. It detects facial movements such as eye blinking, eyebrow movements, mouth movements, head jerks, and head shaking.

The system analyzes the detected movements and calculates a Tic Activity Score to classify the severity into Low, Moderate, and High levels.

This project is designed for monitoring purposes and is not a medical diagnostic tool.

## Features
- Patient Login
- Webcam-Based Screening
- Facial Movement Detection
- Eye Blink Detection
- Eyebrow Movement Detection
- Mouth Movement Detection
- Head Jerks and Head Shaking Detection
- Tic Activity Score Calculation
- Severity Classification
- Screening Dashboard
- Recommendations

## Technologies Used
- Python
- Flask
- OpenCV
- HTML
- CSS
- JavaScript
- SQLite
- Machine Learning

## Project Workflow
1. Patient logs into the system.
2. Screening session is started.
3. Webcam captures video.
4. Facial movements are detected.
5. Tic movements are analyzed.
6. Tic Activity Score is calculated.
7. Severity is classified into Low, Moderate, or High.
8. Results are displayed on the dashboard.

## Severity Levels
- **Low:** Low tic activity detected.
- **Moderate:** Moderate tic activity detected.
- **High:** High tic activity detected.

## Project Structure
```text
Tic-Detection-System/
├── backend.py
├── frontend.html
├── train_ann.py
├── deploy.prototxt
├── res10_300x300_ssd_iter_140000.caffemodel
└── README.md
```

## Installation and Execution

### Clone the Repository
```bash
git clone https://github.com/mnithyasree2014-AN/TIC-DETECTION-AND-SEVERITY-ANALYSIS.git
```

### Navigate to the Project Folder
```bash
cd TIC-DETECTION-AND-SEVERITY-ANALYSIS
```

### Create Virtual Environment
```bash
python -m venv venv
```

### Activate Virtual Environment
```bash
venv\Scripts\activate
```

### Install Dependencies
```bash
pip install flask flask-cors opencv-python numpy tensorflow
```

### Run the Application
```bash
python backend.py
```

### Open in Browser
```text
http://127.0.0.1:5000
```

## Future Enhancements
- Improved tic detection accuracy
- Screening history
- Patient progress tracking
- Enhanced dashboard visualization
- Advanced machine learning models

## Disclaimer
This application is developed for educational and monitoring purposes only. It is not a medical diagnostic tool and should not replace professional medical advice.

## Author
**Nithya Sree M**

GitHub: [mnithyasree2014-AN](https://github.com/mnithyasree2014-AN)
