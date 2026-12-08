# AI-Powered Sign Language Recognition (ASL and ISL)

MSc Computer Science dissertation project, University of Greenwich (2026).

Recognises static hand gestures from American Sign Language (ASL) and Indian Sign Language (ISL) images using deep learning.

## What it does
- Combines two Kaggle datasets into one pipeline: 64 classes and 48,545 images in total (ASL: up to 200 images per class; ISL alphabets and digits)
- Trains and compares two models: a custom CNN built from scratch and MobileNetV2 transfer learning
- Includes a Flask web app to upload an image and get a prediction from either model

## Results (hold-out test set, 15% of data)
| Model | Test accuracy |
| --- | --- |
| Custom CNN | about 95% |
| MobileNetV2 (frozen base) | about 94% |

## Method
- Images resized to 64x64, pixel values scaled to 0-1
- Augmentation: rotation, shifts, zoom
- Stratified split: 70% train, 15% validation, 15% test
- Trained for up to 5 epochs with early stopping on Google Colab (GPU)

## Tech stack
Python, TensorFlow/Keras, OpenCV, Pandas, scikit-learn, Matplotlib, Flask

## Data
- ASL: Kaggle `grassknoted/asl-alphabet`
- ISL: Kaggle `prathumarikeri/indian-sign-language-isl`

## Files
- `asl_isl_sign_language.ipynb`: data pipeline, training and evaluation
- `app.py`: Flask app
- `class_labels.json`: class index to label mapping
- `SignLanguage_CNN_Model.keras`, `SignLanguage_MobileNet_Model.keras`: trained models

## Author
Sai Teja Goud Eeramalla

