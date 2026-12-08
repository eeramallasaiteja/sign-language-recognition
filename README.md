# AI-Powered Sign Language Recognition (ASL and ISL)

MSc Computer Science dissertation, University of Greenwich (2026).

Recognises static hand gestures from American Sign Language (ASL) and Indian Sign Language (ISL) images using deep learning, to support accessible communication tools.

## What it does
- Combines two Kaggle datasets (ASL alphabet, 87,000+ images, and ISL alphabets and digits) into one pipeline
- Trains and compares two models: a custom CNN built from scratch and MobileNetV2 transfer learning
- Includes a Flask web interface to test predictions on new images

## Results (hold-out test set, 15% of data)
| Model | Test accuracy | Inference time per image |
| --- | --- | --- |
| Custom CNN | 95.74% | about 25 ms |
| MobileNetV2 | 93.28% | about 60 ms |

The lightweight custom CNN outperformed the pre-trained model on 64x64 inputs and ran 2.3x faster.

## Method
- Framework: CRISP-DM
- Preprocessing: resize to 64x64, normalise, augment (rotation, zoom, shifts)
- Split: stratified 70% train, 15% validation, 15% test
- Evaluation: accuracy, precision, recall, F1-score, confusion matrices

## Tech stack
Python, TensorFlow/Keras, OpenCV, Pandas, Matplotlib, Flask, Google Colab

## Data
- ASL: Kaggle `grassknoted/asl-alphabet`
- ISL: Kaggle `prathumarikeri/indian-sign-language-isl`

## Author
Sai Teja Goud Eeramalla
