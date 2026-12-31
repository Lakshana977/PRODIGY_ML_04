# Task-04: Hand Gesture Recognition

Classifies 10 hand gestures using HOG features and a linear Support Vector Machine.

## Dataset
3,000 preprocessed 64 x 64 grayscale images from [LeapGestRecog](https://www.kaggle.com/gti-upm/leapgestrecog), taken from [DarenAnanta/hand-gesture-cnn](https://github.com/DarenAnanta/hand-gesture-cnn).

Download `models/X_test.npy` and `models/y_test.npy` from that repository into the project folder.

## How to run
```bash
pip install -r requirements.txt
python gesture_recognition.py
```

## Method
1. Load the images and labels.
2. Extract HOG features.
3. Split the data 80/20, keeping the gestures balanced.
4. Train a linear SVM and evaluate it.

## Results
Accuracy on 600 test images: **99.2%**

![Confusion matrix](confusion_matrix.png)

![Sample predictions](sample_predictions.png)

## Limitations
- The split is random, so very similar frames from the same person can appear in both training and test sets. Accuracy on a new person would likely be lower.
- Only still images are classified. There is no live video or gesture control demo.
