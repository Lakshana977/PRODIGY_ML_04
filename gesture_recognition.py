# Task 04: Hand gesture recognition (HOG features + SVM)
# Data: 3,000 preprocessed LeapGestRecog images (64x64, grayscale), taken from
# models/X_test.npy and models/y_test.npy in
# https://github.com/DarenAnanta/hand-gesture-cnn
import numpy as np
import matplotlib.pyplot as plt
from skimage.feature import hog
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay

names = np.array(["palm", "l", "fist", "fist_moved", "thumb",
                  "index", "ok", "palm_moved", "c", "down"])
images = np.load("X_test.npy")[..., 0]
y = names[np.load("y_test.npy")]

X = np.array([hog(img, orientations=9, pixels_per_cell=(8, 8),
                  cells_per_block=(2, 2)) for img in images])

X_train, X_test, y_train, y_test, _, img_test = train_test_split(
    X, y, images, test_size=0.2, stratify=y, random_state=42)

pred = LinearSVC(C=1.0).fit(X_train, y_train).predict(X_test)

print("Images:", len(images))
print(f"Accuracy: {accuracy_score(y_test, pred):.1%}")
print(classification_report(y_test, pred))

fig, ax = plt.subplots(figsize=(9, 8))
ConfusionMatrixDisplay.from_predictions(y_test, pred, ax=ax, xticks_rotation=45)
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
plt.show()

chosen = np.random.default_rng(42).choice(len(pred), 8, replace=False)
fig, axes = plt.subplots(2, 4, figsize=(10, 6))
for ax, i in zip(axes.flat, chosen):
    ax.imshow(img_test[i], cmap="gray")
    ax.set_title(f"Predicted: {pred[i]}\nActual: {y_test[i]}")
    ax.axis("off")
plt.tight_layout()
plt.savefig("sample_predictions.png", dpi=100)
plt.show()
