import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

# Load model saved on Day 1
model = tf.keras.models.load_model("digit_model.h5")

# Load MNIST test set
(_, _), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# Normalize and reshape
x_test_norm = x_test / 255.0
x_test_norm = x_test_norm.reshape(-1,28,28,1)

# Pick an image to test
index = 25  # change index to test other digits
image = x_test_norm[index]
label = y_test[index]

# Predict
prediction = model.predict(image.reshape(1,28,28,1))
pred_digit = np.argmax(prediction)
confidence = np.max(prediction)

# Show results
print(f"True Label: {label}")
print(f"Predicted Digit: {pred_digit}")
print(f"Confidence: {confidence*100:.2f}%")

# Plot the image
plt.imshow(x_test[index], cmap='gray')
plt.title(f"Predicted: {pred_digit}")
plt.show()
