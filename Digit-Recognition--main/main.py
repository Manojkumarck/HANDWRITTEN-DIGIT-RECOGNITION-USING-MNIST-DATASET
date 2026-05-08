
import pandas as pd
import tensorflow as tf
import numpy as np
import cv2 as cv  
import matplotlib.pyplot as plt
from tensorflow.keras.metrics import SparseCategoricalAccuracy


mnist = tf.keras.datasets.mnist

(x_train, y_train),(x_test,y_test)=mnist.load_data()# split the data in training set as tuple

x_train = tf.keras.utils.normalize(x_train , axis = 1)
x_test = tf.keras.utils.normalize(x_test , axis = 1)

model= tf.keras.models.Sequential()
model.add(tf.keras.layers.Flatten(input_shape=(28,28)))
model.add(tf.keras.layers.Dense(units=128,activation=tf.nn.relu))
model.add(tf.keras.layers.Dense(units=128,activation=tf.nn.relu))
model.add(tf.keras.layers.Dense(units=10,activation=tf.nn.softmax))
model.compile(optimizer='adam' , loss='sparse_categorical_crossentropy',metrics=['accuracy'])
model.fit(x_train,y_train, epochs=3)#As the number of epochs increases beyond 11,chance of overfitting of the model on training data

loss , accuracy  =model.evaluate(x_test,y_test)
print(accuracy)
print(loss)



for x in range(4,5):

    # Read image in grayscale
    img = cv.imread(f'{x}.png', cv.IMREAD_GRAYSCALE)

    # Resize FIRST
    img = cv.resize(img, (28, 28))

    # Invert colors
    img = np.invert(img)

    # Normalize (same as training)
    img = img / 255.0

    # Reshape for model
    img = img.reshape(1, 28, 28)

    # Predict
    prediction = model.predict(img)

    print("----------------")
    print("The predicted value is:", np.argmax(prediction))
    print("----------------")

    plt.imshow(img[0], cmap='gray')
    plt.show()

'''# Predict on test data
y_pred = model.predict(x_test)

# Convert probabilities to class labels
y_pred_classes = np.argmax(y_pred, axis=1)
plt.figure(figsize=(12, 6))

for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(x_test[i], cmap='gray')
    plt.title(f"A:{y_test[i]}  P:{y_pred_classes[i]}")
    plt.axis('off')

plt.suptitle("Actual vs Predicted Digits")
plt.show()
'''
