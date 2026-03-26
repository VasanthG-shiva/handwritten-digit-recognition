import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix,classification_report
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Conv2D,MaxPooling2D,Flatten,Dense,Dropout



df = pd.read_csv("train.csv")
print(df.shape)
print(df.columns)

X = df.drop("label",axis=1)
y = df['label']
print(X.shape)

X = X/255.0
X = X.values.reshape(-1,28,28,1)

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)

#show sample image
plt.imshow(X_train[0].reshape(28,28),cmap='gray')
plt.title(f"Label:{y_train.iloc[0]}")
plt.axis('off')
plt.show()

#build model
model = Sequential([
    Conv2D(32,(3,3),activation='relu',
    input_shape = (28,28,1)),
    MaxPooling2D(2,2),

Conv2D(64,(3,3),activation='relu'),
    MaxPooling2D(2,2),

    Flatten(),

    Dense(128,activation='relu'),
    Dropout(0.3),

    Dense(10,activation='softmax')
])

#Compile Model
model.compile(
    optimizer = 'adam',
    loss = "sparse_categorical_crossentropy",
    metrics = ['accuracy']
)

#Train model
history = model.fit(
    X_train,y_train,
    epochs=5,
    validation_data=(X_test,y_test)
)

#Evaluate model
loss,accuracy = model.evaluate(X_test,y_test)
print('Test Accuracy:',accuracy)

#Prediction
y_pred = model.predict(X_test)
y_pred = np.argmax(y_pred,axis=1)

#Confusion matrix
cm = confusion_matrix(y_test,y_pred)
print("Confusion Matrix;\n",cm)

#Classification Report

print("Classification report:\n",classification_report(y_test,y_pred))

#plot accuracy graph
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.title("Model accuracy")
plt.xlabel('epoch')
plt.ylabel("accuray")
plt.legend(["Train","Validation"])
plt.show()

model.save("mnist_model.h5")
