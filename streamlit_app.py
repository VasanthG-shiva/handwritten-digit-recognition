import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image

model = load_model('mnist_model.h5')

st.title('Digit Classifier')
st.write('Upload an image og Digits(0-9)')

#Upload Image
uploaded_file = st.file_uploader("choosed an image...",type=['png','jpg','jpeg'])

if uploaded_file is not None:
    img = Image.open(uploaded_file).convert("L")
    img = img.resize((28,28))

    st.image(img,caption="Uploaded Image",width = 150)

    #proprocess
    img_array = np.array(img)
    img_array = img_array / 255.0
    img_array = img_array.reshape(1,28,28,1)

    #predict
    prediction = model.predict(img_array)
    predicted_digit = np.argmax(prediction)

    st.success(f'Predicted digit;,{predicted_digit}')

