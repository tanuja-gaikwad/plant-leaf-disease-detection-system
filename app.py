from flask import Flask, redirect, url_for, request, render_template
import numpy as np
import tensorflow as tf
from tensorflow import keras
from keras import preprocessing
from keras.utils import img_to_array
import os
from werkzeug.utils import secure_filename
from PIL import Image
app = Flask(__name__)
model =tf.keras.models.load_model('Allplant_disease_20ephocs.h5',compile=False)
print('Model loaded. Check http://127.0.0.1:5000/')


def model_predict(image, model):
 test_image = image.resize((200,200))
 test_image = img_to_array(test_image)
 test_image = test_image / 255.0
 test_image = np.expand_dims(test_image, axis=0)
 result=model.predict(test_image)
 result=np.argmax(result)
 #Pred=cat[result]
 return result

@app.route("/",methods=['GET'])
def hello_world():
    return render_template("index.html")



@app.route("/predict",methods=['GET','POST'])
def upload():
    if request.method == 'POST':
        # Get the file from post request
        f = request.files['file']

        # Save the file to ./uploads
        basepath = os.path.dirname(__file__)
        file_path = os.path.join(
            basepath, 'uploads', secure_filename(f.filename))
        f.save(file_path)

        # Make prediction
        img=Image.open(file_path)
        file_path=img.convert('RGB')
        preds = model_predict(file_path, model)
        

        # x = x.reshape([64, 64]);
        cat= ['Apple_scab',
 'Apple_Black_rot',
 'Cendar_apple_rust',
 'Apple_healthy',
 'Blueberry_healthy',
 'Cherry : Powdery Mildew',
 'Cherry : Healthy',
 'Corn : Cercospora Leaf Spot | Gray Leaf Spot',
 'Corn : Common Rust',
 'Corn : Northern Leaf Blight',
 'Corn : Healthy',
 'Grape : Black Rot',
 'Grape : Esca | Black Measles',
 'Grape : Leaf Blight | Isariopsis Leaf Spot',
 'Grape : Healthy',
 'Orange : Haunglongbing | Citrus Greening',
 'Peach : Bacterial Spot',
 'Peach : Healthy',
 'Pepper bell : Bacterial Spot',
 'Pepper bell : Healthy', 
 'Potato : Early Blight', 
 'Potato : Late Blight', 
 'Potato : Healthy', 
 'Raspberry : Healthy', 
 'Soybean : Healthy', 
 'Squash : Powdery Mildew', 
 'Strawberry : Leaf Scorch', 
 'Strawberry : Healthy',
 'Tomato : Bacterial Spot',
 'Tomato : Early Blight',
 'Tomato : Late Blight',
 'Tomato : Leaf Mold',
 'Tomato : Septoria Leaf Spot',
 'Tomato : Spider Mites | Two-Spotted Spider Mite',
 'Tomato : Target Spot',
 'Tomato : Yellow Leaf Curl Virus',
 'Tomato : Mosaic Virus',
 'Tomato : Healthy'
 ]
        print(cat[preds])
        print('Prediction:', cat[preds])
        result=cat[preds]
        return result
    return None
if __name__=="__main__":
    app.run(debug=True)