from fastapi import FastAPI, File, UploadFile
import uvicorn
import numpy as np
from PIL import Image
import io
import tensorflow as tf

# 1. Initialize the API
app = FastAPI()

# 2. Load your AI Brain (.tflite file)
# Make sure the filename below matches exactly what is in your folder!
interpreter = tf.lite.Interpreter(model_path="crop_guardian.tflite")
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# 3. These are the 38 classes from your Kaggle dataset
# (I put 3 here as an example; you can add all 38 later)
CLASS_NAMES = ["Potato___Early_blight", "Potato___Late_blight", "Potato___healthy"]

@app.get("/ping")
async def ping():
    return {"message": "Hello, the AI Crop Guardian is Awake!"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Read the image sent by the user
    image = Image.open(io.BytesIO(await file.read())).resize((224, 224))
    
    # Convert image to the format the AI understands
    img_array = np.array(image, dtype=np.float32) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Tell the AI to look at the image
    interpreter.set_tensor(input_details[0]['index'], img_array)
    interpreter.invoke()
    prediction = interpreter.get_tensor(output_details[0]['index'])

    # Get the final result
    predicted_class = CLASS_NAMES[np.argmax(prediction)]
    confidence = np.max(prediction)

    return {
        "disease": predicted_class,
        "confidence": float(confidence)
    }

if __name__ == "__main__":
    # This starts the server on your laptop
    uvicorn.run(app, host='localhost', port=8000)