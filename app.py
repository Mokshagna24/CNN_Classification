from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import tensorflow as tf
from PIL import Image
import numpy as np
import io

app = Flask(__name__)
CORS(app)

# Load Model
model = tf.keras.models.load_model('model.h5')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        file = request.files['file']
        
        # 1. Load and resize to 100x100 (exactly what your model expects)
        img = Image.open(io.BytesIO(file.read())).convert('RGB').resize((100, 100))
        
        # 2. Convert to numpy array and normalize pixels to 0-1 range
        img_array = np.array(img) / 255.0
        
        # 3. CRITICAL FIX: Add a batch dimension to create a 4D shape: (1, 100, 100, 3)
        # We do NOT use .flatten() here because it breaks the AI's "vision"
        img_array = np.expand_dims(img_array, axis=0) 

        # 4. Perform the prediction
        prediction = model.predict(img_array)
        score = float(prediction[0][0])

        # 5. Threshold Logic: Filters out non-animals (Samurai/Cars)
        lower_bound = 0.2
        upper_bound = 0.8
        
        if lower_bound < score < upper_bound:
            return jsonify({
                'label': "Unknown",
                'message': "I can't classify this. It doesn't look like a cat or a dog."
            })

        # 6. Map the score to a label (assuming 1.0 is Dog and 0.0 is Cat)
        if score >= upper_bound:
            label = "Dog"
            prob = f"{score * 100:.2f}%"
        else:
            label = "Cat"
            prob = f"{(1 - score) * 100:.2f}%"

        return jsonify({'label': label, 'probability': prob})

    except Exception as e:
        print(f"Error during prediction: {e}")
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)