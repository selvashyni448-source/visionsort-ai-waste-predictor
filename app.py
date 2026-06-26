from flask import Flask, render_template, request
import os
from predict import predict_waste

app = Flask(__name__)

UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Store history
history = []

@app.route('/', methods=['GET', 'POST'])
def home():

    prediction = None
    confidence = None
    image_path = None
    tip = None

    if request.method == 'POST':

        file = request.files['file']

        if file:

            filepath = os.path.join(
                app.config['UPLOAD_FOLDER'],
                file.filename
            )

            file.save(filepath)

            prediction, confidence, tip = predict_waste(filepath)

            image_path = filepath

            # Save history
            history.append({
                'filename': file.filename,
                'prediction': prediction,
                'confidence': confidence
            })

    return render_template(
        'index.html',
        prediction=prediction,
        confidence=confidence,
        image_path=image_path,
        tip=tip,
        history=history
    )

if __name__ == '__main__':
    app.run(debug=True)