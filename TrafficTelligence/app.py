from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

# Load model and encoder
with open('model.pkl', 'rb') as f:
    data = pickle.load(f)
    model = data['model']
    le_weather = data['le_weather']

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        # Collect and preprocess input data
        holiday = int(request.form['holiday'])
        temp = float(request.form['temp'])
        rain = float(request.form['rain'])
        snow = float(request.form['snow'])
        weather = request.form['weather']
        hour = int(request.form['time'].split(':')[0])

        weather_enc = le_weather.transform([weather])[0]

        X = np.array([[holiday, temp, rain, snow, weather_enc, hour]])
        prediction = model.predict(X)[0]

        return render_template('result.html', prediction=int(prediction))
    return render_template('index.html')

if __name__ == '__main__':
    app.run(debug=True)
