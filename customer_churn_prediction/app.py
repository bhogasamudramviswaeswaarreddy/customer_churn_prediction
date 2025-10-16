from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

model = pickle.load(open('artifacts/model.pkl', 'rb'))
scaler = pickle.load(open('artifacts/scaler.pkl', 'rb'))

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    features = [float(x) for x in request.form.values()]
    data = np.array(features).reshape(1, -1)
    scaled = scaler.transform(data)
    prediction = model.predict(scaled)
    return render_template('result.html', prediction=prediction[0])

if __name__ == '__main__':
    app.run(debug=True)
