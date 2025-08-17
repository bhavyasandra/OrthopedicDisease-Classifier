from flask import Flask, render_template, request, send_file
import joblib
import pandas as pd
from fpdf import FPDF
import os

app = Flask(__name__)

# Load label encoder and feature names
label_encoder = joblib.load("models/label_encoder.pkl")
feature_names = joblib.load("models/feature_names.pkl")
reports = joblib.load("models/classification_reports.pkl")

@app.route('/')
def home():
    model_names = list(reports.keys())
    return render_template("index.html", feature_names=feature_names, model_names=model_names)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        model_choice = request.form['model']
        model_path = f"models/{model_choice.lower().replace(' ', '_')}_model.pkl"
        model = joblib.load(model_path)

        # Collect feature inputs
        features = []
        for i in range(len(feature_names)):
            features.append(float(request.form[f'feature{i}']))

        prediction = model.predict([features])[0]
        predicted_class = label_encoder.inverse_transform([prediction])[0]

        # Get classification report and accuracy
        report = reports.get(model_choice)
        accuracy = report.get('accuracy', 0) * 100  # Convert to %
        pdf_path = None

        # Generate PDF if checkbox is ticked
        if 'generate_pdf' in request.form:
            pdf = FPDF()
            pdf.add_page()
            pdf.set_font("Arial", size=14)
            pdf.cell(200, 10, txt="Orthopedic Disease Classification Result", ln=True, align='C')
            pdf.ln(10)
            pdf.cell(200, 10, txt=f"Model Used: {model_choice}", ln=True)
            pdf.cell(200, 10, txt=f"Prediction: {predicted_class}", ln=True)
            pdf.cell(200, 10, txt=f"Accuracy: {accuracy:.2f}%", ln=True)
            pdf.ln(10)
            pdf.set_font("Arial", size=12)
            pdf.cell(200, 10, txt="Classification Report:", ln=True)
            for key, val in report.items():
                if isinstance(val, dict):
                    pdf.cell(200, 10, txt=f"{key}: {val}", ln=True)
            pdf_path = "result.pdf"
            pdf.output(pdf_path)

        return render_template("result.html",
                               prediction_text=f"Predicted Class: {predicted_class}",
                               report=report,
                               accuracy=accuracy,
                               model=model_choice,
                               features=features,
                               feature_names=feature_names,
                               pdf_generated=pdf_path is not None)

    except Exception as e:
        return render_template("result.html", prediction_text=f"Error: {e}", report={}, accuracy=0)

@app.route('/download_pdf')
def download_pdf():
    return send_file("result.pdf", as_attachment=True)

if __name__ == "__main__":
    app.run(debug=True)
