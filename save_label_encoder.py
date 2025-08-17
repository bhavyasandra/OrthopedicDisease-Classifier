# save_label_encoder.py

import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder

# Load your dataset (update path if needed)
df = pd.read_csv("column_2C_weka.csv")

# Fit label encoder on the class column
label_encoder = LabelEncoder()
df['class'] = label_encoder.fit_transform(df['class'])

# Save the encoder
joblib.dump(label_encoder, "models/label_encoder.pkl")

print("Label encoder saved as models/label_encoder.pkl")
