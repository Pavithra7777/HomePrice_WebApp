from flask import Flask, render_template, request
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

app = Flask(__name__)

# -----------------------------
# Step 1: Load Dataset and Train Model
# -----------------------------
df = pd.read_csv('house_data.csv')

# Select numeric features for prediction
feature_cols = ['bedrooms','bathrooms','sqft_living','sqft_lot','floors',
                'waterfront','view','condition','sqft_above','sqft_basement',
                'yr_built','yr_renovated']

X = df[feature_cols]
y = df['price']

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train linear regression model
model = LinearRegression()
model.fit(X_scaled, y)

# -----------------------------
# Step 2: Routes
# -----------------------------
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get input values from form
        inputs = []
        for col in feature_cols:
            value = float(request.form[col])
            inputs.append(value)

        # Convert to dataframe
        input_df = pd.DataFrame([inputs], columns=feature_cols)

        # Scale input
        input_scaled = scaler.transform(input_df)

        # Predict house price
        prediction = model.predict(input_scaled)[0]

        return render_template('index.html', prediction=round(prediction, 2))
    except Exception as e:
        return f"Error: {e}"

# -----------------------------
# Step 3:
if __name__ == '__main__':
    app.run(debug=True)
