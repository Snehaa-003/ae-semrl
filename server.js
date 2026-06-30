from flask import Flask, request, jsonify
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense
from mlxtend.frequent_patterns import apriori, association_rules

app = Flask(__name__)

# ================= AUTOENCODER =================
def build_autoencoder(input_dim):
    input_layer = Input(shape=(input_dim,))
    encoded = Dense(16, activation='relu')(input_layer)
    encoded = Dense(8, activation='relu')(encoded)

    decoded = Dense(16, activation='relu')(encoded)
    decoded = Dense(input_dim, activation='sigmoid')(decoded)

    autoencoder = Model(input_layer, decoded)
    autoencoder.compile(optimizer='adam', loss='mse')

    encoder = Model(input_layer, encoded)

    return autoencoder, encoder

# ================= PREPROCESS =================
def preprocess(df):
    df = df.copy()

    # Handle string columns
    encoders = {}
    for col in df.columns:
        if df[col].dtype == 'object':
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le

    # Normalize
    scaler = MinMaxScaler()
    df_scaled = scaler.fit_transform(df)

    return df_scaled, df.columns

# ================= RULE GENERATION =================
def generate_rules(df):

    # Convert to transaction format
    transactions = []
    for _, row in df.iterrows():
        items = []
        for col in df.columns:
            val = row[col]
            if val > 0:
                items.append(f"{col}")
        transactions.append(items)

    # One-hot encoding
    all_items = list(set(item for t in transactions for item in t))

    encoded = []
    for t in transactions:
        row = {item: (item in t) for item in all_items}
        encoded.append(row)

    df_encoded = pd.DataFrame(encoded)

    # Apriori
    frequent = apriori(df_encoded, min_support=0.1, use_colnames=True)

    rules = association_rules(frequent, metric="confidence", min_threshold=0.6)

    results = []

    for _, r in rules.iterrows():
        if len(r['antecedents']) >= 2 and len(r['consequents']) == 1:

            A = list(r['antecedents'])
            C = list(r['consequents'])[0]

            rule = f"{' + '.join(A)} → {C}"

            results.append({
                "rule": rule,
                "support": round(r['support'], 2),
                "confidence": round(r['confidence'], 2),
                "lift": round(r['lift'], 2)
            })

    return results


# ================= API =================
@app.route("/upload", methods=["POST"])
def upload():

    file = request.files['file']
    df = pd.read_csv(file)

    # preprocess
    data_scaled, cols = preprocess(df)

    # autoencoder
    autoencoder, encoder = build_autoencoder(data_scaled.shape[1])
    autoencoder.fit(data_scaled, data_scaled, epochs=10, batch_size=32, verbose=0)

    encoded_data = encoder.predict(data_scaled)

    encoded_df = pd.DataFrame(encoded_data)

    # RULES
    rules = generate_rules(encoded_df)

    if len(rules) == 0:
        return jsonify({"results": [{"rule": "No strong rules found"}]})

    return jsonify({"results": rules})


if __name__ == "__main__":
    app.run(port=5000, debug=True)