# app_lstm_episode_v2.py
import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Masking
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix,
    mean_absolute_error, mean_squared_error, r2_score
)
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt
import seaborn as sns

st.title("LSTM klasifikácia / regresia s epizódami")

# --- Upload CSV ---
uploaded_file = st.file_uploader("Vyber CSV súbor", type="csv")
if uploaded_file:
    if 'df' not in st.session_state:
        st.session_state.df = pd.read_csv(uploaded_file)
    df = st.session_state.df
    st.write("Dataset načítaný")
    st.dataframe(df.head())

    # --- Úpravy datasetu ---
    st.subheader("Úpravy datasetu")
    cols_with_brackets = st.multiselect("Konvertuj stĺpce [x] -> x", df.columns)
    nan_value = st.number_input("Hodnota pre NaN", value=0.0)
    apply_changes = st.button("Urob úpravy")

    if apply_changes:
        for col in cols_with_brackets:
            df[col] = df[col].apply(
                lambda x: float(str(x).replace("[","").replace("]",""))
                if isinstance(x,str) and '[' in x else x
            )
        df.fillna(nan_value, inplace=True)
        st.session_state.df = df
        st.success("Úpravy hotové")
        st.dataframe(df.head())

    # --- Nastavenia ---
    st.subheader("Nastavenia modelu")
    
    # Pridaná voľba manuálneho zadania atribútu
    search_method = st.radio("Spôsob výberu cieľového atribútu:", ["Zo zoznamu", "Manuálne napísať"])
    
    if search_method == "Zo zoznamu":
        target_column = st.selectbox("Cieľový atribút", df.columns)
    else:
        manual_col = st.text_input("Napíš presný názov stĺpca:")
        if manual_col:
            if manual_col in df.columns:
                target_column = manual_col
                st.success(f"Vybraný stĺpec: {target_column}")
            else:
                st.error("Tento stĺpec sa v datasete nenachádza. Skontroluj preklepy.")
                target_column = df.columns[0]
        else:
            target_column = df.columns[0]

    task_type = st.selectbox("Typ úlohy", ["Klasifikácia", "Regresia"])
    epochs = st.number_input("Počet epoch", value=50, min_value=1)
    steps = st.number_input("Dĺžka steps pre LSTM", value=5, min_value=1)

    # --- Tréning ---
    if st.button("Trénuj LSTM"):
        df = st.session_state.df
        st.write("Príprava dát podľa epizód...")

        df.fillna(nan_value, inplace=True)
        df = df.sort_values(['Episode','Step'])

        feature_cols = [c for c in df.columns if c not in [target_column, 'Episode', 'Step']]

        # --- Epizódy ---
        X_seqs, y_seqs = [], []
        for _, g in df.groupby('Episode'):
            g = g.sort_values('Step')
            X_seqs.append(g[feature_cols].values)
            y_seqs.append(g[target_column].values)

        # --- Padding ---
        max_len = max(len(s) for s in X_seqs)
        X_pad = pad_sequences(X_seqs, maxlen=max_len, dtype='float32', padding='post')
        y_pad = pad_sequences(y_seqs, maxlen=max_len, dtype='float32', padding='post')

        # --- Scaling ---
        ns, sl, nf = X_pad.shape
        X_flat = X_pad.reshape(-1, nf)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_flat).reshape(ns, sl, nf)

        # --- Split ---
        X_temp, X_test, y_temp, y_test = train_test_split(X_scaled, y_pad, test_size=0.2, random_state=42)
        X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.2, random_state=42)

        y_train = y_train[..., np.newaxis]
        y_val = y_val[..., np.newaxis]
        y_test = y_test[..., np.newaxis]

        # --- SMOTE len pre klasifikáciu ---
        if task_type == "Klasifikácia":
            X_tr_flat = X_train.reshape(-1, nf)
            y_tr_flat = y_train.flatten()

            sm = SMOTE(random_state=42)
            X_res_flat, y_res_flat = sm.fit_resample(X_tr_flat, y_tr_flat)

            mod = X_res_flat.shape[0] % sl
            if mod != 0:
                X_res_flat = X_res_flat[:-mod]
                y_res_flat = y_res_flat[:-mod]

            n_res = X_res_flat.shape[0] // sl
            X_train = X_res_flat.reshape(n_res, sl, nf)
            y_train = y_res_flat.reshape(n_res, sl, 1)

        # --- Nastavenie modelu ---
        if task_type == "Klasifikácia":
            output_activation = 'sigmoid'
            loss_fn = 'binary_crossentropy'
            metrics = [
                tf.keras.metrics.BinaryAccuracy(name='accuracy'),
                tf.keras.metrics.Precision(name='precision'),
                tf.keras.metrics.Recall(name='recall')
            ]
        else:
            output_activation = 'linear'
            loss_fn = 'mse'
            metrics = [
                tf.keras.metrics.MeanAbsoluteError(name='mae'),
                tf.keras.metrics.MeanSquaredError(name='mse')
            ]

        # --- Model ---
        model = Sequential([
            Masking(mask_value=0., input_shape=(sl, nf)),
            LSTM(64, return_sequences=True),
            Dense(1, activation=output_activation)
        ])

        model.compile(
            loss=loss_fn,
            optimizer='adam',
            metrics=metrics
        )

        # --- Tréning ---
        st.write("Tréning spustený...")
        model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=32,
            verbose=2,
            callbacks=[EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)]
        )

        # --- Predikcia ---
        y_pred = model.predict(X_test).flatten()
        y_true = y_test.flatten()

        # --- Vyhodnotenie ---
        if task_type == "Klasifikácia":
            y_pred_bin = (y_pred >= 0.5).astype(int)

            st.write("### Metriky")
            st.write(f"Accuracy: {accuracy_score(y_true, y_pred_bin):.4f}")
            st.write(f"Precision: {precision_score(y_true, y_pred_bin):.4f}")
            st.write(f"Recall: {recall_score(y_true, y_pred_bin):.4f}")
            st.write(f"F1: {f1_score(y_true, y_pred_bin):.4f}")

            cm = confusion_matrix(y_true, y_pred_bin)
            fig, ax = plt.subplots()
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
            ax.set_xlabel("Predikované")
            ax.set_ylabel("Skutočné")
            st.pyplot(fig)

        else:
            st.write("### Metriky (Regresia)")
            st.write(f"MAE: {mean_absolute_error(y_true, y_pred):.4f}")
            st.write(f"MSE: {mean_squared_error(y_true, y_pred):.4f}")
            st.write(f"R2: {r2_score(y_true, y_pred):.4f}")

            fig, ax = plt.subplots()
            ax.scatter(y_true, y_pred, alpha=0.5)
            ax.set_xlabel("Skutočné hodnoty")
            ax.set_ylabel("Predikované hodnoty")
            st.pyplot(fig)