# BUILD AND TRAIN RAMAN RF
raman_train_flat = X_train_raman.reshape(len(X_train_raman), -1)
raman_test_flat = X_test_raman.reshape(len(X_test_raman), -1)

y_train_labels = np.argmax(y_train, axis=1)
y_test_labels = np.argmax(y_test, axis=1)

pca_raman = PCA(n_components=70)
raman_train_pca = pca_raman.fit_transform(raman_train_flat)
raman_test_pca = pca_raman.transform(raman_test_flat)

rf_raman = RandomForestClassifier(n_estimators=100, random_state=42)
rf_raman.fit(raman_train_pca, y_train_labels)

rf_raman_train_scores = rf_raman.predict_proba(raman_train_pca)
rf_raman_test_scores = rf_raman.predict_proba(raman_test_pca)



# BUILD LSTM FOR SPECTRAL DATA PROCESSING
def build_lstm(sequence_length, feature_dim, name):
  spectral_input = Input(shape=(sequence_length, feature_dim), name=name)

  x = LSTM(128, return_sequences=True)(spectral_input)
  x = BatchNormalization()(x)

  x = LSTM(64, return_sequences=True)(x)
  x = BatchNormalization()(x)

  x = LSTM(32, return_sequences=False)(x)
  x = BatchNormalization()(x)

  x = Dropout(0.5)(x)
  x = Dense(128, activation="relu", kernel_regularizer=l2(0.01))(x)

  return Model(inputs=spectral_input, outputs=x, name=name)
