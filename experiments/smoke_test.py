from pipeline import Config, fit_preprocessor, load_data, split_official_train, train_model, transform

_, X, y, _, _ = load_data()
Xa, Xv, ya, yv = split_official_train(X, y)
scaler, pca = fit_preprocessor(Xa)
cfg = Config(experiment_id="smoke", epochs=10)
_, result, _, _ = train_model(transform(Xa, scaler, pca), ya, transform(Xv, scaler, pca), yv, cfg)
print(result)
