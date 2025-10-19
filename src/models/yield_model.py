import mlflow, mlflow.sklearn
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error

def train(path_csv):
    df = pd.read_csv(path_csv)
    X = df.drop(columns=["yield"])
    y = df["yield"]
    X_train, X_valid, y_train, y_valid = train_test_split(X, y, test_size=0.2)
    with mlflow.start_run():
        model = HistGradientBoostingRegressor()
        model.fit(X_train, y_train)
        preds = model.predict(X_valid)
        mse = mean_squared_error(y_valid, preds)
        mlflow.log_metric("mse", mse)
        mlflow.sklearn.log_model(model, "yield_model")
        print("✅ Model trained. MSE:", mse)

if __name__ == "__main__":
    train("data/raw/sample_weather.csv")
