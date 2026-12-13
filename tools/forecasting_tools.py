import numpy as np
from sklearn.linear_model import LinearRegression


class DemandForecasting:

    @staticmethod
    def flatten_data(data):
        # Convert any array elements into scalar values
        flattened_data = []
        for item in data:
            if isinstance(item, np.ndarray):
                flattened_data.append(item.item())  # Assuming each array has a single element
            else:
                flattened_data.append(item)
        return flattened_data

    @staticmethod
    def train_model(data):
        data = DemandForecasting.flatten_data(data)
        X, y = DemandForecasting.create_dataset(data)
        model = LinearRegression()
        model.fit(X, y)
        return model

    @staticmethod
    def create_dataset(data):
        # One training sample: X = data[:-2], y = data[-1]. With one sample the fitted
        # model predicts y exactly, so the tool returns the last demand value.
        # data[-2] is not used.
        X, y = [], []
        X.append(data[0:len(data) - 2])
        y.append(data[len(data) - 1])
        return np.array(X), np.array(y).reshape(-1, 1)

    @staticmethod
    def predict_next_linear_trend(data):
        """Used with --fix_forecast_tool. Fits a line to demand over time and returns the
        next value, rounded and at least 0."""
        data = DemandForecasting.flatten_data(data)
        n = len(data)
        x = np.arange(n).reshape(-1, 1)
        y = np.array(data, dtype=float)
        model = LinearRegression().fit(x, y)
        pred = float(model.predict(np.array([[n]]))[0])
        return max(0, int(round(pred)))
