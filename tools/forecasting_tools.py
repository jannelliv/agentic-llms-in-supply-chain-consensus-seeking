import numpy as np
from langchain_core.tools import tool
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
  
    def train_model(data):
        data = DemandForecasting.flatten_data(data)
        X, y = DemandForecasting.create_dataset(data)
        model = LinearRegression()
        model.fit(X, y)
        return model
    
    def create_dataset(data):
        X, y = [], []
        X.append(data[0:len(data) - 2])
        y.append(data[len(data) - 1])  
        return np.array(X), np.array(y).reshape(-1, 1) 


