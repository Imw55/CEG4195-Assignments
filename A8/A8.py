import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.metrics import mean_squared_error, mean_absolute_error

# Function to generate sequences
def sequences(data, sq_len=50):
    x = []
    y = []

    for i in range(len(data) - sq_len):
        x.append(data[i:i+sq_len])
        y.append(data[i+sq_len])

    return np.array(x), np.array(y)

# Get Data
symb = "AAPL"
data = yf.download(symb,start="2021-01-01", end="2026-01-01")

# Keep only first index
data.columns = data.columns.get_level_values(0)

# Get only Close column and drop null values
data = data[['Close']]
data.dropna(inplace=True)

# Get percentage return and drop null values
data['Return'] = data['Close'].pct_change()
data.dropna(inplace=True)

# Scale data
scaler = MinMaxScaler()
scaled = scaler.fit_transform(data[['Return']])

# Get sequences
x,y = sequences(scaled)

# Test/Train split
sz = int(len(x) * 0.8)
x_train = x[:sz]
x_test = x[sz:]

y_train = y[:sz]
y_test = y[sz:]

# Sequential model with 128 LSTM neurons, 50 to 1 input, and FC layer
model = Sequential()
model.add(LSTM(128, input_shape=(50,1)))
model.add(Dense(1))

# Compile using adam optimizer and MSE loss funciton
model.compile(optimizer='adam', loss='mse')

# Train
model.fit(x_train, y_train, epochs=100, batch_size=32, verbose=1)

# Predict
pred = model.predict(x_test)

# Descale
pred = scaler.inverse_transform(pred)
y_test_real = scaler.inverse_transform(y_test)

# Get model metrics
rmse = np.sqrt(mean_squared_error(y_test_real, pred))
mae = mean_absolute_error(y_test_real, pred)

print("RMSE:", rmse)
print("MAE:", mae)

returns = pd.Series(y_test_real.flatten())

# Get annual return
mean_daily = returns.mean()
annual_return = (1 + mean_daily) ** 252 - 1
rf = 0
std = returns.std()

# Get Sharpe and Sortino
sharpe = (mean_daily - rf) / std * np.sqrt(252)
downside = returns[returns < 0]
down_std = downside.std()
sortino = (mean_daily - rf) / down_std * np.sqrt(252)

print("Annual:", annual_return)
print("Sharpe:", sharpe)
print("Sortino:", sortino)