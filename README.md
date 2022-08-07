# Energy Consumption Forecast

Energy consumption forecasting with LSTMs and weather features

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
python main.py
```

## Results

- LSTM model for energy consumption forecasting
- Lag features + rolling statistics
- MAPE: ~8.5% on test set

## Project Structure

```
├── main.py
├── src/
│   ├── data_loader.py
│   ├── model.py
│   └── utils.py
├── requirements.txt
└── README.md
```

## License

MIT
