# Sales Forecasting App

A Streamlit-based application for predicting retail sales using the BigMart dataset. It supports XGBoost and Prophet models for time series forecasting, incorporating features like promotions and seasonality.

## Features
- Interactive UI with input for month, year, holidays, promotions, and previous sales.
- Model selection between XGBoost (for regression) and Prophet (for time series).
- Visualizations of actual vs. predicted sales.

## Installation
1. Clone the repo: `git clone https://github.com/SewminiFernando22/sales-forecasting-app.git`
2. Install dependencies: `pip install -r requirements.txt`
3. Run the app: `streamlit run app.py`

## Usage
- Select a model (XGBoost or Prophet).
- Enter parameters (e.g., Month: 9, Year: 2025, Promotion: Active).
- Click "Predict Sales" to get results.

## Models
- **XGBoost**: Trained on scaled features for accurate regression predictions (MAE: ~24,830).
- **Prophet**: Handles seasonality and promotions for time series forecasting.

## Dataset
- Based on [BigMart Sales Dataset](https://www.kaggle.com/datasets/devashish0507/big-mart-sales-prediction).

## Contributing
Pull requests are welcome! For major changes, please open an issue first.

## License
MIT License - see [LICENSE](LICENSE) file for details.
