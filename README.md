# Car Price Estimator

A neural network that estimates a car’s MSRP (manufacturer’s suggested retail price) from its specifications, served through an animated Streamlit app.

## Features

- Pick make, model, year and version, and the specifications fill in automatically
- Change any specification and estimate again
- Animated car scene with a price that counts up

## Model

| Item | Detail |
|---|---|
| Type | Feed-forward neural network (Keras) |
| Hidden layers | 57, 94 and 84 units, ReLU, with batch normalization, dropout and L1/L2 regularization |
| Optimizer | RMSprop, learning rate about 0.0007, batch size 32 |
| Tuning | Optuna, 50 trials |
| Target | `log1p(MSRP)`, reversed with `expm1` |
| Preprocessing | Median imputing and min-max scaling for numbers; most-frequent imputing and one-hot encoding for categories (1,046 input features) |

## Results on the test set (20% of the data)

| Metric | Value |
|---|---|
| R² | 0.76 |
| Mean absolute error | about $7,700 |
| Median absolute error | about $2,900 |
| Median percentage error | about 11% |

## Project structure

```
├── app.py                        # Streamlit app
├── Ann_car_price_estimaters.ipynb  # Data analysis, tuning and training
├── car_MSRP.csv                  # Dataset
├── model.keras                   # Trained model
├── preprocessor.pkl              # Fitted preprocessing pipeline
├── best_params.json              # Best Optuna settings
├── target_transform.json         # Target transformation
├── requirements.txt
├── .gitignore
└── README.md
```

## Run it locally

```bash
git clone https://github.com/<your-username>/car-price-estimator.git
cd car-price-estimator
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

To run the notebook as well:

```bash
pip install jupyter matplotlib seaborn optuna
```

## Limitations

- The estimate is an original list price, not a used-car resale value.
- Some cars have errors far larger than the typical one.
- `preprocessor.pkl` needs `scikit-learn==1.7.2`.
- Only load pickle files that you trust.
