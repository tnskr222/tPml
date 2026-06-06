import pandas as pd

df = pd.read_csv("payment_dataset.csv")

# print(df.columns.tolist())

# features = [
#     'payment_sequence_no',
#     'customer_age',
#     'city',
#     'customer_segment',
#     'customer_tenure_months',
#     'credit_score',
#     'risk_category',
#     'monthly_income',
#     'loan_amount',
#     'installment_amount',
#     'outstanding_balance',
#     'previous_payment_delay',
#     'rolling_avg_delay_3m',
#     'rolling_avg_delay_6m',
#     'missed_payments_last_6m',
#     'is_auto_debit_enabled',
#     'payment_method',
#     'is_weekend_payment',
#     'month',
#     'quarter',
#     'day_of_week'
# ]

# print(df[features].dtypes)

# print(df["payment_method"].unique())

# for col in [
    
#     "customer_segment",
#     "city",
#     "risk_category"
# ]:
#     print(f"\n{col}")
#     print(df[col].unique())

# print(df.select_dtypes(include=["object", "string"]).columns.tolist())

# print(df.groupby("customer_id").size().describe())

# print(df["target_next_delay_days"].describe())

# print("\nUnique values:")
# print(df["target_next_delay_days"].nunique())

# print(df.shape)

# print(df[[
#     'customer_age',
#     'customer_tenure_months',
#     'credit_score',
#     'monthly_income',
#     'loan_amount',
#     'installment_amount',
#     'outstanding_balance'
# ]].isnull().sum())

candidate_features = [
    'payment_sequence_no',
    'customer_age',
    'customer_tenure_months',
    'credit_score',
    'monthly_income',
    'loan_amount',
    'installment_amount',
    'outstanding_balance',
    'previous_payment_delay',
    'rolling_avg_delay_3m',
    'rolling_avg_delay_6m',
    'missed_payments_last_6m',
    'is_auto_debit_enabled',
    'is_weekend_payment',
    'month',
    'quarter',
    'day_of_week',
    'city',
    'customer_segment',
    'risk_category',
    'payment_method'
]

# print(df[candidate_features].isnull().sum())

import numpy as np

y = df["target_next_delay_days"].values

baseline_prediction = np.full_like(
    y,
    fill_value=y.mean(),
    dtype=float
)

mae = np.mean(np.abs(y - baseline_prediction))

print("Baseline MAE:", mae)