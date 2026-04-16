# Predictive Win-Rate Model

A logistic regression model that predicts sales deal outcomes (win/loss) from CRM pipeline data. Built as a demonstration of applied predictive modeling for sales strategy optimization.

## What This Does

- Generates synthetic CRM deal data representing a B2B sales pipeline
- Cleans and transforms raw deal data into analytics-ready features
- Trains a logistic regression model to predict deal win probability
- Evaluates model performance using precision, recall, AUC, and calibration metrics
- Outputs actionable insights: which deal characteristics most predict wins

## Key Techniques

- Feature engineering from CRM-style data (deal size buckets, sales cycle duration, engagement scores)
- Train/test split with stratified sampling
- Logistic regression with interpretable coefficients
- Model calibration analysis (predicted probability vs. observed win rate)
- Classification threshold optimization for business context

## Requirements

```
pip install pandas numpy scikit-learn matplotlib seaborn
```

## Usage

```
python win_rate_model.py
```

## Built With

Developed with Claude Code as the primary development environment.
