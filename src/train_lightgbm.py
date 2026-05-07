import pandas as pd
import numpy as np
import time
import os
import logging
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error
from feature_engineering import load_data, feature_engineering, train_test_split_chronological

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')

# --- ENVIRONMENT FALLBACKS ---
try:
    import lightgbm as lgb
    USE_LGB = True
except ImportError:
    from sklearn.ensemble import HistGradientBoostingRegressor
    USE_LGB = False

try:
    import optuna
    USE_OPTUNA = True
except ImportError:
    from sklearn.model_selection import RandomizedSearchCV
    from scipy.stats import loguniform, randint
    USE_OPTUNA = False

try:
    import mlflow
    USE_MLFLOW = True
except ImportError:
    import json
    USE_MLFLOW = False

# --- CONFIGURATION ---
N_TRIALS = 100
TIMEOUT = 2 * 60 * 60 # 2 hours
MLFLOW_URI = "sqlite:///mlflow.db"

def compute_baselines(train_df, test_df):
    logging.info("Computing Baselines...")
    baselines = {}
    
    y_test = test_df['capacity_factor']
    
    # 1. Persistence Baseline (Output = Last hour)
    pred_persistence = test_df['cf_lag_1'].fillna(0)
    
    # 2. Climatological Baseline (Mean of same hour in train set)
    train_df['hour'] = train_df['timestamp'].dt.hour
    test_df['hour'] = test_df['timestamp'].dt.hour
    
    climatology = train_df.groupby(['plant_id', 'hour'])['capacity_factor'].mean().reset_index()
    climatology.rename(columns={'capacity_factor': 'pred_climatology'}, inplace=True)
    
    test_df = pd.merge(test_df, climatology, on=['plant_id', 'hour'], how='left')
    pred_climatology = test_df['pred_climatology'].fillna(0)
    
    # 3. Raw NWP Baseline (Direct scaling of physical proxy features)
    nwp_preds = []
    for _, row in test_df.iterrows():
        if row['plant_type_wind_farm'] == 1.0:
            # Cut-out wind speed approx 25m/s -> 25^3 = 15625
            nwp = min(1.0, row['wind_power_proxy'] / 15625.0)
        else:
            # Max GHI approx 1000 W/m2 -> proxy is GHI * 0.75 -> max ~750
            nwp = min(1.0, row['solar_power_proxy'] / 750.0)
        nwp_preds.append(nwp)
    pred_nwp = pd.Series(nwp_preds, index=test_df.index)
    
    baselines['persistence'] = mean_absolute_error(y_test, pred_persistence)
    baselines['climatology'] = mean_absolute_error(y_test, pred_climatology)
    baselines['nwp'] = mean_absolute_error(y_test, pred_nwp)
    
    for name, mae in baselines.items():
        logging.info(f"Baseline [{name}] MAE: {mae:.4f}")
        
    return baselines

def train_optuna_lgb(X_train, y_train, X_val, y_val):
    def objective(trial):
        params = {
            'objective': 'quantile',
            'alpha': 0.5,
            'metric': 'mae',
            'boosting_type': 'gbdt',
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'num_leaves': trial.suggest_int('num_leaves', 20, 150),
            'max_depth': trial.suggest_int('max_depth', 3, 12),
            'feature_fraction': trial.suggest_float('feature_fraction', 0.5, 1.0),
            'bagging_fraction': trial.suggest_float('bagging_fraction', 0.5, 1.0),
            'bagging_freq': trial.suggest_int('bagging_freq', 1, 7),
            'min_child_samples': trial.suggest_int('min_child_samples', 10, 100),
            'verbose': -1,
            'n_estimators': 300
        }
        
        model = lgb.LGBMRegressor(**params)
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], callbacks=[lgb.early_stopping(50, verbose=False)])
        
        preds = model.predict(X_val)
        mae = mean_absolute_error(y_val, preds)
        
        if USE_MLFLOW:
            with mlflow.start_run(nested=True):
                mlflow.log_params(params)
                mlflow.log_metric('val_mae', mae)
                
        return mae

    study = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=N_TRIALS, timeout=TIMEOUT)
    
    best_params = study.best_params
    best_params['objective'] = 'quantile'
    best_params['n_estimators'] = 500
    best_params['verbose'] = -1
    return best_params

def train_fallback_sklearn(X_train, y_train):
    logging.info("Using Scikit-Learn HistGradientBoostingRegressor fallback for tuning...")
    param_dist = {
        'learning_rate': loguniform(0.01, 0.3),
        'max_leaf_nodes': randint(20, 150),
        'max_depth': randint(3, 12),
        'min_samples_leaf': randint(10, 100)
    }
    
    model = HistGradientBoostingRegressor(loss='quantile', quantile=0.5, random_state=42)
    search = RandomizedSearchCV(model, param_distributions=param_dist, n_iter=20, 
                                scoring='neg_mean_absolute_error', cv=3, n_jobs=-1, random_state=42)
    search.fit(X_train, y_train)
    
    return search.best_params_

def main():
    if USE_MLFLOW:
        mlflow.set_tracking_uri(MLFLOW_URI)
        mlflow.set_experiment("renewable_forecasting_unified")
        run = mlflow.start_run()
    else:
        logging.info("MLflow not found. Using local console logging.")

    # 1. Load Data
    raw_df = load_data()
    final_df, _ = feature_engineering(raw_df)
    train_df, test_df = train_test_split_chronological(final_df)
    
    # Validation set for tuning (October)
    val_mask = train_df['timestamp'].dt.month == 10
    val_df = train_df[val_mask].copy()
    train_df_sub = train_df[~val_mask].copy()
    
    exclude_cols = ['timestamp', 'plant_id', 'generation_mwh', 'capacity_factor', 'capacity_mw', 'hour']
    features = [c for c in train_df.columns if c not in exclude_cols]
    
    X_train_sub = train_df_sub[features]
    y_train_sub = train_df_sub['capacity_factor']
    X_val = val_df[features]
    y_val = val_df['capacity_factor']
    
    X_train_full = train_df[features]
    y_train_full = train_df['capacity_factor']
    X_test = test_df[features]
    y_test = test_df['capacity_factor']
    
    # 2. Baselines
    baselines = compute_baselines(train_df, test_df)
    
    # 3. Hyperparameter Tuning
    logging.info("Starting Hyperparameter Tuning...")
    if USE_LGB and USE_OPTUNA:
        best_params = train_optuna_lgb(X_train_sub, y_train_sub, X_val, y_val)
    elif not USE_LGB:
        best_params = train_fallback_sklearn(X_train_sub, y_train_sub)
    else:
        # If LGB is installed but Optuna isn't
        best_params = {'objective': 'quantile', 'learning_rate': 0.05, 'n_estimators': 300, 'verbose': -1}
        
    logging.info(f"Best params found: {best_params}")
    
    # 4. Train Quantile Models (P10, P50, P90)
    logging.info("Training Quantile Models (P10, P50, P90) on full train set...")
    models = {}
    preds = {}
    
    quantiles = [0.10, 0.50, 0.90]
    
    for q in quantiles:
        if USE_LGB:
            params = best_params.copy()
            params['alpha'] = q
            model = lgb.LGBMRegressor(**params)
        else:
            params = best_params.copy()
            model = HistGradientBoostingRegressor(loss='quantile', quantile=q, **params, random_state=42)
            
        model.fit(X_train_full, y_train_full)
        models[f'P{int(q*100)}'] = model
        preds[f'P{int(q*100)}'] = model.predict(X_test)
        
    # 5. Evaluate P50 Model
    pred_p50 = preds['P50']
    
    mae = mean_absolute_error(y_test, pred_p50)
    rmse = np.sqrt(mean_squared_error(y_test, pred_p50))
    # Replace zeros in y_test with small epsilon for MAPE to prevent infinity
    mape = mean_absolute_percentage_error(y_test + 1e-6, pred_p50)
    
    best_baseline_mae = min(baselines.values())
    skill_score = 1 - (mae / best_baseline_mae)
    
    mean_gen = y_test.mean()
    success_mae_threshold = 0.10 * mean_gen
    
    logging.info("\n" + "="*40)
    logging.info("         FINAL TEST SET METRICS")
    logging.info("="*40)
    logging.info(f"Mean Generation (CF):   {mean_gen:.4f}")
    logging.info(f"Target MAE Threshold:   {success_mae_threshold:.4f} (10% of mean)")
    logging.info("-" * 40)
    logging.info(f"Model P50 MAE:          {mae:.4f}")
    logging.info(f"Model P50 RMSE:         {rmse:.4f}")
    logging.info(f"Model P50 MAPE:         {mape:.4f}")
    logging.info(f"Skill Score vs Best:    {skill_score:.4f}")
    logging.info("="*40)
    
    if mae < success_mae_threshold:
        logging.info("SUCCESS: MAE is less than 10% of mean generation!")
    else:
        logging.warning("FAIL: MAE exceeds 10% of mean generation.")
        
    for name, b_mae in baselines.items():
        if mae < b_mae:
            logging.info(f"SUCCESS: Beat {name} baseline ({mae:.4f} < {b_mae:.4f})")
        else:
            logging.warning(f"FAIL: Did not beat {name} baseline ({mae:.4f} >= {b_mae:.4f})")
            
    # 6. MLflow Tracking
    if USE_MLFLOW:
        mlflow.log_params(best_params)
        mlflow.log_metrics({
            'test_mae': mae,
            'test_rmse': rmse,
            'test_mape': mape,
            'skill_score': skill_score,
            'baseline_persistence': baselines['persistence'],
            'baseline_climatology': baselines['climatology'],
            'baseline_nwp': baselines['nwp']
        })
        # Save P50 model
        if USE_LGB:
            mlflow.lightgbm.log_model(models['P50'], "model_p50")
        else:
            mlflow.sklearn.log_model(models['P50'], "model_p50")
        mlflow.end_run()
        logging.info(f"Successfully logged to MLflow UI.")
    else:
        # Fallback JSON log
        log_data = {
            'metrics': {'test_mae': mae, 'test_rmse': rmse, 'test_mape': mape, 'skill_score': skill_score},
            'baselines': baselines,
            'params': best_params
        }
        with open('experiment_log.json', 'w') as f:
            json.dump(log_data, f, indent=4)
        logging.info("Successfully logged to local experiment_log.json.")

if __name__ == "__main__":
    main()
