# -*- coding: utf-8 -*-
"""
Kaggle IEEE-CIS Fraud Detection - NO TDA Version (纯特征工程)
============================================================
去掉TDA拓扑特征，只保留强特征工程
用于对比TDA特征的价值

Author: No TDA Version
Date: 2026-04-12
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
import gc
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
import xgboost as xgb
import os
import sys
from collections import defaultdict

warnings.filterwarnings('ignore')
np.random.seed(42)

print("=" * 80)
print("Kaggle IEEE-CIS Fraud Detection - NO TDA (纯特征工程版)")
print("=" * 80)


# ============================================================
# Enhanced Feature Engineering (No TDA)
# ============================================================

def frequency_encoding(df_train, df_test, cols):
    """频率编码"""
    for col in cols:
        if col in df_train.columns:
            freq_map = df_train[col].value_counts().to_dict()
            df_train[f'{col}_freq'] = df_train[col].map(freq_map)
            df_test[f'{col}_freq'] = df_test[col].map(freq_map).fillna(1)
    return df_train, df_test


def target_encoding_smooth(train, test, col, target, min_samples_leaf=100, smoothing=10):
    """带平滑的目标编码"""
    global_mean = target.mean()
    agg = train.groupby(col)[target.name].agg(['mean', 'count'])
    agg['smooth'] = (agg['count'] * agg['mean'] + smoothing * global_mean) / (agg['count'] + smoothing)
    
    train[f'{col}_target_enc'] = train[col].map(agg['smooth']).fillna(global_mean)
    test[f'{col}_target_enc'] = test[col].map(agg['smooth']).fillna(global_mean)
    return train, test


def add_time_features(df):
    """增强时间特征"""
    df['TransactionDT_day'] = (df['TransactionDT'] // (24 * 60 * 60)) % 7
    df['TransactionDT_hour'] = (df['TransactionDT'] // (60 * 60)) % 24
    df['TransactionDT_min'] = (df['TransactionDT'] // 60) % 60
    
    # 周期性编码
    df['hour_sin'] = np.sin(2 * np.pi * df['TransactionDT_hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['TransactionDT_hour'] / 24)
    df['day_sin'] = np.sin(2 * np.pi * df['TransactionDT_day'] / 7)
    df['day_cos'] = np.cos(2 * np.pi * df['TransactionDT_day'] / 7)
    
    # 时间分段
    df['is_night'] = ((df['TransactionDT_hour'] >= 0) & (df['TransactionDT_hour'] < 6)).astype(int)
    df['is_morning'] = ((df['TransactionDT_hour'] >= 6) & (df['TransactionDT_hour'] < 12)).astype(int)
    df['is_afternoon'] = ((df['TransactionDT_hour'] >= 12) & (df['TransactionDT_hour'] < 18)).astype(int)
    df['is_evening'] = ((df['TransactionDT_hour'] >= 18) & (df['TransactionDT_hour'] < 24)).astype(int)
    
    # 周末
    df['is_weekend'] = (df['TransactionDT_day'] >= 5).astype(int)
    
    return df


def add_amount_features(df):
    """增强金额特征"""
    df['TransactionAmt_log'] = np.log1p(df['TransactionAmt'])
    df['TransactionAmt_decimal'] = df['TransactionAmt'] % 1
    df['TransactionAmt_int'] = df['TransactionAmt'].astype(int)
    df['TransactionAmt_cents'] = (df['TransactionAmt'] * 100) % 100
    
    # 金额统计
    df['card1_amt_mean'] = df.groupby('card1')['TransactionAmt'].transform('mean')
    df['card1_amt_std'] = df.groupby('card1')['TransactionAmt'].transform('std').fillna(0)
    df['card1_amt_max'] = df.groupby('card1')['TransactionAmt'].transform('max')
    df['card1_amt_min'] = df.groupby('card1')['TransactionAmt'].transform('min')
    df['card1_amt_median'] = df.groupby('card1')['TransactionAmt'].transform('median')
    
    df['card1_amt_ratio'] = df['TransactionAmt'] / (df['card1_amt_mean'] + 1e-8)
    df['card1_amt_zscore'] = (df['TransactionAmt'] - df['card1_amt_mean']) / (df['card1_amt_std'] + 1e-8)
    df['amt_percentile_in_card1'] = df.groupby('card1')['TransactionAmt'].rank(pct=True)
    
    # 金额是否整数
    df['is_integer_amt'] = (df['TransactionAmt_decimal'] == 0).astype(int)
    
    # 金额分箱
    df['amt_bin'] = pd.qcut(df['TransactionAmt'], q=10, labels=False, duplicates='drop')
    
    return df


def add_card_features(df):
    """卡片组合特征"""
    # 卡组合
    df['card_str'] = (df['card1'].astype(str) + '_' + 
                      df['card2'].astype(str) + '_' + 
                      df['card3'].astype(str) + '_' + 
                      df['card5'].astype(str))
    
    df['card_str_count'] = df.groupby('card_str')['TransactionID'].transform('count')
    df['card_str_amt_mean'] = df.groupby('card_str')['TransactionAmt'].transform('mean')
    df['card_str_amt_std'] = df.groupby('card_str')['TransactionAmt'].transform('std').fillna(0)
    
    # 地址组合
    df['addr_str'] = df['addr1'].astype(str) + '_' + df['addr2'].astype(str)
    df['addr_str_count'] = df.groupby('addr_str')['TransactionID'].transform('count')
    
    return df


def add_email_features(df):
    """邮箱特征处理"""
    # 提取邮箱域名
    for col in ['P_emaildomain', 'R_emaildomain']:
        if col in df.columns:
            df[col] = df[col].fillna('unknown')
            df[f'{col}_prefix'] = df[col].apply(lambda x: x.split('.')[0] if '.' in str(x) else x)
    
    # 收发邮箱是否相同
    if 'P_emaildomain' in df.columns and 'R_emaildomain' in df.columns:
        df['email_match'] = (df['P_emaildomain'] == df['R_emaildomain']).astype(int)
    
    return df


def add_device_features(df):
    """设备特征"""
    if 'DeviceInfo' in df.columns:
        df['DeviceInfo'] = df['DeviceInfo'].fillna('unknown')
        df['DeviceInfo_count'] = df.groupby('DeviceInfo')['TransactionID'].transform('count')
        df['DeviceInfo_card_nunique'] = df.groupby('DeviceInfo')['card1'].transform('nunique').fillna(0)
    
    # 设备类型
    device_cols = ['DeviceType', 'DeviceInfo']
    for col in device_cols:
        if col in df.columns:
            df[f'{col}_card_count'] = df.groupby(col)['card1'].transform('count')
            df[f'{col}_card_nunique'] = df.groupby(col)['card1'].transform('nunique').fillna(0)
    
    return df


def add_velocity_features(df):
    """交易速度/频率特征"""
    # 卡的交易速度
    df['card1_tx_count'] = df.groupby('card1')['TransactionID'].transform('count')
    df['card1_day_nunique'] = df.groupby('card1')['TransactionDT_day'].transform('nunique')
    df['card1_hour_nunique'] = df.groupby('card1')['TransactionDT_hour'].transform('nunique')
    df['card1_velocity'] = df['card1_tx_count'] / (df['card1_day_nunique'] + 1)
    df['card1_hourly_velocity'] = df['card1_tx_count'] / (df['card1_hour_nunique'] + 1)
    
    # 交易间隔
    df['tx_interval'] = df.groupby('card1')['TransactionDT'].diff().fillna(0)
    df['card1_tx_interval_mean'] = df.groupby('card1')['tx_interval'].transform('mean')
    df['card1_tx_interval_std'] = df.groupby('card1')['tx_interval'].transform('std').fillna(0)
    df['card1_tx_interval_min'] = df.groupby('card1')['tx_interval'].transform('min')
    
    # 短时间内多笔交易（可能的欺诈模式）
    df['is_rapid_tx'] = (df['tx_interval'] < 60).astype(int)  # 1分钟内
    df['rapid_tx_count'] = df.groupby('card1')['is_rapid_tx'].transform('sum')
    
    return df


def add_interaction_features(df):
    """特征交互"""
    # 金额 × 时间
    df['amt_hour_interaction'] = df['TransactionAmt_log'] * df['hour_sin']
    df['amt_day_interaction'] = df['TransactionAmt_log'] * df['day_sin']
    
    # 卡行为 × 金额
    df['card_velocity_amt'] = df['card1_velocity'] * df['TransactionAmt_log']
    
    # 设备 × 金额
    if 'DeviceInfo_count' in df.columns:
        df['device_amt_ratio'] = df['DeviceInfo_count'] / (df['TransactionAmt'] + 1)
    
    # 邮箱 × 卡
    if 'P_emaildomain' in df.columns:
        df['email_card_combo'] = df['P_emaildomain'].astype(str) + '_' + df['card1'].astype(str)
        df['email_card_count'] = df.groupby('email_card_combo')['TransactionID'].transform('count')
    
    return df


# ============================================================
# Main Pipeline
# ============================================================

print("\n[1/5] Loading data...")

train_transaction = pd.read_csv('train_transaction.csv')
train_identity = pd.read_csv('train_identity.csv')
test_transaction = pd.read_csv('test_transaction.csv')
test_identity = pd.read_csv('test_identity.csv')

print(f"  Train transaction: {train_transaction.shape}")
print(f"  Train identity: {train_identity.shape}")
print(f"  Test transaction: {test_transaction.shape}")
print(f"  Test identity: {test_identity.shape}")

print("\n[2/5] Merging data...")

train = train_transaction.merge(train_identity, on='TransactionID', how='left')
test = test_transaction.merge(test_identity, on='TransactionID', how='left')

y_train = train['isFraud'].copy()
train_id = train['TransactionID'].copy()
test_id = test['TransactionID'].copy()

print("\n[3/5] Enhanced Feature Engineering (No TDA)...")

# 时间特征
print("  - Time features...")
train = add_time_features(train)
test = add_time_features(test)

# 金额特征
print("  - Amount features...")
train = add_amount_features(train)
test = add_amount_features(test)

# 卡片特征
print("  - Card features...")
train = add_card_features(train)
test = add_card_features(test)

# 邮箱特征
print("  - Email features...")
train = add_email_features(train)
test = add_email_features(test)

# 设备特征
print("  - Device features...")
train = add_device_features(train)
test = add_device_features(test)

# 速度特征
print("  - Velocity features...")
train = add_velocity_features(train)
test = add_velocity_features(test)

# 交互特征
print("  - Interaction features...")
train = add_interaction_features(train)
test = add_interaction_features(test)

# Clean memory
del train_transaction, train_identity, test_transaction, test_identity
gc.collect()

# 频率编码
print("\n[4/5] Encoding categorical features...")

cat_cols_to_encode = ['card1', 'card2', 'card3', 'card5', 'addr1', 'addr2', 
                      'P_emaildomain', 'R_emaildomain', 'DeviceInfo']
train, test = frequency_encoding(train, test, cat_cols_to_encode)

# 目标编码（只在训练集上做，防止泄漏）
print("  - Target encoding...")
target_enc_cols = ['card_str', 'addr_str']
for col in target_enc_cols:
    if col in train.columns:
        train, test = target_encoding_smooth(train, test, col, y_train)

# 准备训练数据
print("\n[5/5] Preparing for training...")

train_features = train.drop(columns=['TransactionID', 'isFraud'])
test_features = test.drop(columns=['TransactionID'])

# Clean memory
del train, test
gc.collect()

# 对齐列
print("  - Aligning columns...")
common_cols = list(set(train_features.columns) & set(test_features.columns))
common_cols.sort()
train_features = train_features[common_cols]
test_features = test_features[common_cols]
print(f"    Common features: {len(common_cols)}")

# 编码类别特征
print("  - Encoding categoricals...")
categorical_cols = train_features.select_dtypes(include=['object']).columns.tolist()
print(f"    Categorical features: {len(categorical_cols)}")

for col in categorical_cols:
    le = LabelEncoder()
    combined = pd.concat([train_features[col], test_features[col]], axis=0).astype(str)
    le.fit(combined)
    train_features[col] = le.transform(train_features[col].astype(str))
    test_features[col] = le.transform(test_features[col].astype(str))

# 处理缺失值和无穷值
print("  - Handling missing values...")
train_features = train_features.replace([np.inf, -np.inf], np.nan).fillna(-999)
test_features = test_features.replace([np.inf, -np.inf], np.nan).fillna(-999)

# 内存优化
print("  - Optimizing memory...")
def reduce_mem_usage(df):
    start_mem = df.memory_usage().sum() / 1024**2
    for col in df.columns:
        col_type = df[col].dtype
        if col_type != object:
            c_min = df[col].min()
            c_max = df[col].max()
            if str(col_type)[:3] == 'int':
                if c_min > np.iinfo(np.int8).min and c_max < np.iinfo(np.int8).max:
                    df[col] = df[col].astype(np.int8)
                elif c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                    df[col] = df[col].astype(np.int16)
                elif c_min > np.iinfo(np.int32).min and c_max < np.iinfo(np.int32).max:
                    df[col] = df[col].astype(np.int32)
            else:
                if c_min > np.finfo(np.float16).min and c_max < np.finfo(np.float16).max:
                    df[col] = df[col].astype(np.float32)
                else:
                    df[col] = df[col].astype(np.float32)
    end_mem = df.memory_usage().sum() / 1024**2
    return df

train_features = reduce_mem_usage(train_features)
test_features = reduce_mem_usage(test_features)

# 常量特征移除
print("  - Removing constant features...")
try:
    from sklearn.feature_selection import VarianceThreshold
    selector = VarianceThreshold(threshold=0)
    selector.fit(train_features)
    selected_mask = selector.get_support()
    selected_features = train_features.columns[selected_mask].tolist()
    removed_count = len(train_features.columns) - len(selected_features)
    if removed_count > 0:
        print(f"    Removed {removed_count} constant features")
        train_features = train_features[selected_features]
        test_features = test_features[selected_features]
except:
    print("    No constant features to remove")

print(f"  - Final feature count: {train_features.shape[1]}")

# ============================================================
# Training with Multi-Seed Ensemble
# ============================================================

print("\n" + "=" * 60)
print("Training XGBoost (NO TDA) with GroupKFold + Multi-Seed...")
print("=" * 60)

# XGBoost 参数 - 强正则化
xgb_base_params = {
    'objective': 'binary:logistic',
    'eval_metric': 'auc',
    'learning_rate': 0.01,
    'max_depth': 5,
    'subsample': 0.5,
    'colsample_bytree': 0.5,
    'colsample_bylevel': 0.6,
    'tree_method': 'gpu_hist',
    'random_state': 42,
    'n_estimators': 5000,
    'reg_alpha': 8.0,
    'reg_lambda': 12.0,
    'min_child_weight': 15,
    'gamma': 0.5,
    'scale_pos_weight': 6,
    'predictor': 'gpu_predictor',
    'grow_policy': 'lossguide',
    'max_leaves': 31
}

print("  Device: GPU (gpu_hist)")
print(f"  Features: {train_features.shape[1]}")

# Multi-Seed Ensemble
SEEDS = [42, 2023, 666, 888, 999]
N_FOLDS = 5

all_seed_scores = []
all_seed_test_preds = np.zeros((len(SEEDS), len(test_features)))

for seed_idx, seed in enumerate(SEEDS):
    print(f"\n{'='*50}")
    print(f"  Seed {seed_idx + 1}/{len(SEEDS)}: {seed}")
    print(f"{'='*50}")
    
    # GroupKFold - 按 card1 分组
    groups = train_features['card1'].values if 'card1' in train_features.columns else np.arange(len(train_features))
    gkf = GroupKFold(n_splits=N_FOLDS)
    
    xgb_params_seed = xgb_base_params.copy()
    xgb_params_seed['random_state'] = seed
    
    fold_scores = []
    oof_preds = np.zeros(len(train_features))
    seed_test_preds = np.zeros(len(test_features))
    
    for fold, (train_idx, val_idx) in enumerate(gkf.split(train_features, y_train, groups)):
        print(f"\n  --- Fold {fold + 1}/{N_FOLDS} ---")
        
        X_train_fold = train_features.iloc[train_idx]
        y_train_fold = y_train.iloc[train_idx]
        X_val_fold = train_features.iloc[val_idx]
        y_val_fold = y_train.iloc[val_idx]
        
        model = xgb.XGBClassifier(**xgb_params_seed)
        
        try:
            model.fit(
                X_train_fold, y_train_fold,
                eval_set=[(X_val_fold, y_val_fold)],
                verbose=False
            )
        except TypeError:
            model.fit(
                X_train_fold, y_train_fold,
                eval_set=[(X_val_fold, y_val_fold)],
                early_stopping_rounds=150,
                verbose=False
            )
        
        val_preds = model.predict_proba(X_val_fold)[:, 1]
        oof_preds[val_idx] = val_preds
        
        fold_test_preds = model.predict_proba(test_features)[:, 1]
        seed_test_preds += fold_test_preds / N_FOLDS
        
        fold_auc = roc_auc_score(y_val_fold, val_preds)
        fold_scores.append(fold_auc)
        
        print(f"    Fold {fold + 1} AUC: {fold_auc:.6f}")
        best_iter = getattr(model, 'best_iteration', model.n_estimators)
        print(f"    Best iteration: {best_iter}")
    
    seed_cv_auc = roc_auc_score(y_train, oof_preds)
    all_seed_scores.append(seed_cv_auc)
    all_seed_test_preds[seed_idx] = seed_test_preds
    
    print(f"\n  Seed {seed} CV AUC: {seed_cv_auc:.6f}")

# Average predictions across all seeds
test_preds = all_seed_test_preds.mean(axis=0)

print(f"\n{'='*50}")
print(f"  FINAL RESULTS (NO TDA)")
print(f"{'='*50}")
print(f"  Mean CV AUC across {len(SEEDS)} seeds: {np.mean(all_seed_scores):.6f}")
print(f"  Std CV AUC: {np.std(all_seed_scores):.6f}")
print(f"  Seed CV AUCs: {[f'{s:.6f}' for s in all_seed_scores]}")
print(f"{'='*50}")

# Clean memory
gc.collect()

# ============================================================
# Submission
# ============================================================

print("\n" + "=" * 60)
print("Creating Submission File...")
print("=" * 60)

submission = pd.DataFrame({
    'TransactionID': test_id,
    'isFraud': test_preds
})

submission_file = 'submission_no_tda.csv'
submission.to_csv(submission_file, index=False)

print(f"  Submission saved to: {submission_file}")
print(f"  Shape: {submission.shape}")
print(f"  Fraud rate: {submission['isFraud'].mean()*100:.2f}%")

print("\n" + "=" * 60)
print("DONE! Submit to Kaggle.")
print("=" * 60)
