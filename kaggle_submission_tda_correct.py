# -*- coding: utf-8 -*-
"""
Kaggle IEEE-CIS Fraud Detection - TDA with Time-Delay Embedding (Correct)
==========================================================================
正确的TDA时序分析方法：
1. 时延嵌入（Takens Embedding）重构相空间
2. 构建点云反映动力系统轨迹
3. 持续同调捕捉周期性和混沌结构

Author: Correct TDA Version
Date: 2026-04-12
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
import gc
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import LabelEncoder
from scipy.stats import entropy as scipy_entropy
import xgboost as xgb

warnings.filterwarnings('ignore')
np.random.seed(42)

print("=" * 80)
print("Kaggle IEEE-CIS Fraud Detection - TDA with Time-Delay Embedding")
print("=" * 80)

try:
    from ripser import ripser
    RIPSER_AVAILABLE = True
except ImportError:
    RIPSER_AVAILABLE = False
    print("Warning: ripser not available")


# ============================================================
# Correct TDA: Time-Delay Embedding + Persistent Homology
# ============================================================

def takens_embedding_1d(signal, delay=1, dimension=3):
    """
    Takens嵌入定理：从一维时序重构高维相空间
    
    参数:
        signal: 1D时间序列
        delay: 时延 τ
        dimension: 嵌入维度 m
    
    返回:
        point_cloud: (N-(m-1)*τ, m) 形状的点云
    """
    n = len(signal)
    if n < dimension * delay:
        return None
    
    # 构建延迟坐标
    # 点 i: [x[i], x[i+τ], x[i+2τ], ..., x[i+(m-1)τ]]
    point_cloud = np.array([
        signal[i:i + dimension * delay:delay] 
        for i in range(n - (dimension - 1) * delay)
    ])
    
    return point_cloud


def takens_embedding_multivariate(signals, delays, dimensions):
    """
    多变量时延嵌入
    signals: dict {feature_name: signal_array}
    """
    embedded_parts = []
    
    for name, signal in signals.items():
        delay = delays.get(name, 1)
        dim = dimensions.get(name, 3)
        
        embedded = takens_embedding_1d(signal, delay=delay, dimension=dim)
        if embedded is not None:
            embedded_parts.append(embedded)
    
    if len(embedded_parts) == 0:
        return None
    
    # 找到最小长度对齐
    min_len = min(e.shape[0] for e in embedded_parts)
    embedded_parts = [e[:min_len] for e in embedded_parts]
    
    # 横向拼接
    return np.hstack(embedded_parts)


def compute_persistence_features(point_cloud, max_dim=1):
    """计算点云的持续同调特征"""
    if point_cloud is None or len(point_cloud) < 10:
        return None
    
    try:
        # 计算持续同调
        diagrams = ripser(point_cloud, maxdim=max_dim)['dgms']
        
        features = {}
        
        for dim in range(max_dim + 1):
            if dim >= len(diagrams):
                continue
                
            dgm = diagrams[dim]
            # 只保留有限值 (birth, death) 且 death > birth
            finite = dgm[np.isfinite(dgm[:, 1])]
            
            if len(finite) == 0:
                features[f'H{dim}_max_persistence'] = 0
                features[f'H{dim}_mean_persistence'] = 0
                features[f'H{dim}_std_persistence'] = 0
                features[f'H{dim}_count'] = 0
                features[f'H{dim}_entropy'] = 0
                features[f'H{dim}_total_persistence'] = 0
                continue
            
            lifespans = finite[:, 1] - finite[:, 0]
            
            # 核心TDA指标
            features[f'H{dim}_max_persistence'] = np.max(lifespans)  # 最大持续性（检测周期）
            features[f'H{dim}_mean_persistence'] = np.mean(lifespans)
            features[f'H{dim}_median_persistence'] = np.median(lifespans)
            features[f'H{dim}_std_persistence'] = np.std(lifespans)
            features[f'H{dim}_count'] = len(finite)  # 拓扑特征数量
            features[f'H{dim}_total_persistence'] = np.sum(lifespans)
            
            # 持续性熵（衡量复杂度/混沌程度）
            if np.sum(lifespans) > 0:
                probs = lifespans / np.sum(lifespans)
                features[f'H{dim}_entropy'] = scipy_entropy(probs)
            else:
                features[f'H{dim}_entropy'] = 0
            
            # 长持续性特征的比例（反映稳定性）
            long_persistence = np.sum(lifespans > np.percentile(lifespans, 75))
            features[f'H{dim}_long_ratio'] = long_persistence / len(lifespans) if len(lifespans) > 0 else 0
            
            # 死亡时间的统计（反映"存活"多久）
            features[f'H{dim}_birth_mean'] = np.mean(finite[:, 0])
            features[f'H{dim}_death_mean'] = np.mean(finite[:, 1])
            features[f'H{dim}_midpoint_mean'] = np.mean((finite[:, 0] + finite[:, 1]) / 2)
        
        return features
        
    except Exception as e:
        return None


def extract_user_tda_features_correct(user_df, user_id):
    """
    为单个用户提取正确的TDA特征
    使用时延嵌入重构相空间
    """
    # 问题3修复：增加最小阈值，确保点云足够大
    if len(user_df) < 30:  # 从20增加到30，确保嵌入后仍有足够点
        return None
    
    # 按时间排序
    user_df = user_df.sort_values('TransactionDT')
    
    # 问题1修复：降采样，限制最大点数
    if len(user_df) > 150:
        # 隔点采样，保留趋势但减少计算量
        step = len(user_df) // 100 + 1
        user_df = user_df.iloc[::step].copy()
        if len(user_df) < 30:  # 降采样后仍要足够点
            return None
    
    # 准备多变量时序信号
    signals = {}
    
    # 1. 金额序列（对数变换）
    amt_signal = np.log1p(user_df['TransactionAmt'].values)
    signals['amount'] = amt_signal
    
    # 2. 时间间隔序列
    time_diffs = np.diff(user_df['TransactionDT'].values, prepend=user_df['TransactionDT'].iloc[0])
    time_diffs = np.maximum(time_diffs, 1)  # 避免0
    signals['time_interval'] = np.log1p(time_diffs)
    
    # 3. 金额变化率
    if len(amt_signal) > 1:
        amt_diff = np.diff(amt_signal, prepend=amt_signal[0])
        signals['amount_change'] = amt_diff
    
    # 4. 累积金额（如果数据中有）
    # 问题2修复：用前向填充替代fillna(0)，避免虚假突变
    if 'C1' in user_df.columns:
        cum_values = user_df['C1'].fillna(method='ffill').fillna(0).values
        # 累积量应该是单调递增的，检查并修复
        for i in range(1, len(cum_values)):
            if cum_values[i] < cum_values[i-1]:
                cum_values[i] = cum_values[i-1]
        signals['cumulative'] = cum_values
    
    # 问题3修复：根据数据长度自适应调整嵌入参数
    n = len(user_df)
    if n < 50:
        # 短序列：小维度，小时延
        delays = {'amount': 1, 'time_interval': 1, 'amount_change': 1}
        dimensions = {'amount': 3, 'time_interval': 2, 'amount_change': 2}
    elif n < 100:
        # 中等序列
        delays = {'amount': 2, 'time_interval': 1, 'amount_change': 1}
        dimensions = {'amount': 3, 'time_interval': 3, 'amount_change': 3}
    else:
        # 长序列：标准参数
        delays = {'amount': 2, 'time_interval': 1, 'amount_change': 1, 'cumulative': 2}
        dimensions = {'amount': 4, 'time_interval': 3, 'amount_change': 3, 'cumulative': 3}
    
    # 构建点云
    point_cloud = takens_embedding_multivariate(signals, delays, dimensions)
    
    if point_cloud is None or len(point_cloud) < 10:
        return None
    
    # 计算持续同调特征
    tda_features = compute_persistence_features(point_cloud, max_dim=1)
    
    if tda_features is None:
        return None
    
    # 添加用户ID和统计信息
    tda_features['card1'] = user_id
    tda_features['n_points'] = len(point_cloud)
    tda_features['embedding_dim'] = point_cloud.shape[1]
    
    return tda_features


def extract_all_tda_features_correct(df, user_col='card1', batch_size=500):
    """
    为所有用户提取TDA特征（正确版本）
    """
    print(f"    Extracting TDA features (Time-Delay Embedding) by {user_col}...")
    
    all_features = []
    unique_users = df[user_col].unique()
    print(f"    Total unique users: {len(unique_users)}")
    
    total_batches = (len(unique_users) + batch_size - 1) // batch_size
    
    for batch_idx in range(total_batches):
        start_idx = batch_idx * batch_size
        end_idx = min((batch_idx + 1) * batch_size, len(unique_users))
        batch_users = unique_users[start_idx:end_idx]
        
        if batch_idx % 5 == 0:
            print(f"      Batch {batch_idx + 1}/{total_batches}")
        
        for user_id in batch_users:
            user_data = df[df[user_col] == user_id]
            
            features = extract_user_tda_features_correct(user_data, user_id)
            if features is not None:
                all_features.append(features)
        
        # 内存清理
        if (batch_idx + 1) % 3 == 0:
            gc.collect()
    
    if len(all_features) > 0:
        result_df = pd.DataFrame(all_features)
    else:
        result_df = pd.DataFrame({user_col: unique_users})
    
    print(f"    Extracted TDA features for {len(result_df)} users")
    return result_df


# ============================================================
# Standard Feature Engineering (No TDA)
# ============================================================

def frequency_encoding(df_train, df_test, cols):
    for col in cols:
        if col in df_train.columns:
            freq_map = df_train[col].value_counts().to_dict()
            df_train[f'{col}_freq'] = df_train[col].map(freq_map)
            df_test[f'{col}_freq'] = df_test[col].map(freq_map).fillna(1)
    return df_train, df_test


def target_encoding_smooth(train, test, col, target, smoothing=10):
    global_mean = target.mean()
    agg = train.groupby(col)[target.name].agg(['mean', 'count'])
    agg['smooth'] = (agg['count'] * agg['mean'] + smoothing * global_mean) / (agg['count'] + smoothing)
    train[f'{col}_target_enc'] = train[col].map(agg['smooth']).fillna(global_mean)
    test[f'{col}_target_enc'] = test[col].map(agg['smooth']).fillna(global_mean)
    return train, test


def add_time_features(df):
    df['TransactionDT_day'] = (df['TransactionDT'] // (24 * 60 * 60)) % 7
    df['TransactionDT_hour'] = (df['TransactionDT'] // (60 * 60)) % 24
    df['hour_sin'] = np.sin(2 * np.pi * df['TransactionDT_hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['TransactionDT_hour'] / 24)
    df['day_sin'] = np.sin(2 * np.pi * df['TransactionDT_day'] / 7)
    df['day_cos'] = np.cos(2 * np.pi * df['TransactionDT_day'] / 7)
    df['is_night'] = ((df['TransactionDT_hour'] >= 0) & (df['TransactionDT_hour'] < 6)).astype(int)
    df['is_weekend'] = (df['TransactionDT_day'] >= 5).astype(int)
    return df


def add_amount_features(df):
    df['TransactionAmt_log'] = np.log1p(df['TransactionAmt'])
    df['TransactionAmt_decimal'] = df['TransactionAmt'] % 1
    df['card1_amt_mean'] = df.groupby('card1')['TransactionAmt'].transform('mean')
    df['card1_amt_std'] = df.groupby('card1')['TransactionAmt'].transform('std').fillna(0)
    df['card1_amt_ratio'] = df['TransactionAmt'] / (df['card1_amt_mean'] + 1e-8)
    df['amt_percentile_in_card1'] = df.groupby('card1')['TransactionAmt'].rank(pct=True)
    df['is_integer_amt'] = (df['TransactionAmt_decimal'] == 0).astype(int)
    return df


def add_card_features(df):
    df['card_str'] = (df['card1'].astype(str) + '_' + 
                      df['card2'].astype(str) + '_' + 
                      df['card3'].astype(str) + '_' + 
                      df['card5'].astype(str))
    df['card_str_count'] = df.groupby('card_str')['TransactionID'].transform('count')
    df['addr_str'] = df['addr1'].astype(str) + '_' + df['addr2'].astype(str)
    return df


def add_velocity_features(df):
    df['card1_tx_count'] = df.groupby('card1')['TransactionID'].transform('count')
    df['card1_day_nunique'] = df.groupby('card1')['TransactionDT_day'].transform('nunique')
    df['card1_velocity'] = df['card1_tx_count'] / (df['card1_day_nunique'] + 1)
    df['tx_interval'] = df.groupby('card1')['TransactionDT'].diff().fillna(0)
    df['card1_tx_interval_mean'] = df.groupby('card1')['tx_interval'].transform('mean')
    df['is_rapid_tx'] = (df['tx_interval'] < 60).astype(int)
    return df


# ============================================================
# Main Pipeline
# ============================================================

print("\n[1/5] Loading data...")

train_transaction = pd.read_csv('train_transaction.csv')
train_identity = pd.read_csv('train_identity.csv')
test_transaction = pd.read_csv('test_transaction.csv')
test_identity = pd.read_csv('test_identity.csv')

print(f"  Train: {train_transaction.shape}, Test: {test_transaction.shape}")

print("\n[2/5] Merging data...")
train = train_transaction.merge(train_identity, on='TransactionID', how='left')
test = test_transaction.merge(test_identity, on='TransactionID', how='left')

y_train = train['isFraud'].copy()
train_id = train['TransactionID'].copy()
test_id = test['TransactionID'].copy()

print("\n[3/5] Feature engineering...")
train = add_time_features(train)
test = add_time_features(test)
train = add_amount_features(train)
test = add_amount_features(test)
train = add_card_features(train)
test = add_card_features(test)
train = add_velocity_features(train)
test = add_velocity_features(test)

# Clean memory
del train_transaction, train_identity, test_transaction, test_identity
gc.collect()

# ============================================================
# TDA Features (Correct Version with Time-Delay Embedding)
# ============================================================

if RIPSER_AVAILABLE:
    print("\n[4/5] Extracting TDA features (Time-Delay Embedding)...")
    tda_train = extract_all_tda_features_correct(train, user_col='card1', batch_size=500)
    tda_test = extract_all_tda_features_correct(test, user_col='card1', batch_size=500)
    
    print("\n  Merging TDA features...")
    train = train.merge(tda_train, on='card1', how='left')
    test = test.merge(tda_test, on='card1', how='left')
    
    tda_cols = [c for c in tda_train.columns if c not in ['card1']]
    for col in tda_cols:
        train[col] = train[col].fillna(0)
        test[col] = test[col].fillna(0)
    
    print(f"  TDA features added: {len(tda_cols)}")
    print(f"  TDA feature names: {tda_cols[:5]}...")
    
    del tda_train, tda_test
    gc.collect()
else:
    print("\n[4/5] Ripser not available, skipping TDA...")

# Encoding
print("\n[5/5] Encoding...")
cat_cols = ['card1', 'card2', 'card3', 'card5', 'addr1', 'addr2', 'P_emaildomain', 'R_emaildomain', 'DeviceInfo']
train, test = frequency_encoding(train, test, cat_cols)
train, test = target_encoding_smooth(train, test, 'card_str', y_train)

# Prepare features
train_features = train.drop(columns=['TransactionID', 'isFraud'])
test_features = test.drop(columns=['TransactionID'])

del train, test
gc.collect()

# Align columns
common_cols = list(set(train_features.columns) & set(test_features.columns))
common_cols.sort()
train_features = train_features[common_cols]
test_features = test_features[common_cols]

# Encode categoricals
categorical_cols = train_features.select_dtypes(include=['object']).columns.tolist()
for col in categorical_cols:
    le = LabelEncoder()
    combined = pd.concat([train_features[col], test_features[col]], axis=0).astype(str)
    le.fit(combined)
    train_features[col] = le.transform(train_features[col].astype(str))
    test_features[col] = le.transform(test_features[col].astype(str))

# Fill NaN
train_features = train_features.replace([np.inf, -np.inf], np.nan).fillna(-999)
test_features = test_features.replace([np.inf, -np.inf], np.nan).fillna(-999)

print(f"\n  Final feature count: {train_features.shape[1]}")
if RIPSER_AVAILABLE:
    tda_feature_names = [c for c in train_features.columns if any(x in c for x in ['H0_', 'H1_', 'persistence', 'entropy', 'embedding'])]
    print(f"  TDA features in model: {len(tda_feature_names)}")

# ============================================================
# Training
# ============================================================

print("\n" + "=" * 60)
print("Training XGBoost with GroupKFold...")
print("=" * 60)

xgb_params = {
    'objective': 'binary:logistic',
    'eval_metric': 'auc',
    'learning_rate': 0.01,
    'max_depth': 5,
    'subsample': 0.5,
    'colsample_bytree': 0.5,
    'tree_method': 'gpu_hist',
    'random_state': 42,
    'n_estimators': 5000,
    'reg_alpha': 8.0,
    'reg_lambda': 12.0,
    'min_child_weight': 15,
    'gamma': 0.5,
    'scale_pos_weight': 6,
    'predictor': 'gpu_predictor',
}

SEEDS = [42, 2023, 666, 888, 999]
N_FOLDS = 5

all_seed_scores = []
all_seed_test_preds = np.zeros((len(SEEDS), len(test_features)))

for seed_idx, seed in enumerate(SEEDS):
    print(f"\n  Seed {seed_idx + 1}/{len(SEEDS)}: {seed}")
    
    groups = train_features['card1'].values if 'card1' in train_features.columns else np.arange(len(train_features))
    gkf = GroupKFold(n_splits=N_FOLDS)
    
    xgb_params_seed = xgb_params.copy()
    xgb_params_seed['random_state'] = seed
    
    fold_scores = []
    oof_preds = np.zeros(len(train_features))
    seed_test_preds = np.zeros(len(test_features))
    
    for fold, (train_idx, val_idx) in enumerate(gkf.split(train_features, y_train, groups)):
        X_train_fold = train_features.iloc[train_idx]
        y_train_fold = y_train.iloc[train_idx]
        X_val_fold = train_features.iloc[val_idx]
        y_val_fold = y_train.iloc[val_idx]
        
        model = xgb.XGBClassifier(**xgb_params_seed)
        
        try:
            model.fit(X_train_fold, y_train_fold, eval_set=[(X_val_fold, y_val_fold)], verbose=False)
        except:
            model.fit(X_train_fold, y_train_fold, eval_set=[(X_val_fold, y_val_fold)], 
                     early_stopping_rounds=150, verbose=False)
        
        val_preds = model.predict_proba(X_val_fold)[:, 1]
        oof_preds[val_idx] = val_preds
        
        fold_test_preds = model.predict_proba(test_features)[:, 1]
        seed_test_preds += fold_test_preds / N_FOLDS
        
        fold_auc = roc_auc_score(y_val_fold, val_preds)
        fold_scores.append(fold_auc)
        
        print(f"    Fold {fold + 1} AUC: {fold_auc:.6f}")
    
    seed_cv_auc = roc_auc_score(y_train, oof_preds)
    all_seed_scores.append(seed_cv_auc)
    all_seed_test_preds[seed_idx] = seed_test_preds
    
    print(f"  Seed {seed} CV AUC: {seed_cv_auc:.6f}")

test_preds = all_seed_test_preds.mean(axis=0)

print(f"\n{'='*50}")
print(f"  FINAL RESULTS")
print(f"{'='*50}")
print(f"  Mean CV AUC: {np.mean(all_seed_scores):.6f}")
print(f"  Std CV AUC: {np.std(all_seed_scores):.6f}")
print(f"{'='*50}")

# Submission
submission = pd.DataFrame({'TransactionID': test_id, 'isFraud': test_preds})
submission.to_csv('submission_tda_correct.csv', index=False)

print(f"\n  Submission saved: submission_tda_correct.csv")
print("\n" + "=" * 60)
print("DONE!")
print("=" * 60)
