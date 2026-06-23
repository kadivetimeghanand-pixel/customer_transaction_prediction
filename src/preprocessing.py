import os
import logging
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif, mutual_info_classif, SelectFromModel
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class Preprocessor:
    def __init__(self, data_path=None):
        self.data_path = data_path
        self.df = None
        self.X = None
        self.y = None
        self.scaler = StandardScaler()
        self.pca = None
        self.selected_features = None
        
    def load_data(self, data_path=None):
        """Loads dataset from the specified path."""
        path = data_path or self.data_path
        if not path:
            raise ValueError("No data path provided.")
        logger.info(f"Loading data from {path}...")
        self.df = pd.read_csv(path)
        logger.info(f"Loaded dataset with shape: {self.df.shape}")
        return self.df
        
    def inspect_data(self):
        """Performs full dataset inspection and returns a statistics dictionary."""
        if self.df is None:
            raise ValueError("Dataset not loaded. Run load_data() first.")
        
        logger.info("Performing dataset inspection...")
        report = {}
        
        # Datatypes
        report['dtypes'] = self.df.dtypes.value_counts().to_dict()
        
        # Missing values
        report['missing'] = self.df.isnull().sum().sum()
        
        # Duplicates
        report['duplicates'] = self.df.duplicated().sum()
        
        # Unique IDs
        if 'ID_code' in self.df.columns:
            report['unique_ids'] = self.df['ID_code'].nunique()
            report['id_is_unique'] = report['unique_ids'] == len(self.df)
        
        # Target distribution
        if 'target' in self.df.columns:
            report['target_distribution'] = self.df['target'].value_counts().to_dict()
            report['imbalance_ratio'] = self.df['target'].value_counts(normalize=True).to_dict()
            
        logger.info(f"Inspection Summary: Missing={report['missing']}, Duplicates={report['duplicates']}, ID Unique={report.get('id_is_unique', 'N/A')}")
        return report

    def clean_data(self):
        """Handles missing values, duplicate rows, and processes ID_code and target columns."""
        if self.df is None:
            raise ValueError("Dataset not loaded.")
            
        logger.info("Cleaning dataset...")
        
        # Remove duplicate rows if any
        initial_rows = len(self.df)
        self.df = self.df.drop_duplicates()
        dropped_dups = initial_rows - len(self.df)
        if dropped_dups > 0:
            logger.info(f"Dropped {dropped_dups} duplicate rows.")
            
        # Target column check
        if 'target' not in self.df.columns:
            raise ValueError("Target column 'target' not found in dataset.")
            
        # Extract features and target
        self.y = self.df['target'].values
        
        # ID_code removal - Keep track of it but exclude from features.
        # ID_code is a unique identifier (string) that does not provide generalizable numeric signal.
        # Including it will cause models to overfit or error out.
        if 'ID_code' in self.df.columns:
            logger.info("Removing 'ID_code' column from modeling features (unique identifier).")
            self.X = self.df.drop(columns=['ID_code', 'target'])
        else:
            self.X = self.df.drop(columns=['target'])
            
        logger.info(f"Data split into X (features) shape: {self.X.shape} and y (target) shape: {self.y.shape}")
        return self.X, self.y

    def detect_outliers_iqr(self, df_features, threshold=1.5):
        """Detects outliers using IQR method for each feature."""
        logger.info("Detecting outliers using IQR...")
        outliers_dict = {}
        for col in df_features.columns:
            Q1 = df_features[col].quantile(0.25)
            Q3 = df_features[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - threshold * IQR
            upper_bound = Q3 + threshold * IQR
            outliers = df_features[(df_features[col] < lower_bound) | (df_features[col] > upper_bound)]
            if len(outliers) > 0:
                outliers_dict[col] = len(outliers)
        total_outliers = sum(outliers_dict.values())
        logger.info(f"IQR detected total outlier count across all features: {total_outliers}")
        return outliers_dict

    def detect_outliers_zscore(self, df_features, threshold=3.0):
        """Detects outliers using Z-Score method for each feature."""
        logger.info("Detecting outliers using Z-score...")
        outliers_dict = {}
        for col in df_features.columns:
            mean = df_features[col].mean()
            std = df_features[col].std()
            if std == 0:
                continue
            z_scores = (df_features[col] - mean) / std
            outliers = df_features[np.abs(z_scores) > threshold]
            if len(outliers) > 0:
                outliers_dict[col] = len(outliers)
        total_outliers = sum(outliers_dict.values())
        logger.info(f"Z-score detected total outlier count across all features: {total_outliers}")
        return outliers_dict

    def detect_outliers_isolation_forest(self, df_features, contamination=0.01, random_state=42):
        """Detects outliers using Isolation Forest on a subset or full dataset."""
        logger.info("Detecting outliers using Isolation Forest...")
        # To speed up, we fit on a sample of 20,000 if dataset is large, then predict on full
        if len(df_features) > 20000:
            sample = df_features.sample(20000, random_state=random_state)
        else:
            sample = df_features
        iso = IsolationForest(contamination=contamination, random_state=random_state, n_jobs=-1)
        iso.fit(sample)
        preds = iso.predict(df_features)
        outliers_count = np.sum(preds == -1)
        logger.info(f"Isolation Forest flagged {outliers_count} rows as outliers (contamination={contamination}).")
        return preds

    def treat_outliers_capping(self, df_features, threshold=1.5):
        """Caps outliers at lower and upper bounds defined by IQR (Winzoring)."""
        logger.info("Treating outliers by capping (Winsorization) at 1.5 IQR bounds...")
        df_capped = df_features.copy()
        for col in df_capped.columns:
            Q1 = df_capped[col].quantile(0.25)
            Q3 = df_capped[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - threshold * IQR
            upper_bound = Q3 + threshold * IQR
            df_capped[col] = np.clip(df_capped[col], lower_bound, upper_bound)
        return df_capped

    def split_and_scale(self, X, y, test_size=0.2, random_state=42):
        """Splits data into train and validation sets, and scales variables."""
        logger.info(f"Splitting data with test_size={test_size} (Stratified)...")
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        logger.info("Scaling features using StandardScaler...")
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)
        
        # Return both dataframe versions and scaled array versions
        return X_train, X_val, X_train_scaled, X_val_scaled, y_train, y_val

    def select_features_variance(self, X_train, threshold=0.01):
        """Applies variance thresholding feature selection."""
        logger.info(f"Applying Variance Threshold feature selection (threshold={threshold})...")
        selector = VarianceThreshold(threshold=threshold)
        selector.fit(X_train)
        selected_cols = X_train.columns[selector.get_support()]
        logger.info(f"Variance threshold kept {len(selected_cols)} / {X_train.shape[1]} features.")
        return selected_cols

    def select_features_anova(self, X_train, y_train, k=100):
        """Selects top K features using ANOVA F-value test."""
        logger.info(f"Selecting top {k} features using ANOVA F-value...")
        selector = SelectKBest(score_func=f_classif, k=k)
        selector.fit(X_train, y_train)
        selected_cols = X_train.columns[selector.get_support()]
        logger.info(f"ANOVA selection kept {len(selected_cols)} features.")
        return selected_cols

    def select_features_mutual_info(self, X_train, y_train, k=100, random_state=42):
        """Selects top K features using Mutual Information."""
        logger.info(f"Selecting top {k} features using Mutual Information (subsampled for speed)...")
        # Subsample to speed up calculation for large datasets
        if len(X_train) > 10000:
            idx = np.random.choice(len(X_train), 10000, replace=False)
            X_sub = X_train.iloc[idx]
            y_sub = y_train[idx]
        else:
            X_sub = X_train
            y_sub = y_train
            
        selector = SelectKBest(score_func=lambda X, y: mutual_info_classif(X, y, random_state=random_state), k=k)
        selector.fit(X_sub, y_sub)
        selected_cols = X_train.columns[selector.get_support()]
        logger.info(f"Mutual Info selection kept {len(selected_cols)} features.")
        return selected_cols

    def select_features_l1(self, X_train_scaled, y_train, feature_names, C=0.05):
        """Selects features using L1 (Lasso) regularized logistic regression."""
        logger.info(f"Selecting features using L1 Logistic Regression (C={C})...")
        # Subsample for speed
        if len(X_train_scaled) > 30000:
            idx = np.random.choice(len(X_train_scaled), 30000, replace=False)
            X_sub = X_train_scaled[idx]
            y_sub = y_train[idx]
        else:
            X_sub = X_train_scaled
            y_sub = y_train
            
        lr = LogisticRegression(penalty='l1', C=C, solver='liblinear', random_state=42)
        selector = SelectFromModel(lr, prefit=False)
        selector.fit(X_sub, y_sub)
        selected_indices = selector.get_support()
        selected_cols = np.array(feature_names)[selected_indices]
        logger.info(f"L1 regularization kept {len(selected_cols)} / {len(feature_names)} features.")
        return selected_cols

    def select_features_importance(self, X_train, y_train, threshold="median"):
        """Selects features based on Random Forest feature importances."""
        logger.info("Selecting features using Random Forest importance...")
        # Subsample for speed
        if len(X_train) > 20000:
            X_sub = X_train.sample(20000, random_state=42)
            y_sub = y_train[X_sub.index]
        else:
            X_sub = X_train
            y_sub = y_train
            
        rf = RandomForestClassifier(n_estimators=50, max_depth=10, random_state=42, n_jobs=-1)
        selector = SelectFromModel(rf, threshold=threshold)
        selector.fit(X_sub, y_sub)
        selected_cols = X_train.columns[selector.get_support()]
        logger.info(f"Forest importance kept {len(selected_cols)} / {X_train.shape[1]} features.")
        return selected_cols

    def apply_pca(self, X_train_scaled, X_val_scaled, n_components=0.90):
        """Applies Principal Component Analysis (PCA) to scaled data."""
        logger.info(f"Applying PCA to explain {n_components * 100}% of variance...")
        self.pca = PCA(n_components=n_components, random_state=42)
        X_train_pca = self.pca.fit_transform(X_train_scaled)
        X_val_pca = self.pca.transform(X_val_scaled)
        logger.info(f"PCA reduced dimensions from {X_train_scaled.shape[1]} to {X_train_pca.shape[1]}.")
        return X_train_pca, X_val_pca

    def balance_data(self, X_train, y_train, method='smote', random_state=42):
        """Balances minority and majority classes using imbalanced-learn."""
        logger.info(f"Balancing data using method: {method}...")
        
        # Check if imblearn is available
        try:
            from imblearn.over_sampling import SMOTE, ADASYN
            from imblearn.combine import SMOTEENN
        except ImportError:
            logger.warning("imbalanced-learn package not available. Returning original data.")
            return X_train, y_train

        # Due to huge dataset size (200k rows), balancing full dataset takes massive memory/time.
        # Subsample training data to 40k rows for synthetic generation if too large.
        if len(X_train) > 40000:
            logger.info("Subsampling training data to 40,000 rows prior to synthetic oversampling to avoid OOM.")
            if isinstance(X_train, pd.DataFrame):
                df_temp = X_train.copy()
                df_temp['target'] = y_train
                df_sub = df_temp.groupby('target', group_keys=False).apply(lambda x: x.sample(min(len(x), 20000), random_state=random_state))
                y_sub = df_sub['target'].values
                X_sub = df_sub.drop(columns=['target'])
            else:
                # Array handling
                neg_idx = np.where(y_train == 0)[0]
                pos_idx = np.where(y_train == 1)[0]
                sub_neg = np.random.choice(neg_idx, min(len(neg_idx), 20000), replace=False)
                sub_pos = np.random.choice(pos_idx, min(len(pos_idx), 20000), replace=False)
                idx = np.concatenate([sub_neg, sub_pos])
                X_sub = X_train[idx]
                y_sub = y_train[idx]
        else:
            X_sub = X_train
            y_sub = y_train

        if method == 'smote':
            sampler = SMOTE(random_state=random_state)
        elif method == 'adasyn':
            sampler = ADASYN(random_state=random_state)
        elif method == 'smoteenn':
            sampler = SMOTEENN(random_state=random_state)
        else:
            logger.warning(f"Unknown method '{method}'. Returning original data.")
            return X_train, y_train

        X_res, y_res = sampler.fit_resample(X_sub, y_sub)
        logger.info(f"Oversampling complete. Balanced shape: {X_res.shape}, Target distribution: {pd.Series(y_res).value_counts().to_dict()}")
        return X_res, y_res

# Helper script verification
if __name__ == '__main__':
    print("Preprocessor module defined.")
