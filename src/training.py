import os
import joblib
import logging
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, log_loss

# Import standard models
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier, AdaBoostClassifier, HistGradientBoostingClassifier, VotingClassifier, StackingClassifier

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class ModelTrainer:
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.models = {}
        self.results = []
        self.best_model_name = None
        self.best_model = None
        self.best_params = None

    def initialize_models(self):
        """Initializes all baseline and advanced classifiers with dynamic imports for external libraries."""
        logger.info("Initializing 14 classification models...")
        
        # Baselines
        self.models['Logistic_Regression'] = LogisticRegression(max_iter=1000, random_state=self.random_state, class_weight='balanced')
        self.models['Naive_Bayes'] = GaussianNB()
        self.models['Decision_Tree'] = DecisionTreeClassifier(max_depth=10, random_state=self.random_state, class_weight='balanced')
        self.models['KNN'] = KNeighborsClassifier(n_neighbors=5, n_jobs=-1)
        self.models['SVM'] = SVC(probability=True, max_iter=5000, tol=1e-3, random_state=self.random_state, class_weight='balanced')
        
        # Advanced (scikit-learn native)
        self.models['Random_Forest'] = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=self.random_state, class_weight='balanced', n_jobs=-1)
        self.models['Extra_Trees'] = ExtraTreesClassifier(n_estimators=100, max_depth=10, random_state=self.random_state, class_weight='balanced', n_jobs=-1)
        self.models['Gradient_Boosting'] = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=self.random_state)
        self.models['AdaBoost'] = AdaBoostClassifier(n_estimators=100, random_state=self.random_state)
        self.models['Hist_Gradient_Boosting'] = HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1, random_state=self.random_state, class_weight='balanced')

        # External Gradient Boosters (with fallback)
        # XGBoost
        try:
            from xgboost import XGBClassifier
            self.models['XGBoost'] = XGBClassifier(
                n_estimators=100, learning_rate=0.1, max_depth=5,
                random_state=self.random_state,
                eval_metric='logloss', n_jobs=-1
            )
            logger.info("XGBoost loaded successfully.")
        except ImportError:
            logger.warning("XGBoost package not available. Falling back to HistGradientBoosting.")
            
        # LightGBM
        try:
            from lightgbm import LGBMClassifier
            self.models['LightGBM'] = LGBMClassifier(
                n_estimators=100, learning_rate=0.1, max_depth=5,
                random_state=self.random_state, class_weight='balanced',
                n_jobs=-1, verbose=-1
            )
            logger.info("LightGBM loaded successfully.")
        except ImportError:
            logger.warning("LightGBM package not available. Falling back to HistGradientBoosting.")
            
        # CatBoost
        try:
            from catboost import CatBoostClassifier
            self.models['CatBoost'] = CatBoostClassifier(
                iterations=100, learning_rate=0.1, depth=5,
                random_state=self.random_state, auto_class_weights='Balanced',
                verbose=0, thread_count=-1
            )
            logger.info("CatBoost loaded successfully.")
        except ImportError:
            logger.warning("CatBoost package not available. Falling back to HistGradientBoosting.")

    def add_ensembles(self):
        """Builds Voting and Stacking classifiers based on top-performing tree-based models."""
        logger.info("Building ensemble models...")
        
        # Select base estimators that exist and are high-performing
        candidate_estimators = [
            ('rf', self.models.get('Random_Forest')),
            ('hist_gb', self.models.get('Hist_Gradient_Boosting')),
        ]
        
        if 'LightGBM' in self.models:
            candidate_estimators.append(('lgb', self.models.get('LightGBM')))
        if 'XGBoost' in self.models:
            candidate_estimators.append(('xgb', self.models.get('XGBoost')))
        if 'CatBoost' in self.models:
            candidate_estimators.append(('cat', self.models.get('CatBoost')))
            
        logger.info(f"Selected estimators for ensembles: {[name for name, _ in candidate_estimators]}")
        
        # Voting Classifier (Soft voting)
        self.models['Voting_Classifier'] = VotingClassifier(
            estimators=candidate_estimators, voting='soft', n_jobs=-1
        )
        
        # Stacking Classifier (using Logistic Regression meta-learner)
        self.models['Stacking_Classifier'] = StackingClassifier(
            estimators=candidate_estimators,
            final_estimator=LogisticRegression(class_weight='balanced', max_iter=1000, random_state=self.random_state),
            n_jobs=-1
        )

    def train_and_evaluate(self, X_train, y_train, X_val, y_val, subsample_baseline=True):
        """Trains each classifier, evaluates on validation, and records performance metrics."""
        self.results = []
        
        for name, model in self.models.items():
            logger.info(f"--- Training {name} ---")
            
            # Subsample for extremely slow baseline models to prevent hanging (SVM, KNN, Gradient_Boosting, AdaBoost)
            if subsample_baseline and name in ['SVM', 'KNN', 'Gradient_Boosting', 'AdaBoost'] and len(X_train) > 10000:
                logger.info(f"Subsampling training set to 10,000 rows for baseline {name} to optimize compute...")
                idx_train = np.random.choice(len(X_train), 10000, replace=False)
                idx_val = np.random.choice(len(X_val), min(2000, len(X_val)), replace=False)
                X_tr, y_tr = X_train[idx_train] if isinstance(X_train, np.ndarray) else X_train.iloc[idx_train], y_train[idx_train]
                X_v, y_v = X_val[idx_val] if isinstance(X_val, np.ndarray) else X_val.iloc[idx_val], y_val[idx_val]
            else:
                X_tr, y_tr = X_train, y_train
                X_v, y_v = X_val, y_val
                
            try:
                # Fit model
                model.fit(X_tr, y_tr)
                
                # Predict
                preds = model.predict(X_v)
                
                # Predict Probability
                if hasattr(model, "predict_proba"):
                    probs = model.predict_proba(X_v)[:, 1]
                else:
                    # Decision function fallback for non-proba support (if any)
                    probs = model.decision_function(X_v)
                    probs = 1 / (1 + np.exp(-probs))  # Sigmoid scaling
                
                # Calculate metrics
                metrics = {
                    'Model': name,
                    'Accuracy': accuracy_score(y_v, preds),
                    'Precision': precision_score(y_v, preds, zero_division=0),
                    'Recall': recall_score(y_v, preds, zero_division=0),
                    'F1-Score': f1_score(y_v, preds, zero_division=0),
                    'ROC-AUC': roc_auc_score(y_v, probs),
                    'PR-AUC': average_precision_score(y_v, probs),
                    'Log_Loss': log_loss(y_v, probs)
                }
                
                self.results.append(metrics)
                logger.info(f"{name} Results: ROC-AUC={metrics['ROC-AUC']:.4f}, F1-Score={metrics['F1-Score']:.4f}, Accuracy={metrics['Accuracy']:.4f}")
                
            except Exception as e:
                logger.error(f"Error training {name}: {str(e)}")
                
        # Generate and display comparison dataframe
        results_df = pd.DataFrame(self.results).sort_values(by='ROC-AUC', ascending=False)
        logger.info("\n=== Model Comparison Table ===\n" + results_df.to_string(index=False))
        return results_df

    def tune_hyperparameters(self, X_train, y_train, model_name='LightGBM', n_iter=10, cv=3):
        """Performs Stratified CV RandomizedSearchCV tuning on target model."""
        logger.info(f"Beginning hyperparameter tuning for {model_name}...")
        
        model_to_tune = self.models.get(model_name)
        if model_to_tune is None:
            # Fallback to Hist_Gradient_Boosting if model does not exist
            model_name = 'Hist_Gradient_Boosting'
            model_to_tune = self.models.get(model_name)
            logger.warning(f"Requested model not available. Tuning {model_name} instead.")

        param_distributions = {}
        
        # Subsample data if extremely large to speed up tuning
        if len(X_train) > 40000:
            logger.info("Subsampling training data to 40,000 rows for hyperparameter tuning efficiency...")
            idx = np.random.choice(len(X_train), 40000, replace=False)
            X_tr = X_train[idx] if isinstance(X_train, np.ndarray) else X_train.iloc[idx]
            y_tr = y_train[idx]
        else:
            X_tr, y_tr = X_train, y_train

        # Setup parameter space based on model type
        if 'LightGBM' in model_name:
            param_distributions = {
                'n_estimators': [100, 200, 300],
                'learning_rate': [0.01, 0.05, 0.1, 0.15],
                'max_depth': [3, 5, 7, 9],
                'num_leaves': [15, 31, 63, 127],
                'min_child_samples': [10, 20, 50, 100],
                'subsample': [0.6, 0.8, 1.0],
                'colsample_bytree': [0.6, 0.8, 1.0]
            }
        elif 'XGBoost' in model_name:
            param_distributions = {
                'n_estimators': [100, 200, 300],
                'learning_rate': [0.01, 0.05, 0.1, 0.15],
                'max_depth': [3, 5, 7, 9],
                'subsample': [0.6, 0.8, 1.0],
                'colsample_bytree': [0.6, 0.8, 1.0],
                'min_child_weight': [1, 5, 10]
            }
        elif 'Hist_Gradient_Boosting' in model_name:
            param_distributions = {
                'max_iter': [100, 200, 300],
                'learning_rate': [0.01, 0.05, 0.1, 0.15],
                'max_depth': [3, 5, 7, 9],
                'max_leaf_nodes': [15, 31, 63, 127],
                'min_samples_leaf': [10, 20, 50, 100]
            }
        else:
            logger.warning(f"Hyperparameter tuning distribution not defined for {model_name}.")
            return model_to_tune

        skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=self.random_state)
        
        search = RandomizedSearchCV(
            estimator=model_to_tune,
            param_distributions=param_distributions,
            n_iter=n_iter,
            scoring='roc_auc',
            cv=skf,
            random_state=self.random_state,
            n_jobs=-1,
            verbose=1
        )
        
        search.fit(X_tr, y_tr)
        
        self.best_params = search.best_params_
        self.best_model = search.best_estimator_
        
        logger.info(f"Tuning complete! Best ROC-AUC: {search.best_score_:.4f}")
        logger.info(f"Best parameters: {self.best_params}")
        
        # Replace the model in self.models with tuned version
        self.models[f"{model_name}_Tuned"] = self.best_model
        return self.best_model

    def save_best_model(self, output_path):
        """Serializes the best model to the given file path."""
        # Find the model with the highest ROC-AUC in results
        if not self.results:
            raise ValueError("No models have been evaluated yet.")
            
        results_df = pd.DataFrame(self.results)
        best_row = results_df.sort_values(by='ROC-AUC', ascending=False).iloc[0]
        self.best_model_name = best_row['Model']
        
        # Check if we have a tuned model in our models dictionary
        tuned_name = f"{self.best_model_name}_Tuned"
        if tuned_name in self.models:
            self.best_model = self.models[tuned_name]
            self.best_model_name = tuned_name
            logger.info(f"Selecting tuned model as best model: {tuned_name}")
        else:
            self.best_model = self.models[self.best_model_name]
            logger.info(f"Selecting baseline model as best model: {self.best_model_name}")

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        joblib.dump(self.best_model, output_path)
        logger.info(f"Successfully saved {self.best_model_name} to {output_path}")
        return self.best_model_name, self.best_model

if __name__ == '__main__':
    print("ModelTrainer module defined.")
