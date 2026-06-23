import os
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, precision_recall_curve, confusion_matrix, classification_report, roc_auc_score
from sklearn.inspection import permutation_importance

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class Evaluator:
    def __init__(self, output_dir=None):
        self.output_dir = output_dir or r"d:\customer_transaction\CustomerTransactionPrediction\outputs\figures"
        os.makedirs(self.output_dir, exist_ok=True)
        # Apply standard clean styling
        sns.set_theme(style="whitegrid")
        plt.rcParams['figure.figsize'] = (10, 6)

    def plot_roc_curve(self, y_val, probs, model_name="Best Model"):
        """Plots the ROC-AUC Curve and saves it as a figure."""
        logger.info(f"Plotting ROC Curve for {model_name}...")
        fpr, tpr, _ = roc_curve(y_val, probs)
        roc_auc = roc_auc_score(y_val, probs)
        
        plt.figure()
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.4f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'Receiver Operating Characteristic (ROC) - {model_name}')
        plt.legend(loc="lower right")
        
        file_path = os.path.join(self.output_dir, "roc_curve.png")
        plt.savefig(file_path, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Saved ROC curve to {file_path}")
        return file_path

    def plot_pr_curve(self, y_val, probs, model_name="Best Model"):
        """Plots the Precision-Recall Curve and saves it as a figure."""
        logger.info(f"Plotting PR Curve for {model_name}...")
        precision, recall, _ = precision_recall_curve(y_val, probs)
        
        plt.figure()
        plt.plot(recall, precision, color='blue', lw=2, label='Precision-Recall curve')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title(f'Precision-Recall Curve - {model_name}')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.legend(loc="lower left")
        
        file_path = os.path.join(self.output_dir, "pr_curve.png")
        plt.savefig(file_path, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Saved PR curve to {file_path}")
        return file_path

    def plot_confusion_matrix(self, y_val, preds, model_name="Best Model"):
        """Plots and saves the Confusion Matrix heatmap."""
        logger.info(f"Plotting Confusion Matrix for {model_name}...")
        cm = confusion_matrix(y_val, preds)
        
        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                    xticklabels=['No Trans (0)', 'Trans (1)'],
                    yticklabels=['No Trans (0)', 'Trans (1)'])
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.title(f'Confusion Matrix - {model_name}')
        
        file_path = os.path.join(self.output_dir, "confusion_matrix.png")
        plt.savefig(file_path, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Saved Confusion Matrix to {file_path}")
        return file_path

    def plot_feature_importance(self, model, feature_names, top_n=20):
        """Extracts and plots Gini feature importance from tree-based estimators."""
        logger.info("Extracting feature importances from model...")
        
        # Determine how to extract importances
        importance = None
        if hasattr(model, 'feature_importances_'):
            importance = model.feature_importances_
        elif hasattr(model, 'coef_'):
            importance = np.abs(model.coef_[0])
        elif hasattr(model, 'final_estimator') and hasattr(model.final_estimator, 'coef_'):
            # Stacking fallback
            importance = np.abs(model.final_estimator.coef_[0])
            
        if importance is None:
            logger.warning("Model does not support direct feature importances or coefficients.")
            return None

        feat_imp = pd.Series(importance, index=feature_names)
        top_feats = feat_imp.nlargest(top_n)
        
        plt.figure(figsize=(10, 8))
        sns.barplot(x=top_feats.values, y=top_feats.index, palette="viridis")
        plt.xlabel('Relative Importance')
        plt.ylabel('Features')
        plt.title(f'Top {top_n} Feature Importances')
        
        file_path = os.path.join(self.output_dir, "feature_importance.png")
        plt.savefig(file_path, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Saved Feature Importance plot to {file_path}")
        return top_feats

    def plot_permutation_importance(self, model, X_val, y_val, feature_names, top_n=20):
        """Computes and plots Permutation Feature Importance on Validation set."""
        logger.info("Computing Permutation Feature Importance on validation set (subsampled)...")
        # Subsample for compute speed
        if len(X_val) > 2000:
            idx = np.random.choice(len(X_val), 2000, replace=False)
            X_sub = X_val[idx] if isinstance(X_val, np.ndarray) else X_val.iloc[idx]
            y_sub = y_val[idx]
        else:
            X_sub = X_val
            y_sub = y_val
            
        r = permutation_importance(model, X_sub, y_sub, n_repeats=5, random_state=42, n_jobs=-1)
        
        # Compile into a Series
        perm_imp = pd.Series(r.importances_mean, index=feature_names)
        top_perm = perm_imp.nlargest(top_n)
        
        plt.figure(figsize=(10, 8))
        sns.barplot(x=top_perm.values, y=top_perm.index, palette="mako")
        plt.xlabel('Permutation Importance Mean (Drop in ROC-AUC)')
        plt.ylabel('Features')
        plt.title(f'Top {top_n} Permutation Feature Importances')
        
        file_path = os.path.join(self.output_dir, "permutation_importance.png")
        plt.savefig(file_path, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Saved Permutation Importance plot to {file_path}")
        return top_perm

    def run_shap_analysis(self, model, X_train, X_val, feature_names):
        """Performs SHAP (SHapley Additive exPlanations) analysis."""
        logger.info("Attempting SHAP analysis...")
        try:
            import shap
            
            # Subsample for speed
            if len(X_val) > 500:
                idx_v = np.random.choice(len(X_val), 500, replace=False)
                X_v_sub = X_val[idx_v]
            else:
                X_v_sub = X_val
                
            if len(X_train) > 1000:
                idx_t = np.random.choice(len(X_train), 1000, replace=False)
                X_t_sub = X_train[idx_t]
            else:
                X_t_sub = X_train

            # Convert to DataFrame if arrays
            if isinstance(X_v_sub, np.ndarray):
                X_v_df = pd.DataFrame(X_v_sub, columns=feature_names)
                X_t_df = pd.DataFrame(X_t_sub, columns=feature_names)
            else:
                X_v_df = X_v_sub
                X_t_df = X_t_sub
                
            # Initialize Explainer
            # TreeExplainer for trees, KernelExplainer or Explainer for general
            try:
                explainer = shap.Explainer(model, X_t_df)
                shap_values = explainer(X_v_df)
            except Exception:
                # Fallback to TreeExplainer
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(X_v_df)
                if isinstance(shap_values, list) and len(shap_values) > 1:
                    # For binary classification, take positive class values
                    shap_values = shap_values[1]

            # Generate and save SHAP Summary Plot
            plt.figure()
            shap.summary_plot(shap_values, X_v_df, show=False)
            file_path = os.path.join(self.output_dir, "shap_summary.png")
            plt.savefig(file_path, dpi=300, bbox_inches='tight')
            plt.close()
            logger.info(f"Saved SHAP summary plot to {file_path}")
            
            return file_path
        except ImportError:
            logger.warning("SHAP library not installed. Skipping SHAP analysis.")
            return None
        except Exception as e:
            logger.error(f"Error generating SHAP: {str(e)}")
            return None

    def run_lime_analysis(self, model, X_train, X_val, feature_names, instance_idx=0):
        """Performs LIME (Local Interpretable Model-agnostic Explanations) analysis."""
        logger.info(f"Attempting LIME analysis on instance {instance_idx}...")
        try:
            import lime
            import lime.lime_tabular
            
            # Convert arrays to DataFrames/arrays as required by LIME
            if isinstance(X_train, pd.DataFrame):
                X_tr = X_train.values
                X_v = X_val.values
            else:
                X_tr = X_train
                X_v = X_val
                
            explainer = lime.lime_tabular.LimeTabularExplainer(
                training_data=X_tr,
                feature_names=feature_names,
                class_names=['No Transaction', 'Transaction'],
                mode='classification',
                random_state=42
            )
            
            exp = explainer.explain_instance(
                data_row=X_v[instance_idx],
                predict_fn=model.predict_proba,
                num_features=10
            )
            
            file_path = os.path.join(self.output_dir, f"lime_explanation_inst_{instance_idx}.html")
            exp.save_to_file(file_path)
            logger.info(f"Saved LIME explanation HTML to {file_path}")
            
            # Save visual explanation as PNG
            fig = exp.as_pyplot_figure()
            fig_path = os.path.join(self.output_dir, f"lime_explanation_inst_{instance_idx}.png")
            plt.savefig(fig_path, dpi=300, bbox_inches='tight')
            plt.close()
            logger.info(f"Saved LIME explanation plot to {fig_path}")
            
            return fig_path
        except ImportError:
            logger.warning("LIME library not installed. Skipping LIME analysis.")
            return None
        except Exception as e:
            logger.error(f"Error generating LIME: {str(e)}")
            return None

if __name__ == '__main__':
    print("Evaluator module defined.")
