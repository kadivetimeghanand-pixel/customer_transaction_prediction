import os
import joblib
import logging
import pandas as pd
import numpy as np

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class InferencePipeline:
    def __init__(self, model_path, scaler_path=None, selected_features_path=None):
        self.model_path = model_path
        self.scaler_path = scaler_path
        self.selected_features_path = selected_features_path
        self.model = None
        self.scaler = None
        self.selected_features = None
        self.expected_features = [f"var_{i}" for i in range(200)]
        self.version = "1.0.0"

    def load_pipeline(self):
        """Loads serialized model, scaler, and selected features list."""
        logger.info(f"Loading inference pipeline (version={self.version})...")
        
        # Load Model
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model file not found at {self.model_path}")
        self.model = joblib.load(self.model_path)
        logger.info(f"Successfully loaded model from {self.model_path}")
        
        # Load Scaler if present
        if self.scaler_path and os.path.exists(self.scaler_path):
            self.scaler = joblib.load(self.scaler_path)
            logger.info("Scaler loaded successfully.")
            
        # Load Selected Features list if present
        if self.selected_features_path and os.path.exists(self.selected_features_path):
            self.selected_features = joblib.load(self.selected_features_path)
            logger.info(f"Loaded feature selection mask. Active count: {len(self.selected_features)}")
            
        return self

    def validate_schema(self, df):
        """Validates that input data conforms to the required schema."""
        logger.info("Validating input data schema...")
        
        # Check that it's a pandas DataFrame
        if not isinstance(df, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame.")
            
        # Check for missing feature columns
        missing_cols = [col for col in self.expected_features if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Input is missing the following required columns: {missing_cols}")
            
        # Check if ID_code is in column list (we should preserve it for indexing outputs, but drop it for modeling)
        if 'ID_code' not in df.columns:
            logger.warning("ID_code column missing. Predictions will be generated without individual customer keys.")
            
        logger.info("Schema validation passed.")

    def preprocess_input(self, df):
        """Preprocesses input DataFrame by aligning features, scaling, and applying feature masks."""
        self.validate_schema(df)
        
        # Extract features (exclude target if it happens to exist)
        features = df[self.expected_features].copy()
        
        # Apply Feature Selection mask if specified
        if self.selected_features is not None:
            features = features[self.selected_features]
            
        # Apply scaling if scaler is defined
        if self.scaler is not None:
            processed_array = self.scaler.transform(features)
        else:
            processed_array = features.values
            
        return processed_array

    def predict(self, df):
        """Generates binary predictions (0 or 1) and confidence scores for a given DataFrame."""
        if self.model is None:
            raise ValueError("Model is not loaded. Run load_pipeline() first.")
            
        try:
            processed_data = self.preprocess_input(df)
            
            # Predict labels
            predictions = self.model.predict(processed_data)
            
            # Predict probabilities
            if hasattr(self.model, "predict_proba"):
                probabilities = self.model.predict_proba(processed_data)[:, 1]
            else:
                # Decision function fallback
                decision = self.model.decision_function(processed_data)
                probabilities = 1 / (1 + np.exp(-decision))  # Sigmoid conversion
                
            return predictions, probabilities
            
        except Exception as e:
            logger.error(f"Error occurred during inference: {str(e)}")
            raise e

    def predict_batch(self, input_csv, output_csv):
        """Scores a raw batch dataset and exports predictions to a CSV file."""
        logger.info(f"Beginning batch inference from {input_csv}...")
        
        if not os.path.exists(input_csv):
            raise FileNotFoundError(f"Input batch file not found at {input_csv}")
            
        try:
            # Read input data
            df_input = pd.read_csv(input_csv)
            logger.info(f"Loaded batch file with {len(df_input)} rows.")
            
            # Run predictions
            preds, probs = self.predict(df_input)
            
            # Build output DataFrame
            df_output = pd.DataFrame()
            if 'ID_code' in df_input.columns:
                df_output['ID_code'] = df_input['ID_code']
            else:
                df_output['ID_code'] = [f"cust_{i}" for i in range(len(df_input))]
                
            df_output['predicted_class'] = preds
            df_output['transaction_probability'] = probs
            df_output['model_version'] = self.version
            
            # Ensure output directory exists
            os.makedirs(os.path.dirname(output_csv), exist_ok=True)
            df_output.to_csv(output_csv, index=False)
            logger.info(f"Batch prediction exported successfully to {output_csv}")
            return df_output
            
        except Exception as e:
            logger.error(f"Batch prediction failed: {str(e)}")
            raise e

if __name__ == '__main__':
    print("InferencePipeline module defined.")
