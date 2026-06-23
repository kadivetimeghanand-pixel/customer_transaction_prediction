# 📥 Dataset Download Instructions

## Why is the dataset not included?

The training dataset (`train.csv`) is **288 MB** which exceeds GitHub's **100 MB file size limit**. Therefore, it must be downloaded separately.

---

## 🔗 Download Options

### Option 1: Kaggle (Original Source)
1. Visit: [Santander Customer Transaction Prediction](https://www.kaggle.com/c/santander-customer-transaction-prediction/data)
2. Download `train.csv`
3. Place it in `data/raw/` directory

### Option 2: Direct Download
📦 [Download train.csv from Google Drive](#) *(Upload and add your link)*

---

## 📂 Installation Steps

```bash
# 1. Clone the repository
git clone https://github.com/kadivetimeghanand-pixel/customer_transaction_prediction.git
cd customer_transaction_prediction

# 2. Install dependencies
pip install -r requirements.txt

# 3. Create data directory (if not exists)
mkdir -p data/raw

# 4. Download train.csv and place it in data/raw/
# Use one of the download options above

# 5. Verify setup
python complete_missing_artifacts.py
```

---

## ✅ Verification

After downloading, verify your setup:

```bash
python -c "import os; assert os.path.exists('data/raw/train.csv'), 'train.csv not found!'; print('✓ Dataset found!')"
```

Expected output:
```
✓ Dataset found!
```

---

## 📊 Dataset Information

- **File Name:** `train.csv`
- **Size:** 288.14 MB
- **Records:** 200,000 customer transactions
- **Features:** 202 columns
  - `ID_code` - Unique customer identifier
  - `target` - Binary label (0 = No Transaction, 1 = Transaction)
  - `var_0` to `var_199` - 200 anonymized numerical features

---

## 🆘 Need Help?

If you encounter issues downloading the dataset:
1. Open an [Issue](https://github.com/kadivetimeghanand-pixel/customer_transaction_prediction/issues)
2. Contact the project maintainer
3. Check the [Kaggle competition page](https://www.kaggle.com/c/santander-customer-transaction-prediction) for alternative download methods

---

**Once downloaded, you're ready to run the complete pipeline!** 🚀
