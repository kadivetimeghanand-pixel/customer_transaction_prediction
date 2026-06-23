# 🚀 GitHub Upload Guide

## ⚠️ IMPORTANT: Large File Warning

Your project contains a **288MB CSV file** (`data/raw/train.csv`) which **exceeds GitHub's 100MB file size limit**.

---

## 📋 Options for Handling Large Files

### **Option 1: Use Git LFS (Recommended for Complete Upload)**

Git Large File Storage (LFS) allows you to track large files:

```bash
# Install Git LFS
git lfs install

# Track large files
git lfs track "data/raw/*.csv"
git lfs track "*.pkl"

# Add .gitattributes
git add .gitattributes

# Now proceed with normal git commands
git add .
git commit -m "Initial commit with LFS"
git push
```

### **Option 2: Exclude Large Data File (Recommended for Quick Upload)**

Upload without the large CSV file and provide download instructions:

1. **Update .gitignore:**
```bash
echo "data/raw/*.csv" >> .gitignore
```

2. **Add download instructions to README:**
   - Provide link to download train.csv from Kaggle or Google Drive
   - Users download separately after cloning

3. **Proceed with normal git upload**

### **Option 3: Upload to External Storage**

Store train.csv on:
- **Google Drive** - Share public link
- **Kaggle** - Dataset hosting
- **AWS S3** - Cloud storage
- **Dropbox** - File sharing

---

## ✅ Recommended Approach for Your Project

**Use Option 2** (Exclude large file):

```bash
# 1. Update .gitignore
echo "data/raw/train.csv" >> .gitignore

# 2. Initialize git
git init

# 3. Add all files (train.csv will be ignored)
git add .

# 4. First commit
git commit -m "Initial commit: Customer Transaction Prediction Framework"

# 5. Set main branch
git branch -M main

# 6. Add remote
git remote add origin https://github.com/kadivetimeghanand-pixel/customer_transaction_prediction.git

# 7. Push to GitHub
git push -u origin main
```

---

## 📊 Project Size Summary

| Component | Size | GitHub Compatible? |
|-----------|------|-------------------|
| **Total Project** | 291.52 MB | ⚠️ **Too Large** |
| **train.csv** | 288.14 MB | ❌ **Exceeds 100MB** |
| **Models** | ~0.02 MB | ✅ **OK** |
| **Code + Docs** | ~3.36 MB | ✅ **OK** |

**Without train.csv:** ~3.38 MB ✅ **GitHub Compatible**

---

## 🔧 Quick Upload Script

Copy and paste this in your terminal:

```bash
# Navigate to project
cd "d:\customer_transaction\CustomerTransactionPrediction"

# Exclude large CSV
echo "data/raw/train.csv" >> .gitignore

# Initialize git
git init

# Add files
git add .

# Commit
git commit -m "Initial commit: Customer Transaction Prediction - PRCP-1003"

# Create main branch
git branch -M main

# Add GitHub remote
git remote add origin https://github.com/kadivetimeghanand-pixel/customer_transaction_prediction.git

# Push to GitHub
git push -u origin main
```

---

## 📝 Data Download Instructions for README

Add this section to your README:

```markdown
## 📥 Dataset Setup

The training dataset (train.csv) is not included in this repository due to GitHub file size limits.

### Download Options:

1. **Original Dataset:**
   - Source: [Santander Customer Transaction Prediction](https://www.kaggle.com/c/santander-customer-transaction-prediction/data)
   - Download `train.csv` and place it in `data/raw/` directory

2. **Direct Link:**
   - [Download from Google Drive](#) (Upload your file and add link)

### After Downloading:
```bash
# Verify data is in correct location
ls data/raw/train.csv

# Run verification
python complete_missing_artifacts.py
```
```

---

## ✅ Pre-Upload Checklist

Before pushing to GitHub:

- [x] ✅ All Python modules working (`complete_missing_artifacts.py` passes)
- [x] ✅ Model files generated and tested
- [x] ✅ Jupyter notebook verified
- [x] ✅ PDF reports generated
- [x] ✅ Documentation complete
- [x] ✅ .gitignore created
- [x] ✅ LICENSE added
- [ ] ⚠️ Large files handled (choose option above)
- [ ] 📝 README updated with data download instructions
- [ ] 🔗 GitHub repository created

---

## 🎯 Final Steps

1. **Choose your large file strategy** (Recommended: Option 2)
2. **Update .gitignore** if excluding train.csv
3. **Run the upload script** above
4. **Update README** with data download instructions
5. **Test clone** from another location to verify

---

## 🆘 Troubleshooting

### Error: "File size exceeds GitHub's limit"
```bash
# Solution: Exclude the file
echo "data/raw/train.csv" >> .gitignore
git rm --cached data/raw/train.csv
git commit -m "Remove large CSV from tracking"
git push
```

### Error: "Remote already exists"
```bash
git remote remove origin
git remote add origin https://github.com/kadivetimeghanand-pixel/customer_transaction_prediction.git
```

### Error: "Permission denied"
- Make sure you've created the repository on GitHub first
- Verify your GitHub authentication (Personal Access Token or SSH key)

---

## ✨ You're Ready to Upload!

Choose your approach and run the commands. Your project will be live on GitHub in minutes! 🚀
