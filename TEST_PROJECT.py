"""
Project Health Check & Verification Script
Runs comprehensive tests to ensure project is ready for GitHub upload
"""

import os
import sys
import importlib.util

print("=" * 70)
print("  CUSTOMER TRANSACTION PREDICTION - PROJECT HEALTH CHECK")
print("=" * 70)
print()

# Test counters
total_tests = 0
passed_tests = 0
failed_tests = 0

def test(description, condition, error_msg=""):
    """Run a test and track results"""
    global total_tests, passed_tests, failed_tests
    total_tests += 1
    if condition:
        print(f"✓ {description}")
        passed_tests += 1
        return True
    else:
        print(f"✗ {description}")
        if error_msg:
            print(f"  Error: {error_msg}")
        failed_tests += 1
        return False

# 1. File Structure Tests
print("[1/6] Testing File Structure...")
print("-" * 70)

test("README.md exists", os.path.exists("README.md"))
test("requirements.txt exists", os.path.exists("requirements.txt"))
test("run_pipeline.py exists", os.path.exists("run_pipeline.py"))
test("complete_missing_artifacts.py exists", os.path.exists("complete_missing_artifacts.py"))
test(".gitignore exists", os.path.exists(".gitignore"))
test("LICENSE exists", os.path.exists("LICENSE"))

print()

# 2. Directory Structure Tests
print("[2/6] Testing Directory Structure...")
print("-" * 70)

test("data/ directory exists", os.path.exists("data"))
test("data/raw/ directory exists", os.path.exists("data/raw"))
test("models/ directory exists", os.path.exists("models"))
test("src/ directory exists", os.path.exists("src"))
test("notebooks/ directory exists", os.path.exists("notebooks"))
test("reports/ directory exists", os.path.exists("reports"))
test("outputs/ directory exists", os.path.exists("outputs"))

print()

# 3. Model Artifacts Tests
print("[3/6] Testing Model Artifacts...")
print("-" * 70)

test("best_model.pkl exists", os.path.exists("models/best_model.pkl"))
test("scaler.pkl exists", os.path.exists("models/scaler.pkl"))
test("selected_features.pkl exists", os.path.exists("models/selected_features.pkl"))

print()

# 4. Source Code Tests
print("[4/6] Testing Source Code Modules...")
print("-" * 70)

modules_to_test = [
    ("preprocessing.py", "src/preprocessing.py"),
    ("training.py", "src/training.py"),
    ("evaluation.py", "src/evaluation.py"),
    ("inference.py", "src/inference.py"),
    ("reports_generator.py", "src/reports_generator.py")
]

for module_name, module_path in modules_to_test:
    if test(f"{module_name} exists", os.path.exists(module_path)):
        try:
            spec = importlib.util.spec_from_file_location(module_name.replace('.py', ''), module_path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            test(f"{module_name} imports successfully", True)
        except Exception as e:
            test(f"{module_name} imports successfully", False, str(e))

print()

# 5. Documentation Tests
print("[5/6] Testing Documentation...")
print("-" * 70)

test("Jupyter notebook exists", os.path.exists("notebooks/CustomerTransactionPrediction_Final.ipynb"))
test("Data Report PDF exists", os.path.exists("reports/Data_Report.pdf"))
test("Model Comparison PDF exists", os.path.exists("reports/Model_Comparison_Report.pdf"))
test("Challenges Report PDF exists", os.path.exists("reports/Challenges_Report.pdf"))
test("QUICKSTART.md exists", os.path.exists("QUICKSTART.md"))

print()

# 6. Inference Pipeline Test
print("[6/6] Testing Inference Pipeline...")
print("-" * 70)

try:
    sys.path.insert(0, 'src')
    from inference import InferencePipeline
    
    pipeline = InferencePipeline(
        model_path='models/best_model.pkl',
        scaler_path='models/scaler.pkl',
        selected_features_path='models/selected_features.pkl'
    )
    pipeline.load_pipeline()
    test("Inference pipeline loads successfully", True)
    test("Model loaded", pipeline.model is not None)
    test("Scaler loaded", pipeline.scaler is not None)
    test("Features loaded", pipeline.selected_features is not None)
except Exception as e:
    test("Inference pipeline loads successfully", False, str(e))

print()

# 7. File Size Check
print("[7/7] Checking File Sizes for GitHub Compatibility...")
print("-" * 70)

def get_file_size_mb(filepath):
    """Get file size in MB"""
    if os.path.exists(filepath):
        return os.path.getsize(filepath) / (1024 * 1024)
    return 0

csv_size = get_file_size_mb("data/raw/train.csv")
if csv_size > 0:
    if csv_size > 100:
        print(f"⚠ train.csv is {csv_size:.2f} MB (exceeds GitHub 100MB limit)")
        print("  → File is excluded via .gitignore")
        test("Large CSV properly excluded", "data/raw/train.csv" in open(".gitignore").read())
    else:
        test(f"train.csv size OK ({csv_size:.2f} MB)", True)
else:
    print("ℹ train.csv not found (will need to be downloaded separately)")

print()

# Final Report
print("=" * 70)
print("  TEST RESULTS")
print("=" * 70)
print(f"Total Tests:  {total_tests}")
print(f"Passed:       {passed_tests} ✓")
print(f"Failed:       {failed_tests} ✗")
print()

if failed_tests == 0:
    print("🎉 ALL TESTS PASSED - PROJECT IS READY FOR GITHUB!")
    print()
    print("Next steps:")
    print("1. Review SETUP_GITHUB.md for upload instructions")
    print("2. Run: git init")
    print("3. Run: git add .")
    print("4. Run: git commit -m 'Initial commit'")
    print("5. Run: git push -u origin main")
else:
    print("⚠ SOME TESTS FAILED - REVIEW ERRORS ABOVE")
    print()
    print("Fix the failed tests before uploading to GitHub.")

print("=" * 70)
