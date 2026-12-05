# Step 22 原始 TabPFN-3.5 Regressor 的 SHAP

已備妥 permutation SHAP 程式。正式執行需要 Step 8 的 `step8_bundle/data.csv.gz` 和 `step8_bundle/columns.json`，其中包含原始 86 個特徵及十折分組。等取得這兩個檔案後，會在此目錄產生特徵重要性、逐折檢查與 SHAP 圖。

執行方式見[建模紀錄](../../README.md#step-22-原始-tabpfn-35-regressor-的-shap)。[SHAP 程式](../../../nhanes/tabpfn_shap.py)
