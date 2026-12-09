# Step 31 主方法 E2 的結果與分析

主方法 E2 將 **TabPFN-3.5 Regressor** 的 PHQ-9 總分預測，與 **Elastic Net** 的 PHQ-9 ≥ 10
分類分數在每個測試週期內分別轉成排名，再以相同權重平均。並列分數取平均名次。

## 主結果

317 個 NHANES 特徵、33,498 人、七期 LOCO。每次留出一個完整 NHANES 週期，計算該期
AUROC、依 NHANES 檢查權重計算的加權 AUROC，以及用梯形法計算的 AUPRC，再對七期等權平均。

| 模型 | AUROC | 加權 AUROC | 梯形 AUPRC |
|---|---:|---:|---:|
| **E2** | **0.87791** | **0.88172** | **0.49139** |
| TabPFN-3.5 Regressor | 0.87617 | 0.88023 | 0.48695 |
| Elastic Net | 0.87365 | 0.87696 | 0.48089 |
| CatBoost | 0.87252 | 0.87713 | 0.48194 |
| XGBoost | 0.87107 | 0.87530 | 0.48035 |
| TabM | 0.87053 | 0.87453 | 0.47843 |
| kNN | 0.80166 | 0.80171 | 0.35129 |

E2 的結果取自 Step 30 Protocol B。六種單模型取自 Step 24 的比較表。E2 相對於單用 TabPFN 的
平均 AUROC 提升 **0.00174**（七期中六期較高，PSU 配對 bootstrap 95% CI [+0.00050, +0.00302]）。
[七模型總表](main_summary.csv) · [E2 與 TabPFN 逐期結果](main_folds.csv) · [Step 30 配對比較](../step30_tabpfn_ensemble/protocol_b_summary.csv)

## 分析對照

| 問題 | E2 結果 |
|---|---|
| 加入 NHIS 有氧活動不足，及再加其他代理欄位（Step 25、26） | [NHIS 外部資料](#nhis-外部資料) |
| 加入 KNHANES 代理欄位與逐欄篩選（Step 19） | [KNHANES 外部資料](#knhanes-外部資料) |
| 欠採樣、複製過採樣與 SMOTE（Step 20） | [類別不平衡](#類別不平衡) |
| 模型預測的特徵歸因（Step 21、22） | [E2 群組 SHAP](#e2-群組-shap) |

## 分析基線

沿用 Step 30 的 Protocol B，留出完整 NHANES 週期，對 TabPFN-3.5 Regressor 和 Elastic Net 的測試分數
做週期內等權排名集成。TabPFN 原始預測來自 Step 24，本機重現使用 Step 27 的 Elastic Net 基線。相對
Step 30 使用的 Step 28 Elastic Net 預測，七期平均 AUROC 差為 −0.00000008，梯形 AUPRC 差為 −0.00000137。
[基線逐期核對](baseline_reproduction.csv)

## NHIS 外部資料

沿用 Step 25、26 的 2005–06、2011–12 與 2017–18 三個留出週期。兩個模型都加入 NHIS 代理欄位，分別比較單加有氧活動
不足、再加社交活動困難、再加因費用延誤就醫。兩個模型使用相同的欄位和受訪者。

| 三期 E2 設定 | AUROC | 加權 AUROC | 梯形 AUPRC | 相對單加有氧的 ΔAUROC | 相對單加有氧的 ΔAUPRC |
|---|---:|---:|---:|---:|---:|
| 純 317 欄 | 0.879619 | 0.883273 | 0.477921 | — | — |
| 單加有氧活動不足 | 0.879611 | 0.883025 | 0.478073 | — | — |
| 再加社交活動困難 | 0.879609 | 0.882811 | 0.475071 | −0.000003 | −0.003002 |
| 再加因費用延誤就醫 | 0.879169 | 0.882337 | 0.472557 | −0.000442 | −0.005516 |

單加有氧的梯形 AUPRC 比純 317 欄高 0.000153，AUROC 差值接近零。再加任一欄都讓 AUPRC 下降。
以純 317 欄及單加有氧為對照時，各組 AUROC 差值的校正後 95% 區間皆涵蓋零。
[對照純 317 欄的總表](external_summary.csv) · [逐期結果](external_folds.csv) · [對照單加有氧的總表](external_vs_aerobic_summary.csv) · [逐期結果](external_vs_aerobic_folds.csv)

## KNHANES 外部資料

沿用 Step 19 的 14 個代理模型。每個代理模型在 KNHANES 2014、2016 年用 114 個共同欄位
學習，再為 NHANES 受訪者產生估計值。用 GitHub 的代理分數檔與 33,498 位 NHANES 受訪者逐一對齊後，
在 E2 的兩個分支都加入相同 14 欄，比較純 317 欄 E2 和 331 欄 E2 的七期 LOCO。
以工作區的兩個 KNHANES 原始檔和 Step 19 記錄的樹數重建代理分數，與 GitHub 檔案在原始尺度的最大差為
0.00000762。[Step 19 代理分數與模型設定](../step19_knhanes_proxy/)

| 七期 LOCO | AUROC | 加權 AUROC | 梯形 AUPRC |
|---|---:|---:|---:|
| E2，317 欄 | 0.87791 | 0.88172 | 0.49139 |
| E2，317 欄加 14 個 KNHANES 代理欄 | 0.87770 | 0.88118 | 0.49013 |
| 平均差值 | −0.00021 | −0.00054 | −0.00125 |

七期中有三期 AUROC 上升。平均 AUROC 差值的分層 PSU 配對 bootstrap 95% 區間為
[−0.00077, +0.00037]。這組 KNHANES 代理欄位在 E2 上的平均表現略低，AUROC 差值區間涵蓋零。
[總表](knhanes_summary.csv) · [逐期配對結果](knhanes_folds.csv)

### 逐欄篩選

先在 2011–12 對 14 個代理欄位逐一加入兩個 E2 分支。依 AUROC 增益取前四名，
在 2015–16 複驗。每期均只用該期以前的 NHANES 訓練，並用相同訓練資料的純 317 欄 E2 作對照。
兩期 AUROC 均增加、平均梯形 AUPRC 持平或上升的欄位列為合格，若至少兩欄合格也在這兩期測其前兩名的
組合。按兩期平均 ΔAUROC 選定一個合格方案，若無合格方案，則鎖定排名最高者作探索性確認。最後以
2017–18 測試鎖定的方案，並以分層 PSU 配對 bootstrap 3,000 次估計 AUROC 差值區間。
KNHANES 代理模型固定使用 2014、2016 年資料，因此 2011–12 與 2015–16 的 NHANES 分數用於回溯式篩選。

兩期均通過門檻的三欄為不吃早餐、外食頻率與輪班工作，平均 ΔAUROC 分別為 +0.00064、+0.00060、
+0.00054。不吃早餐與外食頻率合併後，2011–12 的 AUROC 與梯形 AUPRC 分別下降 0.00065、0.00460。
依開發期排名鎖定單加不吃早餐（`kr_breakfast_skip`），兩個模型分支各使用 318 欄。
[14 欄初篩](knhanes_screen/screen.csv) · [開發期排名](knhanes_screen/development_summary.csv) · [開發期逐期結果](knhanes_screen/development_folds.csv)

| 2017–18 留出測試，4,779 人 | AUROC | 加權 AUROC | 梯形 AUPRC |
|---|---:|---:|---:|
| 純 317 欄 E2 | 0.86785 | 0.86633 | 0.42396 |
| 加入 14 個 KNHANES 欄位 | 0.86718 | 0.86466 | 0.42309 |
| 單加不吃早餐 | 0.86798 | 0.86580 | 0.42466 |
| 單加不吃早餐相對純 317 欄的差值 | +0.00012 | −0.00053 | +0.00070 |

單加不吃早餐在同一留出週期的三項分數都高於全加 14 欄。相對純 317 欄的 AUROC 差值 95% 區間為
[−0.00034, +0.00063]，加權 AUROC 略降。`kr_breakfast_skip` 保留為精簡的 KNHANES 外部資料實驗，
主結果仍採純 317 欄 E2。[留出期總表與區間](knhanes_screen/confirmation_summary.csv) · [留出期配對結果](knhanes_screen/confirmation_folds.csv)

## 類別不平衡

七期實驗固定 TabPFN 分支，對 Elastic Net 比較停用類別權重、把訓練陽性比例調至
25% 的隨機欠採樣、複製過採樣及 SMOTE。SMOTE 只對訓練折的 Elastic Net 編碼矩陣內插。另用相同
三個試跑週期測試兩個分支共同欠採樣及複製過採樣。TabPFN 的重抽樣保留受訪者原始的 PHQ-9 總分。
NHIS 的兩組外部資料比較、四種七期不平衡比較及兩種三期不平衡比較，各自以分層 PSU 配對 bootstrap 3,000 次並做
Bonferroni 校正，報告 AUROC 差值區間。
[七期類別不平衡總表](imbalance_summary.csv) · [三期雙分支總表](imbalance_both_summary.csv)

| 調整方式 | 比較期數 | ΔAUROC | ΔAUPRC |
|---|---:|---:|---:|
| Elastic Net 停用類別權重 | 7 | −0.00140 | −0.00200 |
| Elastic Net 欠採樣 | 7 | −0.00269 | −0.00618 |
| Elastic Net 複製過採樣 | 7 | +0.00002 | +0.00050 |
| Elastic Net SMOTE | 7 | −0.00081 | −0.00018 |
| 兩個分支共同欠採樣 | 3 | −0.00245 | −0.00738 |
| 兩個分支共同複製過採樣 | 3 | −0.00042 | −0.00092 |

共同欠採樣三期都降低 AUROC。只在 Elastic Net 過採樣的 AUROC 差很小，校正後區間涵蓋零。

## E2 群組 SHAP

把 317 欄按調查模組和衍生欄位意義歸入七群。每期抽 16 位留出受訪者、4 個訓練
參考列，分組置換並重算兩個模型的集成分數。對置換列的排名以該期保存的未置換預測作為固定參照，
因此解釋單位是 0–1 的 E2 排名分數。逐期核對加總誤差、再推論分數與保存分數的誤差，以及兩組
背景抽樣的重要性排名相關。
七期共解釋 112 人。健康、功能與睡眠組在七期均居首，七期平均絕對 SHAP 為 0.18266，其次是病史與
慢性病組（0.07997）、人口與資源組（0.07232）。重算的 E2 排名分數與保存分數最大差為 0.00050。
此分析以七個特徵群組呈現歸因，涵蓋完整 317 欄。[群組總表](shap_group_summary.csv) · [逐期核對](shap_fold_checks.csv)

![E2 七期特徵群組 SHAP](shap_group_importance.png)

## 重現結果

在專案根目錄執行。模型分析使用已保存的 Step 24–27 基線與 NHIS 預測
（`$NHANES_WORK/modeling/`，預設為 `outputs/modeling/`）。需要重新推論的實驗使用相同的
TabPFN-3.5 權重及 `tabpfn==9.2.0`。

```bash
python -m nhanes.e2_analysis main-results
python -m nhanes.e2_analysis external
python -m nhanes.e2_analysis knhanes
python -m nhanes.e2_knhanes_screen
python -m nhanes.e2_analysis imbalance
python -m nhanes.e2_analysis imbalance-both
python -m nhanes.e2_shap
```
