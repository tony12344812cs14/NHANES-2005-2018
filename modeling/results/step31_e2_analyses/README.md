# Step 31 主方法 TabPFN-EN 的結果與分析

主方法 **TabPFN-EN Rank Ensemble**（簡稱 **TabPFN-EN**）將 **TabPFN-3.5 Regressor** 的 PHQ-9 總分預測，與 **Elastic Net** 的 PHQ-9 ≥ 10
分類分數在每個測試週期內分別轉成排名，再以相同權重平均。並列分數取平均名次。

## 主結果

317 個 NHANES 特徵、33,498 人、七期 LOCO。每次留出一個完整 NHANES 週期，計算該期
AUROC、依 NHANES 檢查權重計算的加權 AUROC，以及用梯形法計算的 AUPRC，再對七期等權平均。

| 模型 | AUROC | 加權 AUROC | 梯形 AUPRC |
|---|---:|---:|---:|
| **TabPFN-EN** | **0.87791** | **0.88172** | **0.49139** |
| TabPFN-3.5 Regressor | 0.87617 | 0.88023 | 0.48695 |
| Elastic Net | 0.87365 | 0.87696 | 0.48089 |
| CatBoost | 0.87252 | 0.87713 | 0.48194 |
| XGBoost | 0.87107 | 0.87530 | 0.48035 |
| TabM | 0.87053 | 0.87453 | 0.47843 |
| kNN | 0.80166 | 0.80171 | 0.35129 |

TabPFN-EN 的結果取自 Step 30 Protocol B。六種單模型取自 Step 24 的比較表。TabPFN-EN 相對於單用 TabPFN 的
平均 AUROC 提升 **0.00174**（七期中六期較高，PSU 配對 bootstrap 95% CI [+0.00050, +0.00302]）。
[七模型總表](main_summary.csv) · [TabPFN-EN 與 TabPFN 逐期結果](main_folds.csv) · [Step 30 配對比較](../step30_tabpfn_ensemble/protocol_b_summary.csv)

## 與專案指定的 SOTA 比較

進度報告指定的文獻基準是 Dang 等人在 NHANES 2005–2018 的 Logistic Regression，補充表 9 報告
AUROC **0.793**（95% CI [0.785, 0.800]）。專案在 Protocol A 使用復現的 86 欄、36,259 人及
分層十折，對照該文獻分數。[Dang et al. (2024)](https://doi.org/10.1038/s41598-024-58427-7) · [補充表 9](https://static-content.springer.com/esm/art%3A10.1038%2Fs41598-024-58427-7/MediaObjects/41598_2024_58427_MOESM1_ESM.pdf)

| 模型 | AUROC | 梯形 AUPRC | AUROC 相對文獻 |
|---|---:|---:|---:|
| Dang et al. (2024) Logistic Regression | 0.793 | — | — |
| **TabPFN-EN** | **0.79576** | **0.32188** | **+0.00276** |
| TabPFN-3.5 Regressor | 0.79873 | 0.32868 | +0.00573 |

TabPFN-EN 的 AUROC 點估計比文獻高 **0.00276**，落在文獻報告的區間內。文獻分數屬於獨立報告的點估計，
可做數值對照，配對顯著性需以相同留出者的逐人預測另行檢驗。專案的兩個模型用同一組折，TabPFN-EN
相對單用 TabPFN 的配對 AUROC 差為 −0.00297（95% CI [−0.00463, −0.00144]）。317 欄七期 LOCO
屬於 Protocol B，主結果見上表。[文獻比較總表](sota_comparison.csv) · [Protocol A 逐折分數](../step30_tabpfn_ensemble/protocol_a_folds.csv)

## 分析對照

| 問題 | TabPFN-EN 結果 |
|---|---|
| 與進度報告指定的文獻基準比較 | [與專案指定的 SOTA 比較](#與專案指定的-sota-比較) |
| NHIS 與 KNHANES 代理欄位 | [外部資料的七期 LOCO](#外部資料的七期-loco) |
| 欠採樣、複製過採樣與 SMOTE（Step 20） | [類別不平衡](#類別不平衡) |
| 模型預測的特徵歸因（Step 21、22） | [TabPFN-EN 群組 SHAP](#tabpfn-en-群組-shap) |

## 分析基線

沿用 Step 30 的 Protocol B，留出完整 NHANES 週期，對 TabPFN-3.5 Regressor 和 Elastic Net 的測試分數
做週期內等權排名集成。TabPFN 原始預測來自 Step 24，本機重現使用 Step 27 的 Elastic Net 基線。相對
Step 30 使用的 Step 28 Elastic Net 預測，七期平均 AUROC 差為 −0.00000008，梯形 AUPRC 差為 −0.00000137。
[基線逐期核對](baseline_reproduction.csv)

## 外部資料的七期 LOCO

各外部資料方案沿用主結果的 **33,498 位 NHANES 受訪者與七個留出週期**。每折只用其餘六期擬合
TabPFN-EN 的兩個分支，兩個分支都加入相同的代理欄位，並對同一批受訪者與純 317 欄配對。
先按期計算指標，再對七期等權平均。各來源的代理模型用外部調查資料擬合後，為 NHANES 受訪者產生估計分數。

| 七期 LOCO 設定 | 欄位數 | AUROC | 加權 AUROC | 梯形 AUPRC | ΔAUROC | ΔAUPRC | AUROC 上升期數 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 純 NHANES TabPFN-EN | 317 | 0.877907 | 0.881717 | 0.491386 | — | — | — |
| 單加 NHIS 有氧活動不足 | 318 | 0.878018 | 0.881473 | 0.491920 | +0.000111 | +0.000534 | 4/7 |
| 單加 KNHANES 不吃早餐 | 318 | 0.878016 | 0.881556 | 0.492218 | +0.000109 | +0.000833 | 5/7 |
| 加入全套 KNHANES 代理欄位 | 331 | 0.877697 | 0.881179 | 0.490132 | −0.000211 | −0.001254 | 3/7 |

兩個單欄方案的平均 AUROC 和梯形 AUPRC 都微升，加權 AUROC 都下降。
以分層 PSU 配對 bootstrap 3,000 次估計 ΔAUROC，對兩個單欄候選做 Bonferroni 校正。NHIS 的校正後
95% 區間為 [−0.000235, +0.000452]，KNHANES 為 [−0.000216, +0.000444]。全套 KNHANES 欄位
原先單獨評估的 95% 區間為 [−0.000769, +0.000365]。三個區間都涵蓋零。

NHIS 有氧活動不足（`insufficient_aerobic_activity`）來自 2022 年成人調查，代理模型使用 44 個共同欄位。
KNHANES 不吃早餐（`kr_breakfast_skip`）和全套 14 個代理欄位沿用 Step 19，代理模型使用 KNHANES
2014、2016 與 NHANES 的 114 個共同欄位。兩個單欄候選均從前期實驗選出，七期結果提供同協定的回溯比較。
[NHIS 候選篩選](../step23_nhis_ablation/) · [KNHANES 候選篩選](knhanes_screen/development_summary.csv) · [KNHANES 代理模型](../step19_knhanes_proxy/)

前期 NHIS 的三期 TabPFN 預測逐人一致。七期 Elastic Net 在同一執行環境重擬合，先前三期使用的 NumPy
版本不同，AUROC 和 AUPRC 的最大絕對差分別為 0.0000011 和 0.0000062。
[單欄七期總表](external_single_loco_summary.csv) · [單欄逐期結果](external_single_loco_folds.csv)
· [KNHANES 全 14 欄總表](knhanes_summary.csv) · [全 14 欄逐期結果](knhanes_folds.csv)

## 類別不平衡

七期實驗固定 TabPFN 分支，對 Elastic Net 比較停用類別權重、把訓練陽性比例調至
25% 的隨機欠採樣、複製過採樣及 SMOTE。SMOTE 只對訓練折的 Elastic Net 編碼矩陣內插。另用相同
三個試跑週期測試兩個分支共同欠採樣及複製過採樣。TabPFN 的重抽樣保留受訪者原始的 PHQ-9 總分。
四種七期不平衡比較及兩種三期不平衡比較，各自以分層 PSU 配對 bootstrap 3,000 次並做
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

## TabPFN-EN 群組 SHAP

把 317 欄按調查模組和衍生欄位意義歸入七群。每期抽 16 位留出受訪者、4 個訓練
參考列，分組置換並重算兩個模型的集成分數。對置換列的排名以該期保存的未置換預測作為固定參照，
因此解釋單位是 0–1 的 TabPFN-EN 排名分數。逐期核對加總誤差、再推論分數與保存分數的誤差，以及兩組
背景抽樣的重要性排名相關。
七期共解釋 112 人。健康、功能與睡眠組在七期均居首，七期平均絕對 SHAP 為 0.18266，其次是病史與
慢性病組（0.07997）、人口與資源組（0.07232）。重算的 TabPFN-EN 排名分數與保存分數最大差為 0.00050。
此分析以七個特徵群組呈現歸因，涵蓋完整 317 欄。[群組總表](shap_group_summary.csv) · [逐期核對](shap_fold_checks.csv)

![TabPFN-EN 七期特徵群組 SHAP](shap_group_importance.png)

## 重現結果

在專案根目錄執行。模型分析使用已保存的 Step 24–27 基線與 NHIS 預測
（`$NHANES_WORK/modeling/`，預設為 `outputs/modeling/`）。需要重新推論的實驗使用相同的
TabPFN-3.5 權重及 `tabpfn==9.2.0`。

```bash
python -m nhanes.e2_analysis main-results
python -m nhanes.e2_analysis external-loco
python -m nhanes.e2_analysis knhanes
python -m nhanes.e2_analysis imbalance
python -m nhanes.e2_analysis imbalance-both
python -m nhanes.e2_shap
```
