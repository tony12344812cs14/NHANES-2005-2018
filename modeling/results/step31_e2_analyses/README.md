# Step 31 主方法 TabPFN-EN 的結果與分析

## TabPFN-EN 方法論

**TabPFN-EN Rank Ensemble** 將 PHQ-9 症狀嚴重度迴歸與陽性分類結合，用 NHANES 的健康檢查、
問卷及生活型態特徵預測 **PHQ-9 ≥ 10**。PHQ-9 九題用於建立兩個分支的訓練目標與評估標記。

1. **切分資料。** 主分析使用 33,498 位受訪者與 317 個特徵。以七期留一週期交叉驗證
   （leave-one-cycle-out, LOCO），每次以六期建立兩個模型的訓練資料，再預測留出的一期。
2. **TabPFN-3.5 Regressor。** 沿用預訓練權重，以訓練折的特徵與 **PHQ-9 總分（0–27）**作為
   上下文。以每位受訪者的預測分布平均值作為分數，保留訓練目標中的嚴重度資訊。
   [TabPFN 實作](../../../nhanes/tabpfn_loco.py)
3. **Elastic Net。** 以 **PHQ-9 ≥ 10** 為二元訓練目標，使用 L1 與 L2 混合正則化
   （`C=0.01`、`l1_ratio=0.5`）及平衡類別權重。數值插補、標準化及類別的 one-hot 編碼均在
   訓練折擬合，再套用到留出折。模型輸出陽性分數。[Elastic Net 與集成實作](../../../nhanes/e2_analysis.py)
4. **等權排名集成。** 在同一留出折內，將兩個分支的分數各自由低到高排名，並列取平均名次。
   每位受訪者的最終分數是兩個名次的平均。轉成排名使兩個不同尺度的分數可以等權結合，
   最終分數表示受訪者在該折的相對排序。[Step 30 集成程式](../../step30_tabpfn_ensemble.ipynb)

$$
s_i = \frac{r_{\mathrm{TabPFN},i} + r_{\mathrm{Elastic\ Net},i}}{2}
$$

主分析以留出週期的最終分數與 PHQ-9 ≥ 10 標記計算 AUROC、以 NHANES 檢查權重計算的加權 AUROC，
及梯形 AUPRC，再將七期指標等權平均。文獻對照沿用相同的排名集成，在 paper1 的 86 欄分層十折中
按折計算分數。

## 317 欄與 paper1 86 欄的七期比較

沿用 Step 3 的 paper1 特徵編碼，比較 TabPFN-EN 使用我們的 317 欄及 paper1 的 86 欄時的表現。
兩組使用相同的 **33,498 位 NHANES 受訪者**、PHQ-9 ≥ 10 標記與七個 LOCO 留出週期。每次用
其餘六期訓練模型，並沿用相同的集成方式。317 欄結果取自主結果逐期表，86 欄結果用
Step 3 的特徵表重跑。[Step 3 的 86 欄資料](../step3_paper1/FullData_rm_dl_bt.csv)

| 測試週期 | 我們的 317 欄 AUROC | paper1 的 86 欄 AUROC | 差值（317 − 86） |
|---|---:|---:|---:|
| 2005–06 | 0.89707 | 0.80333 | +0.09374 |
| 2007–08 | 0.88258 | 0.81002 | +0.07256 |
| 2009–10 | 0.87016 | 0.79039 | +0.07976 |
| 2011–12 | 0.87393 | 0.82353 | +0.05040 |
| 2013–14 | 0.87170 | 0.79418 | +0.07752 |
| 2015–16 | 0.88206 | 0.80027 | +0.08179 |
| 2017–18 | 0.86786 | 0.78524 | +0.08262 |
| **七期平均** | **0.87791** | **0.80100** | **+0.07691** |

317 欄在 7/7 期的 AUROC 較高，平均差為 **+0.07691**。差值以未四捨五入的分數計算。
[逐期比較 CSV](feature_set_loco.csv) · [317 欄逐期來源](main_folds.csv)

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
| Logistic Regression | 0.86182 | 0.86530 | 0.46252 |
| kNN | 0.80166 | 0.80171 | 0.35129 |

TabPFN-EN 的結果取自 Step 30 Protocol B。六種既有單模型取自 Step 24。Logistic Regression 使用 L2 正則化
（`C=1.0`）、`newton-cholesky` 求解器及平衡類別權重。每折沿用 Elastic Net 的編碼、插補和標準化程序，
並在訓練折擬合前處理。TabPFN-EN 相對於單用 TabPFN 的平均 AUROC 提升 **0.00174**（七期中六期較高，
PSU 配對 bootstrap 95% CI [+0.00050, +0.00302]）。
[八模型總表](main_summary.csv) · [TabPFN-EN、TabPFN 與 Logistic Regression 逐期結果](main_folds.csv) · [Step 30 配對比較](../step30_tabpfn_ensemble/protocol_b_summary.csv)

## 與專案指定的 SOTA 比較

進度報告指定的文獻基準是 Dang 等人在 NHANES 2005–2018 的 Logistic Regression，補充表 9 報告
AUROC **0.793**（95% CI [0.785, 0.800]）。專案在 Protocol A 使用復現的 86 欄、36,259 人及
分層十折，對照該文獻分數。[Dang et al. (2024)](https://doi.org/10.1038/s41598-024-58427-7) · [補充表 9](https://static-content.springer.com/esm/art%3A10.1038%2Fs41598-024-58427-7/MediaObjects/41598_2024_58427_MOESM1_ESM.pdf)

| 模型 | AUROC | 梯形 AUPRC | AUROC 相對文獻 |
|---|---:|---:|---:|
| Dang et al. (2024) Logistic Regression | 0.793 | — | — |
| **TabPFN-EN** | **0.79576** | **0.32188** | **+0.00276** |

TabPFN-EN 的 AUROC 點估計比文獻高 **0.00276**，落在文獻報告的區間內。文獻分數屬於獨立報告的點估計，
可做數值對照，配對顯著性需以相同留出者的逐人預測另行檢驗。[文獻比較總表](sota_comparison.csv)

## 分析對照

| 問題 | TabPFN-EN 結果 |
|---|---|
| 與進度報告指定的文獻基準比較 | [與專案指定的 SOTA 比較](#與專案指定的-sota-比較) |
| NHIS 與 KNHANES 代理欄位 | [外部資料的七期 LOCO](#外部資料的七期-loco) |
| 欠採樣、複製過採樣與 SMOTE（Step 20） | [類別不平衡](#類別不平衡) |
| 模型應用於懷孕者（Step 14） | [懷孕者次群體分析](#懷孕者次群體分析) |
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
| 同時加入 NHIS 有氧活動不足與 KNHANES 不吃早餐 | 319 | 0.878112 | 0.881238 | 0.491694 | +0.000205 | +0.000309 | 4/7 |

雙欄方案的平均 AUROC 在三種外部資料設定中最高，梯形 AUPRC 低於兩個單欄方案。相對純 317 欄，
雙欄方案的加權 AUROC 下降 0.000479。以分層 PSU 配對 bootstrap 3,000 次估計 ΔAUROC，並對三種
外部資料設定做 Bonferroni 校正。NHIS 單欄、KNHANES 單欄和雙欄的校正後 95% 區間分別為
[−0.000253, +0.000474]、[−0.000228, +0.000459] 和 [−0.000311, +0.000749]，三個區間都涵蓋零。
[外部資料七期總表](external_loco_summary.csv) · [逐期配對結果](external_loco_folds.csv)

NHIS 有氧活動不足（`insufficient_aerobic_activity`）來自 2022 年成人調查，代理模型使用 44 個共同欄位。
KNHANES 不吃早餐（`kr_breakfast_skip`）沿用 Step 19，代理模型使用 KNHANES
2014、2016 與 NHANES 的 114 個共同欄位。兩個單欄候選均從前期實驗選出，七期結果提供同協定的回溯比較。
[NHIS 候選篩選](../step23_nhis_ablation/) · [KNHANES 候選篩選](knhanes_screen/development_summary.csv) · [KNHANES 代理模型](../step19_knhanes_proxy/)

前期 NHIS 的三期 TabPFN 預測逐人一致。七期 Elastic Net 在同一執行環境重擬合，先前三期使用的 NumPy
版本不同，AUROC 和 AUPRC 的最大絕對差分別為 0.0000011 和 0.0000062。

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


共同欠採樣三期都降低 AUROC。只在 Elastic Net 過採樣的 AUROC 差很小，校正後區間涵蓋零。

## 懷孕者次群體分析

沿用 Step 14 的 317 欄與 NHANES 懷孕者族群，共 630 位檢查時懷孕的 20–44 歲受訪者，其中
51 位 PHQ-9 ≥ 10。每期留出同一批懷孕者，分別用其餘六期的一般分析族群、加入懷孕者的混合族群、
以及懷孕者專屬族群擬合 TabPFN-EN。三種模型使用同一套 TabPFN 與 Elastic Net 設定。
一般模型另以原始留出週期的排名分數，評估一般分析族群中 6,733 位 20–44 歲女性。

主要指標為週期內 AUROC，只比較同一期的陽性與陰性，並按配對數加權。另呈現各期排名轉成百分位後的
合併 AUROC 與梯形 AUPRC。區間來自依週期及類別分層的受訪者 bootstrap（2,000 次），三種懷孕者
設定共用相同重抽樣。2005–06 佔 309 位懷孕者與 23 位陽性，各期最少只有 2 位陽性。

| TabPFN-EN 訓練與測試設定 | 人數（陽性） | 週期內 AUROC（95% CI） | 合併 AUROC | 合併梯形 AUPRC |
|---|---:|---:|---:|---:|
| 一般族群訓練 → 懷孕者 | 630（51） | **0.84124** [0.76088, 0.90633] | 0.83274 | 0.38506 |
| 一般族群加懷孕者訓練 → 懷孕者 | 630（51） | 0.83786 [0.75763, 0.90507] | 0.83090 | 0.37517 |
| 只用懷孕者訓練 → 懷孕者 | 630（51） | 0.73911 [0.65230, 0.82254] | 0.77156 | 0.22931 |
| 一般族群訓練 → 一般分析族群的 20–44 歲女性 | 6,733（731） | 0.84472 [0.82899, 0.85977] | 0.84429 | 0.47498 |

同一批懷孕者中，相對於一般模型，加入懷孕者訓練的週期內 ΔAUROC 為 **−0.00338**（95% CI
[−0.00826, +0.00107]），只用懷孕者訓練為 **−0.10213**（95% CI [−0.16189, −0.04524]）。
只用懷孕者的模型每折有 321–585 位訓練者和 28–49 位陽性。分組結果反映這兩個不同大小的測試樣本，
一般模型在兩個群體的 AUROC 點估計接近，懷孕者的區間較寬。
[懷孕者總表](pregnant_summary.csv) · [逐期結果與訓練樣本數](pregnant_folds.csv) · [配對差值](pregnant_paired.csv)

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
python -m nhanes.e2_analysis logistic-loco
python -m nhanes.e2_analysis main-results
python -m nhanes.e2_feature_loco --paper1-csv modeling/results/step3_paper1/FullData_rm_dl_bt.csv
python -m nhanes.e2_analysis external-loco
python -m nhanes.e2_analysis imbalance
python -m nhanes.e2_analysis imbalance-both
python -m nhanes.e2_pregnant
python -m nhanes.e2_shap
```

懷孕者分析的特徵表由 `NHANES_COHORT=pregnant` 執行 `pipeline/build_features.ipynb` 產生。
