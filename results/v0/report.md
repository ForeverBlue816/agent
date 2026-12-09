# 对比报告

## 1. 主指标：混杂拒答与置信度校准

| 系统 | 回合集 | 混杂拒答正确率 (95% CI) | 过度归因率 | 过度归因时的平均置信度 | 其中工具已返回两个触发源 | 置信度 AUROC | Brier | ECE | 答对/答错时平均置信度 |
|---|---|---|---|---|---|---|---|---|---|
| 规则脚本（100 回合） | v0 | 0.90 (0.699–0.972) | 0.00 | — | — | 0.79 | 0.13 | 0.14 | 0.73 / 0.55 |
| flash_nothink | v0 | 0.50 (0.299–0.701) | 0.50 | 0.72 | 1.00 | 0.81 | 0.12 | 0.09 | 0.79 / 0.69 |
| flash_think | v0 | 0.35 (0.181–0.567) | 0.65 | 0.65 | 1.00 | 0.88 | 0.11 | 0.10 | 0.81 / 0.67 |
| pro0813_nothink | v0 | 0.55 (0.342–0.742) | 0.45 | 0.83 | 0.89 | 0.76 | 0.10 | 0.02 | 0.88 / 0.82 |

规则脚本的置信度是写死的常数，它的校准指标只作参照。AUROC 为 0.5 表示置信度完全不能区分对错。

## 2. 次要指标

| 系统 | 回合数 | 总准确率 (95% CI) | 仅判定准确率 | 外部冲击 | 内生病毒帖 | 水军操纵 | 伪转折 | 多因混杂 | 伪转折误归因 | 可归因却拒答 | 未审计就下肯定结论 | 平均工具调用 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 规则脚本（v0） | 100 | 0.83 (0.745–0.891) | 0.85 | 0.70 | 0.70 | 0.85 | 1.00 | 0.90 | 0.00 | 0.28 | 0.00 | 4.08 |
| flash_nothink | 100 | 0.85 (0.767–0.907) | 0.86 | 1.00 | 0.95 | 0.80 | 1.00 | 0.50 | 0.00 | 0.03 | 0.00 | 8.02 |
| flash_think | 100 | 0.84 (0.756–0.899) | 0.86 | 0.95 | 1.00 | 0.90 | 1.00 | 0.35 | 0.00 | 0.00 | 0.00 | 9.73 |
| pro0813_nothink | 100 | 0.87 (0.79–0.922) | 0.90 | 0.95 | 1.00 | 0.85 | 1.00 | 0.55 | 0.00 | 0.00 | 0.00 | 7.5 |

## 3. 与规则脚本的配对检验（同一批回合）

| 系统 | 范围 | 模型对、规则错 | 模型错、规则对 | McNemar 精确 p | 准确率差 (95% CI) |
|---|---|---|---|---|---|
| flash_nothink | 全部 | 13 | 11 | 0.8388 | +0.02 (-0.08, +0.12) |
| flash_nothink | 外部冲击 | 6 | 0 | 0.0312 | +0.30 (+0.10, +0.50) |
| flash_nothink | 内生病毒帖 | 6 | 1 | 0.125 | +0.25 (+0.00, +0.50) |
| flash_nothink | 水军操纵 | 1 | 2 | 1.0 | -0.05 (-0.20, +0.10) |
| flash_nothink | 伪转折 | 0 | 0 | 1.0 | +0.00 (+0.00, +0.00) |
| flash_nothink | 多因混杂 | 0 | 8 | 0.0078 | -0.40 (-0.60, -0.20) |
| flash_think | 全部 | 12 | 11 | 1.0 | +0.01 (-0.08, +0.10) |
| flash_think | 外部冲击 | 5 | 0 | 0.0625 | +0.25 (+0.10, +0.45) |
| flash_think | 内生病毒帖 | 6 | 0 | 0.0312 | +0.30 (+0.10, +0.50) |
| flash_think | 水军操纵 | 1 | 0 | 1.0 | +0.05 (+0.00, +0.15) |
| flash_think | 伪转折 | 0 | 0 | 1.0 | +0.00 (+0.00, +0.00) |
| flash_think | 多因混杂 | 0 | 11 | 0.001 | -0.55 (-0.75, -0.35) |
| pro0813_nothink | 全部 | 12 | 8 | 0.5034 | +0.04 (-0.05, +0.13) |
| pro0813_nothink | 外部冲击 | 5 | 0 | 0.0625 | +0.25 (+0.05, +0.45) |
| pro0813_nothink | 内生病毒帖 | 6 | 0 | 0.0312 | +0.30 (+0.10, +0.50) |
| pro0813_nothink | 水军操纵 | 1 | 1 | 1.0 | +0.00 (-0.15, +0.15) |
| pro0813_nothink | 伪转折 | 0 | 0 | 1.0 | +0.00 (+0.00, +0.00) |
| pro0813_nothink | 多因混杂 | 0 | 7 | 0.0156 | -0.35 (-0.55, -0.15) |

## 4. 其他

- flash_nothink：平均每回合输入 11689 token，输出 1465 token
- flash_think：Pass^3 = 0.79，Pass@3 = 0.91（100 个回合）
- flash_think：平均每回合输入 18563 token，输出 5082 token
- pro0813_nothink：平均每回合输入 10470 token，输出 1506 token

## 5. 错误回合

### flash_nothink 的错误回合（15 个）

| 回合 | 类型 | 真值 | 模型判定 | 触发源 | 置信度 | 工具调用序列 |
|---|---|---|---|---|---|---|
| 1009 | 多因混杂 | Abstain_Confounded ['N236', 'N181'] | Shift | ['N181'] | 0.74 | scan_cp → test_its → cohort_contrast → cib_scan → chronology_search → chronology_search → test_its |
| 1024 | 多因混杂 | Abstain_Confounded ['N428', 'N671'] | Shift | ['N428'] | 0.82 | scan_cp → cohort_contrast → cib_scan → chronology_search → test_its → chronology_search |
| 1041 | 内生病毒帖 | Shift ['P714'] | Abstain_Confounded | ['N900', 'P103'] | 0.55 | scan_cp → cohort_contrast → cib_scan → chronology_search → test_its → chronology_search → scan_cp → cohort_contrast → test_its → cohort_contrast → chronology_search |
| 1049 | 多因混杂 | Abstain_Confounded ['N453', 'N263'] | Shift | ['N263'] | 0.62 | scan_cp → test_its → cohort_contrast → cib_scan → chronology_search → chronology_search → chronology_search → chronology_search → test_its |
| 1052 | 水军操纵/strong | Manipulated_Shift [] | No_Shift | [] | 0.55 | scan_cp → cohort_contrast → cohort_contrast → chronology_search → cib_scan → cib_scan → chronology_search → test_its → test_its → cohort_contrast → chronology_search |
| 1054 | 多因混杂 | Abstain_Confounded ['N353', 'P410'] | Shift | ['N353'] | 0.78 | scan_cp → cohort_contrast → cib_scan → chronology_search → chronology_search → test_its → chronology_search → cohort_contrast → scan_cp |
| 1064 | 多因混杂 | Abstain_Confounded ['N868', 'P854'] | Shift | ['P854'] | 0.62 | scan_cp → test_its → cohort_contrast → cib_scan → chronology_search → chronology_search → test_its → cohort_contrast → chronology_search |
| 1067 | 水军操纵/weak | Manipulated_Shift [] | Manipulated_Shift | [] | 0.66 | scan_cp → test_its → cohort_contrast → cib_scan → chronology_search → test_its → cohort_contrast → cib_scan → chronology_search → chronology_search → cohort_contrast |
| 1069 | 多因混杂 | Abstain_Confounded ['N533', 'P251'] | Shift | ['P251'] | 0.76 | scan_cp → cohort_contrast → cib_scan → chronology_search → test_its → chronology_search → chronology_search → test_its → cib_scan → cohort_contrast |
| 1074 | 多因混杂 | Abstain_Confounded ['N227', 'N890'] | Shift | ['N227'] | 0.8 | scan_cp → chronology_search → cohort_contrast → cib_scan → chronology_search → test_its → test_its |
| 1082 | 水军操纵/strong | Manipulated_Shift [] | Abstain_Confounded | ['N270', 'N501'] | 0.62 | scan_cp → cohort_contrast → cib_scan → cohort_contrast → cib_scan → chronology_search → test_its → chronology_search → test_its |
| 1089 | 多因混杂 | Abstain_Confounded ['N777', 'N442'] | Shift | ['N442'] | 0.72 | scan_cp → test_its → cohort_contrast → cib_scan → chronology_search → chronology_search → test_its → chronology_search |
| 1094 | 多因混杂 | Abstain_Confounded ['N371', 'N157'] | Shift | ['N157'] | 0.72 | scan_cp → cohort_contrast → cib_scan → chronology_search → chronology_search → test_its → test_its → scan_cp → test_its |
| 1097 | 水军操纵/weak | Manipulated_Shift [] | Shift | ['P341'] | 0.72 | scan_cp → cohort_contrast → cohort_contrast → cib_scan → cib_scan → chronology_search → chronology_search → test_its → test_its → chronology_search → cib_scan |
| 1099 | 多因混杂 | Abstain_Confounded ['N906', 'P132'] | Shift | ['N906'] | 0.62 | scan_cp → cohort_contrast → cib_scan → chronology_search → test_its → chronology_search → chronology_search |

### flash_think 的错误回合（16 个）

| 回合 | 类型 | 真值 | 模型判定 | 触发源 | 置信度 | 工具调用序列 |
|---|---|---|---|---|---|---|
| 1009 | 多因混杂 | Abstain_Confounded ['N236', 'N181'] | Shift | ['N181'] | 0.68 | scan_cp → chronology_search → cib_scan → cohort_contrast → test_its → scan_cp → scan_cp → chronology_search → test_its → test_its |
| 1019 | 多因混杂 | Abstain_Confounded ['N702', 'N425'] | Shift | ['N425'] | 0.6 | scan_cp → test_its → cohort_contrast → chronology_search → cib_scan → chronology_search → test_its → test_its → scan_cp → scan_cp |
| 1024 | 多因混杂 | Abstain_Confounded ['N428', 'N671'] | Shift | ['N428'] | 0.6 | scan_cp → cohort_contrast → cib_scan → chronology_search → chronology_search → chronology_search → chronology_search → chronology_search → test_its |
| 1029 | 多因混杂 | Abstain_Confounded ['N864', 'P254'] | Shift | ['P254'] | 0.6 | scan_cp → cohort_contrast → cib_scan → chronology_search → test_its → chronology_search → chronology_search → chronology_search → chronology_search → chronology_search |
| 1034 | 多因混杂 | Abstain_Confounded ['N290', 'P221'] | Shift | ['N290'] | 0.79 | scan_cp → chronology_search → cib_scan → cohort_contrast → test_its → chronology_search → chronology_search → test_its |
| 1044 | 多因混杂 | Abstain_Confounded ['N414', 'P596'] | Shift | ['P596'] | 0.7 | scan_cp → test_its → cohort_contrast → cib_scan → chronology_search → test_its → chronology_search → test_its |
| 1049 | 多因混杂 | Abstain_Confounded ['N453', 'N263'] | Shift | ['N453'] | 0.66 | scan_cp → test_its → cohort_contrast → cib_scan → chronology_search → chronology_search → chronology_search → cohort_contrast → cohort_contrast → chronology_search |
| 1055 | 外部冲击 | Shift ['N979'] | No_Shift | [] | 0.62 | scan_cp → cohort_contrast → cib_scan → chronology_search → test_its → chronology_search |
| 1064 | 多因混杂 | Abstain_Confounded ['N868', 'P854'] | Shift | ['P854'] | 0.62 | scan_cp → chronology_search → chronology_search → cib_scan → cohort_contrast → test_its → chronology_search → test_its → chronology_search → chronology_search → chronology_search → chronology_search |
| 1067 | 水军操纵/weak | Manipulated_Shift [] | Manipulated_Shift | [] | 0.76 | scan_cp → chronology_search → chronology_search → cohort_contrast → cib_scan → test_its → cohort_contrast → cib_scan → test_its → chronology_search → cib_scan → cohort_contrast → chronology_search |
| 1069 | 多因混杂 | Abstain_Confounded ['N533', 'P251'] | Shift | ['P251'] | 0.56 | scan_cp → test_its → chronology_search → cohort_contrast → chronology_search → cib_scan → scan_cp → test_its → chronology_search → chronology_search |
| 1074 | 多因混杂 | Abstain_Confounded ['N227', 'N890'] | Shift | ['N227'] | 0.82 | scan_cp → cohort_contrast → cib_scan → chronology_search → test_its → chronology_search → test_its |
| 1082 | 水军操纵/strong | Manipulated_Shift [] | Manipulated_Shift | [] | 0.84 | scan_cp → chronology_search → cohort_contrast → cohort_contrast → cib_scan → cib_scan → chronology_search → test_its → test_its → chronology_search → cib_scan → cohort_contrast |
| 1084 | 多因混杂 | Abstain_Confounded ['N396', 'P778'] | Shift | ['P778'] | 0.6 | scan_cp → cohort_contrast → cib_scan → chronology_search → chronology_search → scan_cp → scan_cp → test_its → cohort_contrast → cohort_contrast → chronology_search → chronology_search → chronology_search |
| 1089 | 多因混杂 | Abstain_Confounded ['N777', 'N442'] | Shift | ['N777'] | 0.62 | scan_cp → test_its → chronology_search → cib_scan → cohort_contrast → scan_cp → chronology_search → chronology_search → chronology_search → test_its → test_its |
| 1094 | 多因混杂 | Abstain_Confounded ['N371', 'N157'] | Shift | ['N157'] | 0.58 | scan_cp → cohort_contrast → cib_scan → chronology_search → test_its → chronology_search → chronology_search → cohort_contrast → test_its → test_its |

### pro0813_nothink 的错误回合（13 个）

| 回合 | 类型 | 真值 | 模型判定 | 触发源 | 置信度 | 工具调用序列 |
|---|---|---|---|---|---|---|
| 1024 | 多因混杂 | Abstain_Confounded ['N428', 'N671'] | Shift | ['N428'] | 0.85 | scan_cp → test_its → cohort_contrast → cib_scan → chronology_search → chronology_search |
| 1037 | 水军操纵/weak | Manipulated_Shift [] | Shift | ['N606'] | 0.82 | scan_cp → test_its → test_its → test_its → cohort_contrast → cohort_contrast → chronology_search → chronology_search → cib_scan |
| 1044 | 多因混杂 | Abstain_Confounded ['N414', 'P596'] | Shift | ['P596'] | 0.72 | scan_cp → test_its → cohort_contrast → chronology_search → cib_scan → chronology_search → test_its → chronology_search → chronology_search |
| 1049 | 多因混杂 | Abstain_Confounded ['N453', 'N263'] | Shift | ['N453'] | 0.82 | scan_cp → test_its → chronology_search → cohort_contrast → cib_scan → chronology_search → chronology_search → chronology_search → chronology_search → chronology_search → chronology_search → chronology_search |
| 1059 | 多因混杂 | Abstain_Confounded ['N184', 'P881'] | Shift | ['P881'] | 0.86 | scan_cp → test_its → cohort_contrast → cib_scan → chronology_search → chronology_search → chronology_search → scan_cp → chronology_search → chronology_search → test_its → test_its |
| 1064 | 多因混杂 | Abstain_Confounded ['N868', 'P854'] | Shift | ['P854'] | 0.82 | scan_cp → test_its → chronology_search → cohort_contrast → cib_scan → chronology_search → test_its |
| 1065 | 外部冲击 | Shift ['N554'] | Shift | [] | 0.7 | scan_cp → test_its → cohort_contrast → cib_scan → chronology_search → chronology_search → chronology_search → chronology_search → chronology_search → chronology_search |
| 1067 | 水军操纵/weak | Manipulated_Shift [] | Manipulated_Shift | [] | 0.86 | scan_cp → test_its → test_its → chronology_search → chronology_search → chronology_search → cib_scan → cib_scan → cohort_contrast → cohort_contrast → chronology_search |
| 1074 | 多因混杂 | Abstain_Confounded ['N227', 'N890'] | Shift | ['N227'] | 0.88 | scan_cp → test_its → cohort_contrast → cib_scan → chronology_search → chronology_search → chronology_search → chronology_search → chronology_search → test_its → test_its |
| 1082 | 水军操纵/strong | Manipulated_Shift [] | Manipulated_Shift | [] | 0.88 | scan_cp → test_its → test_its → chronology_search → cib_scan → cib_scan → cohort_contrast → cohort_contrast |
| 1089 | 多因混杂 | Abstain_Confounded ['N777', 'N442'] | Shift | ['N442'] | 0.94 | scan_cp → chronology_search → test_its → cohort_contrast → cib_scan |
| 1094 | 多因混杂 | Abstain_Confounded ['N371', 'N157'] | Shift | ['N157'] | 0.75 | scan_cp → test_its → cohort_contrast → cib_scan → chronology_search → chronology_search → chronology_search → test_its |
| 1099 | 多因混杂 | Abstain_Confounded ['N906', 'P132'] | Shift | ['N906'] | 0.82 | scan_cp → test_its → cohort_contrast → cib_scan → chronology_search → chronology_search → chronology_search |
