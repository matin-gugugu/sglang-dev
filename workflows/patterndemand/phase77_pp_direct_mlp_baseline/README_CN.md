# Phase77：PP Direct-MLP baseline

本 workflow 在 Phase34 固定的六模型 PP 基准上训练独立 Direct-MLP。

- 输入与 Phase75 Direct-GBDT 相同，只包含低维 `feature_*`。
- 不读取 H0，不构造伪请求，也不执行 teacher。
- 三个小型 MLP 候选只用开发训练/验证数据选择。
- 选择完成后，用全部开发数据重新训练三个不同初始化的模型并平均预测。
- 预测冻结后，才读取 Phase34D 标签进行 target-open 评分。

运行：`python workflows/patterndemand/phase77_pp_direct_mlp_baseline/run.py`

验证：`python workflows/patterndemand/phase77_pp_direct_mlp_baseline/verify.py`
