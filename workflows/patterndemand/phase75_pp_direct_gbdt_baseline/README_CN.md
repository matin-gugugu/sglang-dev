# Phase75：PP Direct-GBDT baseline

本工作流在 Phase34 的六模型 PP 数据上训练独立 Direct-GBDT。输入只允许 `feature_*`，输出为 fixed-draining 语义下的 12-bin calls/bytes 直方图。

三个固定容量分别在相同的 94 个开发画像上完成三次重复、五组轮换检查。选中容量的 15 个折叠模型对 Phase34A 的 1296 条无标签 PP 数据生成平均预测。预测保存并计算哈希后，才加载 Phase34D 已公开标签，与 Phase34C 冻结的 H0、H0+DNN 逐 `example_id` 比较。

主指标是原始 12 桶的 calls/bytes 直方图 WAPE：先对每条观测的每个桶计算绝对误差，再对全部观测与桶求和并除以 Hfull 总量。Phase34 原评价器的总量、TV、EMD 和参考代价指标单独复算，作为口径一致性审计。

本实验覆盖完整 PP2/PP4/PP8 与 MB1/MB4/MB16 范围，是 target-open 固定基准，不改变 Phase34、Phase74 的冻结证据。
