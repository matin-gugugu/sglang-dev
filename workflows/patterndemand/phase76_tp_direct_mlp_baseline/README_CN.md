# Phase76：TP Direct-MLP baseline

本阶段在Phase34六模型TP固定基准上建立Direct-MLP。它沿用Phase74 Direct-GBDT的`feature_*`输入、26维目标编码、12桶解码和1296条评价范围，以小型全连接网络直接预测calls与bytes直方图。

三个候选网络只在Phase34B开发训练/验证数据上比较。选定网络后，用全部开发数据训练三个独立初始化的模型并平均预测；checkpoint与Phase34D预测先冻结，随后才进行target-open评分。预测器不读取H0、不构造伪请求、不执行teacher，不使用GPU。

正式结果同时保留H0、H0+DNN、Direct-GBDT与Direct-MLP的原始12桶指标，用于判断神经网络直接预测能否改进树模型，以及H0+DNN能否继续优于同属神经网络的直接预测基线。
