# 实现说明

- 保留 `Layer`、`Model` 及 starter 公共调用形式；`code/dataset.py` 未修改。
- 补全前向/反向传播，引入稳定 sigmoid、softmax 与交叉熵。
- 平均损失归一化仅在 softmax-cross-entropy 梯度执行一次。
- 新增可复现初始化、ReLU、预测、参数计数以及配置化训练管线。
- starter 的 `hidden_layers=1` 明确换算为总隐藏层数 2。
- 训练加入逐轮 shuffle、不完整末批、验证隔离、可选 PCA/学习率计划和历史记录。
