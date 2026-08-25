# SmallPolypBench

一个面向小息肉检出与分割研究的轻量、可扩展 PyTorch 代码库。

当前仓库已接入正式 U-Net，并提供 PraNet、CaraNet、Polyp-PVT 官方代码的
统一训练适配器。`tiny_unet` 只用于检查训练、保存权重和评价流程能否跑通，
不是论文基线。仓库暂不包含 DeepLabV3+ 或自监督学习方法。

## 已固定的研究协议

- 训练数据源与 PraNet 一致：Kvasir-SEG 900 张 + CVC-ClinicDB 550 张。
- 开发阶段：只从上述 1450 张中划分训练与验证。
- 官方测试：Kvasir、ClinicDB、ColonDB、ETIS、CVC-300。
- 扩展测试：PolypGen C1-C6、PolypDB；二者不参与训练和调参。
- 尺寸比例：`r = 单个 GT 8 邻域连通域面积 / 原图面积`。
- 主比较：Small `<5%` vs Non-small `>=5%`。
- 补充三档：Small `<5%`、Medium `5%-15%`、Large `>=15%`。
- 困难子集：Tiny `<=1%`，它是 Small 内部的重叠子集。
- 原图分辨率评价，默认忽略面积小于 100 px 的 GT/预测碎片。

详细协议见 [docs/DATA_PROTOCOL_CN.md](docs/DATA_PROTOCOL_CN.md)。

## 为什么容易扩展

数据集、模型、损失函数和完整训练方法都通过注册表发现。通常：

- 只换网络结构：新增 `smallpolyp/models/*.py`，继续使用 `supervised`；
- 改损失函数：新增 `smallpolyp/losses/*.py`；
- 改训练流程、使用多网络或特殊优化：新增 `smallpolyp/algorithms/*.py`；
- 新数据组织形式：新增 `smallpolyp/data/*.py`；
- 不想修改本仓库：在 YAML 的 `plugins` 中加载外部 Python 包。

训练和评价入口无需随新方法修改：

```text
train.py -> Algorithm -> Model/Loss -> Trainer
evaluate.py -> Algorithm.predict -> 统一原图尺寸评价器
```

## 从零开始

请直接阅读 [docs/GETTING_STARTED_CN.md](docs/GETTING_STARTED_CN.md)，其中包含：

1. PyCharm 解释器和工作目录设置；
2. 安装与冒烟测试；
3. 生成 PraNet 官方协议 CSV；
4. 训练、验证和测试命令；
5. 如何看 Small/Non-small 指标。

新增模型或方法见 [docs/ADD_MODEL_OR_METHOD_CN.md](docs/ADD_MODEL_OR_METHOD_CN.md)。
论文基线的选择、第三方代码准备和运行见
[docs/BASELINE_MODELS_CN.md](docs/BASELINE_MODELS_CN.md)。
从开发训练、断点续训到1450张最终重训见
[docs/EXPERIMENT_WORKFLOW_CN.md](docs/EXPERIMENT_WORKFLOW_CN.md)。
GitHub 协作见 [docs/GITHUB_WORKFLOW_CN.md](docs/GITHUB_WORKFLOW_CN.md)。

## 最小冒烟测试

```powershell
& 'D:\anaconda3\envs\lx\python.exe' -m pip install -e '.[dev]'
& 'D:\anaconda3\envs\lx\python.exe' -m pytest
& 'D:\anaconda3\envs\lx\python.exe' train.py `
  --config configs/experiment/toy_baseline.yaml `
  --set trainer.epochs=1
```

列出已注册组件：

```powershell
& 'D:\anaconda3\envs\lx\python.exe' tools/list_components.py
```

## 目录

```text
configs/experiment/       实验 YAML
docs/                     中文协议和使用说明
smallpolyp/algorithms/    完整训练方法
smallpolyp/data/          数据集与 CSV manifest
smallpolyp/losses/        损失函数
smallpolyp/metrics/       统一尺寸感知评价
smallpolyp/models/        分割网络
templates/                新组件模板
tests/                    单元与冒烟测试
tools/                    数据协议和辅助工具
train.py                  统一训练入口
evaluate.py               统一评价入口
```

## License

MIT
