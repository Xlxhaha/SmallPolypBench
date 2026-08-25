# 论文对比模型接入与运行

## 1. 第一版主实验选哪些方法

建议固定以下全监督主表，不要无限增加模型：

| 方法 | 在主表中的作用 | 是否已接入统一训练器 |
|---|---|---|
| U-Net | 经典通用分割基线 | 是，仓库内原生实现 |
| PraNet | 代表性 CNN 息肉专用方法 | 是，通过官方仓库适配器 |
| CaraNet | 明确针对小医学目标，与你的研究问题最相关 | 是，通过官方仓库适配器 |
| Polyp-PVT | Transformer 与低对比/伪装息肉代表 | 是，通过官方仓库适配器 |
| Ours | 后续提出的小息肉方法 | 待实现 |

如果论文篇幅和环境允许，再增加一个公开可复现的 Mamba 方法。PolyMamba 的
MICCAI 2025 页面虽然给出了 GitHub 地址，但该地址在 2026-08-25 无法访问，
因此当前不能把它写成“已复现基线”。

PaDiM、MemSeg、MAPSeg 等自监督/异常分割方法属于另一种监督设定，应放在
单独的 SSL 表中，不能与上述全监督主表直接排名。

## 2. 为什么官方模型源码不直接复制进仓库

CaraNet、Polyp-PVT 等官方代码的授权条款与本仓库 MIT 许可证不完全相同。
因此 SmallPolypBench 只保存通用适配器和实验配置，第三方源码由使用者从
作者官方仓库单独下载，并被 `.gitignore` 排除。这既保留出处，也避免把
研究用途代码错误地重新发布为 MIT。

建议目录：

```text
SmallPolypBench/
  third_party/                 # 不提交到 GitHub
    PraNet/
    CaraNet/
    Polyp-PVT/
  weights/                     # 不提交到 GitHub
    backbones/
```

下载官方代码：

```powershell
git clone https://github.com/DengPingFan/PraNet.git third_party/PraNet
git clone https://github.com/AngeLouCN/CaraNet.git third_party/CaraNet
git clone https://github.com/DengPingFan/Polyp-PVT.git third_party/Polyp-PVT
```

安装官方基线的额外Python依赖：

```powershell
python -m pip install -e ".[baselines]"
```

当前Windows环境已验证 `timm==1.0.28` 可运行Polyp-PVT。官方旧代码会显示
`timm.models.layers`、模型注册重名和 `F.upsample` 的兼容性Warning；它们不
影响训练，不应为了消除提示而修改模型计算逻辑。

## 3. 预训练权重与完整模型权重

- ImageNet 主干权重（Res2Net、PVT-v2-B2）可作为所有正式训练的初始化；
- 作者提供的完整分割权重只能检查接入和推理是否正确；
- 论文主结果必须在固定的 `train_dev.csv` 上重新训练，由 `val_dev.csv`
  选择 `best.pt`，最后只在测试集评价一次；
- 不得使用测试集 Dice 选择 epoch。原作者脚本中若在训练期间遍历正式测试集，
  统一训练器会绕开这一做法。

Polyp-PVT 官方构造函数要求主干权重位于：

```text
third_party/Polyp-PVT/pretrained_pth/pvt_v2_b2.pth
```

PraNet 配置把 Res2Net-50 主干权重通过 `initialization.target: resnet` 加载。
当前你本机的 `D:\download\PraNet-master` 已把 `PraNet` 构造函数改为支持
`pretrained_backbone=False`，可以直接使用。若重新下载官方 PraNet，请同样
移除其中机器相关的硬编码权重路径，或指向这个已修正版本。

## 4. 在 PowerShell/PyCharm 中设置官方仓库位置

每次新开终端设置：

```powershell
$env:PRANET_ROOT = 'D:\download\PraNet-master'
$env:RES2NET50_WEIGHTS = 'D:\download\weights\res2net50_v1b_26w_4s-3cf99910.pth'
$env:CARANET_ROOT = 'D:\download\SmallPolypBench\third_party\CaraNet'
$env:POLYP_PVT_ROOT = 'D:\download\SmallPolypBench\third_party\Polyp-PVT'
```

在 PyCharm 中可把同名变量填入 Run/Debug Configuration 的
`Environment variables`，工作目录固定为仓库根目录。

## 5. 统一训练与评价命令

先生成数据 manifest，并确认 `train_dev.csv`、`val_dev.csv` 和
`test_official.csv` 已存在。之后每个模型都只换一个 YAML：

```powershell
python train.py --config configs/experiment/unet.yaml
python train.py --config configs/experiment/pranet.yaml
python train.py --config configs/experiment/caranet.yaml
python train.py --config configs/experiment/polyp_pvt.yaml
```

评价示例：

```powershell
python evaluate.py `
  --config configs/experiment/pranet.yaml `
  --checkpoint outputs/pranet_seed42/best.pt `
  --split test
```

正式论文对每种方法至少运行 seed 42、3407、2026 三次，并报告均值±标准差：

```powershell
python train.py --config configs/experiment/pranet.yaml `
  --set seed=3407 `
  --set trainer.output_dir=outputs/pranet_seed3407
```

## 6. 适配器如何解释各模型输出

| 方法 | 训练监督 | 推理输出 |
|---|---|---|
| U-Net | 单输出 | 单输出 |
| PraNet | 四个尺度分别计算 StructureLoss 后求和 | 最后一个精细预测 |
| CaraNet | 四个尺度分别计算 StructureLoss 后求和 | 官方测试使用第一个输出 |
| Polyp-PVT | P1、P2 分别计算 StructureLoss 后求和 | `P1 + P2` |

`deep_supervised` 同时复现三者公开脚本中的 `[0.75, 1.0, 1.25]` 多尺度
训练、梯度值裁剪 0.5 和 StructureLoss。不同之处是 checkpoint 只依据
`val_dev.csv` 的小息肉 Dice 选择，避免测试集泄漏。

## 7. 怎样继续接入你的方法

如果新网络只返回一个 logits Tensor，新增 `smallpolyp/models/your_model.py`
并注册后，使用 `supervised` 即可。如果返回多个预测图，使用
`deep_supervised`，在 YAML 中声明：

```yaml
algorithm:
  name: deep_supervised
  output:
    inference: last       # 也可 first、sum、mean 或整数索引
    loss_indices: all
  training:
    loss_weights: [1, 1, 1, 1]
    scale_rates: [0.75, 1.0, 1.25]
    gradient_clip: 0.5
```

这样无需复制新的 `Train.py` 和 `Test.py`，数据划分、保存、验证和小/中/大
评价始终由同一套代码控制。
