# SmallPolypBench 从零使用说明

## 1. PyCharm设置

- Project：`D:\download\SmallPolypBench`
- Python interpreter：`D:\anaconda3\envs\lx\python.exe`
- 所有Run Configuration的Working directory：`D:\download\SmallPolypBench`
- 不勾选“Run with Python console”。

在PyCharm Terminal中安装仓库：

```powershell
& 'D:\anaconda3\envs\lx\python.exe' -m pip install -e '.[dev]'
```

## 2. 先验证框架

```powershell
& 'D:\anaconda3\envs\lx\python.exe' -m pytest

& 'D:\anaconda3\envs\lx\python.exe' train.py `
  --config configs/experiment/toy_baseline.yaml `
  --set trainer.epochs=1
```

这一步使用合成数据和Tiny U-Net，只检查代码流程，不产生论文结果。

## 3. 准备PraNet官方数据

从PraNet官方链接下载并保留原目录：

```text
PraNetData/
├── TrainDataset/
│   ├── image/
│   └── mask/
└── TestDataset/
    ├── Kvasir/images,masks
    ├── CVC-ClinicDB/images,masks
    ├── CVC-ColonDB/images,masks
    ├── ETIS-LaribPolypDB/images,masks
    └── CVC-300/images,masks
```

必须使用官方900+550训练包和五库测试包。不能从完整数据集中自行随机抽同样
数量后声称是PraNet官方划分。

## 4. 生成固定CSV

示例命令中的PraNetData路径按实际下载位置修改：

```powershell
& 'D:\anaconda3\envs\lx\python.exe' tools/build_pranet_protocol.py `
  --pranet-train-root 'D:\download\PraNetData\TrainDataset' `
  --pranet-test-root 'D:\download\PraNetData\TestDataset' `
  --kvasir-full-root 'D:\download\kvasir-seg' `
  --clinic-full-root 'D:\download\CVC-ClinicDB' `
  --external-manifest 'D:\download\PraNet-master\results\ProjectSplits\test_external.csv' `
  --output-dir 'D:\download\SmallPolypBench\data\manifests\pranet_style_v1' `
  --verify-paths
```

输出：

- `train_dev.csv`：日常训练；
- `val_dev.csv`：调参和选checkpoint；
- `train_full.csv`：超参数固定后的1450张最终重训；
- `test_official.csv`：PraNet官方五库；
- `test_extended.csv`：PolypGen与PolypDB；
- `test_all.csv`：全部测试；
- `protocol_summary.json`：数量审计。

脚本会强制检查900/550和官方五个测试集数量。数量不符时不要继续正式实验。

## 5. 配置实验

复制配置，不要直接覆盖已有实验：

```powershell
Copy-Item configs/experiment/manifest_baseline.yaml `
  configs/experiment/my_first_model.yaml
```

修改：

```yaml
algorithm:
  name: supervised
  model:
    name: 你注册的模型名

trainer:
  output_dir: outputs/my_first_model_seed42
```

`manifest_baseline.yaml`中的Tiny U-Net仍只是占位模型。

## 6. 训练与评价

训练：

```powershell
& 'D:\anaconda3\envs\lx\python.exe' train.py `
  --config configs/experiment/my_first_model.yaml
```

评价官方测试：

```powershell
& 'D:\anaconda3\envs\lx\python.exe' evaluate.py `
  --config configs/experiment/my_first_model.yaml `
  --checkpoint outputs/my_first_model_seed42/best.pt `
  --split test
```

评价PolypGen：

```powershell
& 'D:\anaconda3\envs\lx\python.exe' evaluate.py `
  --config configs/experiment/my_first_model.yaml `
  --checkpoint outputs/my_first_model_seed42/best.pt `
  --split test `
  --set data.test.manifest_path=D:/download/SmallPolypBench/data/manifests/pranet_style_v1/test_extended.csv `
  --set 'data.test.include_datasets=[PolypGen]'
```

## 7. 先看哪些指标

```text
overall/dice                     整体逐图Dice
object/overall/precision         全部预测对象中有多少正确
object/overall/recall            全部GT对象中有多少被找到
size/small/recall                小息肉召回率
size/non_small/recall            非小息肉召回率
size/small/dice                  小息肉检测感知Dice，漏检记0
size/small/detected_dice         检中小息肉后的轮廓Dice
size/tiny/recall                 <=1%极小息肉召回率
```

如果`small/recall`低、但`small/detected_dice`高，说明主要问题是漏检；如果两者
都低，则检出和轮廓都需要改进。

## 8. 常见错误

- 不要用测试集选择epoch或阈值。
- 不要把PolypGen放进主训练后仍称为独立测试。
- 不要在网络缩放后的352×352 mask上划分尺寸，必须用原图GT。
- 不要只看成功检出对象的Dice，它会掩盖漏检。
- 不要提交`outputs/`、数据集、权重和PyCharm的`.idea/`。

训练和评价默认显示进度条。服务器后台运行或写日志时，可分别关闭：

```powershell
--set trainer.progress_bar=false --set metrics.progress_bar=false
```
