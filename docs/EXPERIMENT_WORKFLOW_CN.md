# 从开发到论文正式实验

## 当前阶段

已完成数据协议、完整规模单轮测速和小样本过拟合检查。现在不要同时运行多个
模型或三个随机种子。先用 seed 42 确认单个基线能收敛，并完成方法开发。

## 阶段一：开发训练

开发训练使用 `train_dev.csv`（1305张）和 `val_dev.csv`（145张）。验证集只
用于选择epoch、损失和模块，不进入梯度更新。

```powershell
python train.py --config configs/experiment/unet.yaml `
  --set data.loader.batch_size=2 `
  --set data.loader.num_workers=0 `
  --set trainer.output_dir=outputs/unet_dev_seed42
```

配置默认开启CUDA混合精度，并在小息肉Dice连续15次验证没有实质提升时早停。
中断后执行：

```powershell
python train.py --config configs/experiment/unet.yaml `
  --resume outputs/unet_dev_seed42/last.pt `
  --set data.loader.batch_size=2 `
  --set data.loader.num_workers=0 `
  --set trainer.output_dir=outputs/unet_dev_seed42
```

`trainer.epochs`表示目标总epoch数。例如在epoch 37中断，仍设置100时会从38
继续到最多100，而不是再运行100轮。

## 阶段二：方法冻结

只根据训练历史和 `val_dev` 决定最终epoch数、损失、结构与阈值。此阶段不应
反复查看798张正式测试集。先完成U-Net、PraNet、CaraNet、Polyp-PVT的单seed
可运行性，再开发Ours。

## 阶段三：1450张最终重训

超参数冻结后，使用 `train_full.csv` 的全部1450张重新从头训练固定epoch数。
最终模式不使用验证集，也不早停：

```powershell
python train.py --config configs/experiment/unet_final.yaml `
  --set trainer.epochs=冻结后的轮数 `
  --set trainer.output_dir=outputs/unet_final_seed42
```

最终训练使用 `last.pt`：

```powershell
python evaluate.py --config configs/experiment/unet_final.yaml `
  --checkpoint outputs/unet_final_seed42/last.pt --split test
```

## 阶段四：正式重复实验

方法结构完全不再修改后，才对每个模型运行42、3407、2026三个seed，报告
均值±标准差。官方798张与PolypGen/PolypDB扩展集只在该阶段统一评价。

## 结果的身份

- `*_smoke`：代码流程检查，不进论文；
- `*_overfit16`：过拟合检查，不进论文；
- `*_pilot`：速度和显存检查，不进论文；
- `*_dev_seed*`：开发与选超参数，不是最终主表；
- `*_final_seed*`：冻结后完整训练，可进入论文主表。
