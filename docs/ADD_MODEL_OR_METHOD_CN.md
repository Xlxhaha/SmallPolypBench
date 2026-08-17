# 如何添加模型、损失和新方法

## 先判断你改的是哪一层

| 你的改动 | 应添加到哪里 | 是否改Trainer |
|---|---|---|
| 只换分割网络 | `smallpolyp/models/` | 否 |
| 只换损失函数 | `smallpolyp/losses/` | 否 |
| 多网络、教师学生、特殊优化或训练步骤 | `smallpolyp/algorithms/` | 否 |
| 新的数据读取方式 | `smallpolyp/data/` | 否 |

不要为每个网络复制一份`train_xxx.py`。统一入口才能保证比较公平。

## 1. 添加普通分割模型

复制模板：

```powershell
Copy-Item templates/model_template.py smallpolyp/models/my_model.py
```

最小接口：

```python
import torch
from torch import nn
from smallpolyp.registry import MODELS


@MODELS.register("my_model")
class MyModel(nn.Module):
    def __init__(self, in_channels=3, out_channels=1):
        super().__init__()
        self.network = ...

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        logits = self.network(images)
        return logits  # [B, 1, H, W]，不要在这里sigmoid
```

然后在YAML中选择：

```yaml
algorithm:
  name: supervised
  model:
    name: my_model
    in_channels: 3
    out_channels: 1
```

`smallpolyp.models`会自动发现新文件，不需要修改`train.py`。

## 2. 添加损失函数

```python
from torch import nn
from smallpolyp.registry import LOSSES


@LOSSES.register("my_loss")
class MyLoss(nn.Module):
    def forward(self, logits, masks):
        return ...
```

YAML：

```yaml
algorithm:
  loss:
    name: my_loss
```

## 3. 添加完整研究方法

只有当方法改变训练过程时，才新增Algorithm。复制：

```powershell
Copy-Item templates/algorithm_template.py smallpolyp/algorithms/my_method.py
```

必须实现：

- `from_config`：建立网络、损失、优化器；
- `train_step`：一次参数更新并返回标量日志；
- `predict`：返回二值分割logits `[B,1,H,W]`；
- `train_mode`和`eval_mode`；
- `state_dict`和`load_state_dict`。

评价器只调用`predict`，所以新方法仍使用同一套Small/Non-small指标。

## 4. 添加数据集

如果数据已经整理为CSV，优先使用内置`manifest`数据集，不需要写新代码。
只有字段或读取方式特殊时才复制`templates/dataset_template.py`。

每个样本返回：

```python
{
    "image": image_tensor,       # [3,H,W]
    "mask": mask_tensor,         # [1,H,W]
    "id": sample_id,
    "metadata": {
        "dataset": dataset_name,
        "mask_path": original_mask_path,
    },
}
```

`mask_path`是原图分辨率评价必需字段。

## 5. 外部插件

也可以把同伴的方法放在另一个Python包中，在YAML添加：

```yaml
plugins:
  - collaborator_package.models.new_model
  - collaborator_package.algorithms.new_method
```

导入模块时注册装饰器会执行。适合多人各自维护方法，但论文提交前最好把固定
版本锁定到commit或tag。

## 6. 新组件自检

```powershell
& 'D:\anaconda3\envs\lx\python.exe' tools/list_components.py
& 'D:\anaconda3\envs\lx\python.exe' -m pytest
```

再添加一个最小单元测试，检查输出尺寸、反向传播和checkpoint加载。
