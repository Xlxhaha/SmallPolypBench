# GitHub上传与两人协作流程

当前仓库远程地址为：

```text
https://github.com/Xlxhaha/SmallPolypBench.git
```

## 1. 本地提交与上传

先查看改动，不要直接`git add .`：

```powershell
git status
git diff
python -m pytest
```

按文件提交：

```powershell
git add README.md docs tests tools smallpolyp configs .github
git commit -m "Define PraNet-style small-polyp benchmark protocol"
git push origin main
```

数据、权重和输出不要提交。CSV清单含本机绝对路径，默认也不提交正式数据清单；
只提交生成脚本和`protocol_summary.json`中的匿名统计时，要先检查是否含本机路径。

## 2. 邀请同伴

在GitHub网页打开仓库：

```text
Settings -> Collaborators -> Add people
```

输入同伴的GitHub用户名或邮箱并发送邀请。只有仓库所有者可以完成这一步。

## 3. 不要两个人都直接改main

每项工作建立分支：

```powershell
git switch main
git pull --ff-only origin main
git switch -c feature/model-name
```

修改后：

```powershell
python -m pytest
git add 明确的文件
git commit -m "Add model-name baseline"
git push -u origin feature/model-name
```

然后在GitHub创建Pull Request，由另一人检查后合并。

## 4. 推荐分工

- `data/protocol-*`：数据清单、泄漏检查、统计；
- `feature/model-*`：模型实现；
- `experiment/baseline-*`：固定配置与结果；
- `docs/*`：实验记录和论文表格说明。

每个Pull Request只做一件事，说明：

- 使用哪个固定CSV；
- 使用哪个随机种子；
- 改了哪些模块；
- 测试是否通过；
- 是否影响已有实验结果。

## 5. 发布实验版本

主实验开始前创建tag：

```powershell
git tag -a protocol-v1 -m "Freeze data and evaluation protocol v1"
git push origin protocol-v1
```

论文结果必须记录代码commit、数据协议版本、配置YAML和随机种子。
