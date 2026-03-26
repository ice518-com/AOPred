# Data Format

This folder is used to store peptide sequence datasets.

## Required files

- `positive.txt`
- `negative.txt`

## Format

Each line should contain one peptide sequence:

```txt
SAGFAPYRPLLP
CSCILHHCTW
FCMHMECME
Notes
FASTA-style header lines beginning with > are automatically skipped
only the 20 standard amino acids are supported
invalid sequences will be filtered out during loading
sequences longer than the maximum supported length will be truncated
shorter sequences will be padded with zeros during encoding

---

# 5）LICENSE

你这个项目用 **MIT License** 最合适，简单、常见。

保存为 `LICENSE`：

```txt
MIT License

Copyright (c) 2026 Your Name

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files to deal in the Software
without restriction, including without limitation the rights to use, copy,
modify, merge, publish, distribute, sublicense, and/or sell copies of the
Software, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

把 Your Name 改成你的名字就行。

6）examples/positive_example.txt

保存为 examples/positive_example.txt：

SAGFAPYRPLLP
CSCILHHCTW
FCMHMECME
7）examples/negative_example.txt

保存为 examples/negative_example.txt：

LLLLLLLPPSIMGR
SFFLLLLLLLLFP
FVFLILPLLTLFL
8）你主脚本文件名怎么改

建议你把：

AOPred-Antioxidant Peptide Predictor.py

改成：

train.py

因为你现在这个文件本质上就是一个训练入口脚本，里面有 argparse 命令行参数、五折训练主流程和最佳模型保存。

9）上传 GitHub 前的最简流程
第一步

新建一个文件夹：

AOPred
第二步

把这些文件放进去：

train.py
README.md
requirements.txt
.gitignore
LICENSE
第三步

再建三个子文件夹：

data/
examples/
checkpoints/
第四步

初始化 git 并上传：

git init
git add .
git commit -m "Initial commit for AOPred"
git branch -M main
git remote add origin 你的仓库地址
git push -u origin main
10）我帮你顺手改一个更贴合你代码的项目简介

你代码当前的核心是：

序列读取与合法性过滤
25维残基特征编码
CNN + BiLSTM + Attention 融合分类
5折分层交叉验证
用 AUC 保存最佳模型

所以你也可以把 README 第一段换成这一版，更像论文配套代码：

AOPred is a deep learning-based antioxidant peptide predictor that encodes peptide sequ