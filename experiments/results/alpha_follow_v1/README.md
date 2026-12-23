# 低频调控、蒸馏和跨算子验证

2026 年 12 月 22 日 · [论文第六章](../../../硕士论文/论文.md) · [前期扫描](../alpha_val_v1/README.md) · [冻结协议](holdout/lock.json) · [体模清单](holdout/cases.csv)

## 五阶段结果

| 阶段 | 依据 | 主要发现 |
|---|---|---|
| 1　三种子复核 | [分种子及均值](val.means.csv) · [配对区间](val.pairs.csv) | 固定 α=0.1，验证集 TV 恢复 89.13%，FBP 保留 52.16%。三个种子的 TV 恢复依次为 92.40%、91.80%、82.58% |
| 2　等宽等能量 | [频点](masks.json) · [均值](bands.means.csv) · [配对区间](bands.pairs.csv) | 低频对中频、八组随机频点均值的 TV SSIM 差为 +0.01282、+0.01151。均为验证集结果 |
| 3　第三批独立体模 | [ID 均值](ID.means.csv) · [ID 配对](ID.pairs.csv) · [OOD 均值](OOD.means.csv) · [OOD 配对](OOD.pairs.csv) | TV 恢复 89.40% 和 89.97%。ID 保留 54.83% FBP 收益。OOD 的 M50 FBP 低于 A，保留率留空，组合修正优于低频主候选 |
| 4　单模型蒸馏 | [冻结权重哈希](student/frozen.json) · [验证集](distill_val.means.csv) · [ID](distill_ID.pairs.csv) · [OOD](distill_OOD.pairs.csv) | 三个学生各 4,000 次更新。ID 学生仅保留 19.19% FBP 收益，TV 恢复 73.53%。OOD 上两项 SSIM 与 A 差值区间均含零 |
| 5　未参与调参的 CGLS | [计算核对](transfer_checked.json) · [ID](cgls_ID.pairs.csv) · [OOD](cgls_OOD.pairs.csv) | 低频对全频的 SSIM 差在 ID 为 −0.03680，OOD 为 +0.00545。TV 上的优势未稳定迁移 |

![低频调控与固定全频融合的配对差](operators.png)

## 如何读数据

- 训练种子为 20260622、20260623、20260624。每个体模先对三种子取均值，再按体模重采样 10,000 次。区间为 2.5% 和 97.5% 分位数，未校正多重比较。比率由汇总均值计算。分母没有正收益时保留率留空。
- 低频为第 1 至 16 个非零频点。主路径保持 M50 的直流与高频。low_01、low_02 分别表示 α=0.1、0.2。full_match 和 high_match 使用首种子验证集匹配所得的固定系数。后续均报告实测 FBP 差距。old_combined 为替换含直流低频后做 16 步伴随更新的历史方案。等能量实验另以替换直流为共同起点。
- [验证原表](val.csv) 2,100 条。[频带表](bands.csv) 中有 3,900 个实测条件与 300 个随机对照均值。第三批新体模与历史 1,550 例去重，见 [ID](ID.csv)、[OOD](OOD.csv)。[蒸馏 ID](distill_ID.csv) 和 [蒸馏 OOD](distill_OOD.csv) 重用前八个对照并添加学生。CGLS 对 [ID](cgls_ID.csv)、[OOD](cgls_OOD.csv) 的相同九组输出重新评分。带 means 的表含分种子和汇总，pairs 表的差值为 target 减 reference，positive 统计数值为正的体模数。
- 本轮使用已与原 MATLAB 核对的批量 TV 实现，固定 q=2、λ=10⁻⁴、320 步。CGLS 和 TV 共享几何与输入归一化。CGLS 以零图起始固定 12 步。独立双精度递推与 SciPy LSQR 在模拟输入上的相对差约 5.22×10⁻⁸。初次复现学生输出时确定性卷积设置不同，校验中止，transfer.json 为该次运行记录。恢复评分时设置后重新完整计算，以 transfer_checked.json 为准，各组逐例正弦图 MSE 与原表最大差 1.87×10⁻⁹ 以内。
- [学生训练 1](student/20260622/training.csv) · [训练 2](student/20260623/training.csv) · [训练 3](student/20260624/training.csv)。仅使用 800 个训练集输入和对应的教师预测，不读留出集选轮次。第三批体模和 CGLS 结果现已查看，后续改动不得再将其标注为未见确认。

## 复核顺序

在仓库根目录使用项目 Python 环境。已有结果仅需运行统计与绘图脚本。完整复现应在无本轮输出的副本中进行，并保留旧项目权重、质检、算子和前两批历史清单。冻结协议包含本机脚本绝对路径，异机需在副本中重新生成协议。

~~~powershell
python -B code/step2/alpha_follow.py
python -B code/step2/alpha_bands.py
python -B code/step2/alpha_stats.py val bands
python -B code/step2/alpha_holdout.py freeze
python -B code/step2/alpha_stats.py ID OOD
python -B code/step2/alpha_student.py
python -B code/step2/alpha_stats.py distill_val distill_ID distill_OOD
python -B code/step2/alpha_transfer.py
python -B code/step2/alpha_figure.py
~~~
