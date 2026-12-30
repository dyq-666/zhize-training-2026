# E.2 井字棋强化学习智能体

本目录是选做题 E.2 的完整实现：**不依赖任何第三方强化学习算法库**，
使用 Python 标准库实现表格型 Q-learning，训练一个执 X 先手的井字棋智能体。

## 结果摘要

- 训练：50,000 局，对手 O 每次从合法空格中均匀随机落子；
- Q 表记录 2,394 个出现过的 X 回合局面；
- 训练最后 1,000 局：胜率 98.0%、平局率 1.2%、败率 0.8%；
- 正式评测（关闭探索，固定随机种子）对随机 O 跑 5,000 局：
  **4957 胜、43 平、0 负，胜率 99.14%**；
- 对完美 minimax O 跑 1,000 局：**0 胜、1000 平、0 负**。
  X 先手对完美的 O 在理论上只能保证平局，因此该结果符合预期。

训练曲线：

![训练曲线](results/train_curve.png)

人机界面对弈截图（AI 执 X 获胜）：

![人机对弈截图](images/play_demo.png)

## 文件结构

```text
E2_TicTacToe/
├─ src/
│  ├─ tictactoe_env.py     棋盘、合法动作、落子、胜负与平局判断
│  ├─ q_agent.py           表格型 Q-learning 智能体、保存/加载 Q 表
│  ├─ train.py             对随机 O 的训练循环与收敛曲线
│  ├─ evaluate.py          对随机 O 的固定种子评测
│  ├─ minimax.py           minimax 完美对手
│  ├─ evaluate_minimax.py  对完美 O 的固定种子评测
│  └─ play_gui.py          Tkinter 人机对弈界面
├─ models/
│  └─ q_table.json         训练好的 Q 表
├─ results/
│  ├─ metrics.csv          每 1000 局记录一次的胜/平/负率
│  ├─ train_curve.png      训练收敛曲线
│  ├─ training_summary.json
│  ├─ evaluation.json      随机对手 5000 局结果
│  └─ evaluation_minimax.json
├─ images/
│  └─ play_demo.png        人机对弈截图
├─ requirements.txt
├─ report.md               实验与学习文档
└─ README.md
```

## 环境与安装

在 WSL2 Ubuntu 22.04 中使用 `uv` 创建的独立 Python 3.11 虚拟环境：

```bash
cd ~/zhize-training-2026/Optional/E2_TicTacToe
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

`matplotlib` 仅用于绘制训练曲线。核心环境、Q-learning、minimax 和界面全部使用
Python 标准库；Tkinter 随当前 Python 运行时提供。若换到没有 Tk 的系统，
需要额外安装系统包 `python3-tk`。

## 运行命令

```bash
# 从头训练（约 50,000 局）
python src/train.py

# 对随机对手评测 5,000 局
python src/evaluate.py

# 检验 minimax 自身逻辑
python src/minimax.py

# 对完美 minimax 对手评测 1,000 局
python src/evaluate_minimax.py

# 打开 Tkinter 人机对弈界面
python src/play_gui.py
```

训练脚本会覆盖 `models/q_table.json`、`results/metrics.csv`、
`results/train_curve.png` 和 `results/training_summary.json`。
评测脚本只读取模型，不会修改 Q 表。

## 界面说明

- AI 执 X，固定先手；
- 人执 O，点击空格落子；
- 每局结束显示 `AI wins!`、`You win!` 或 `Draw!`；
- `New Game` 开始下一局并保留累计比分；
- 人机界面关闭探索，始终选择当前 Q 值最高的合法动作。

## 报告

完整的技术设计与实验分析见 [report.md](report.md)。
报告末尾的个人心得、个人理解和改进体会栏按任务书要求留待本人独立填写。
