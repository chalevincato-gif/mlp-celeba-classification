# 复现说明

在项目根目录运行：

```powershell
.\.venv\Scripts\python.exe experiments\smoke_test.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe experiments\run_all.py
```

固定验证划分种子为 2026；实验随机种子为 42、123、2026。所有输出均写入 `results/`。
