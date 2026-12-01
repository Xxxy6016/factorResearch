# 基于隔夜相关性的 A 股选股因子复刻

本项目复刻广发证券《基于隔夜相关性的因子研究》第四节中的全天相关因子、隔夜筛选因子和合成因子。回测区间为 2023—2025 年，因子计算使用 2022 年 9 月起的 Tushare 日线数据。

## 运行

使用 Python 3.9 或更高版本。将 Tushare 数据放在项目的 `Tushare-data/` 目录下，保留 `daily/`、`adj_factor/`、`daily_basic/`、`stock_basic/`、`stock_st/`、`stk_limit/` 和 `index_daily/` 子目录，其中保存对应的 `.csv.gz` 数据文件。脚本直接读取本地数据，无需 Tushare Token。

在项目目录运行以下命令。第一条安装依赖，第二条用默认的 60 日窗口生成 `weekly_factors.csv`，第三条运行回测。已有因子 CSV 时，可以直接运行回测。

```sh
python3 -m pip install -r requirements.txt
python3 weekly_factors.py --data-dir Tushare-data
python3 backtest.py --data-dir Tushare-data --factors weekly_factors.csv
```

### 21 日窗口对照

```sh
python3 weekly_factors.py --data-dir Tushare-data --window 21
python3 backtest.py --data-dir Tushare-data --factors weekly_factors_21d.csv --output results/window_21
```

每周最后一个交易日收盘后计算信号，下一交易日按复权成交均价模拟调仓。卖出费率为 0.3%。计算 Rank IC 时，股票须有当期和下期调仓日的有效成交均价。

## 结果文件

60 日窗口的结果在 `results/`，21 日窗口的结果在 `results/window_21/`。原始数据和生成的周频因子 CSV 保存在本地。

- `factor_summary.csv`、`factor_weekly.csv` 记录 Rank IC 和控制 Size、BP 后的截面回归结果。
- `deciles.csv` 记录因子十分组扣除交易费用后的收益和风险指标，Q10 为因子值最高的一组。
- `model_summary.csv`、`model_weekly.csv`、`model_yearly.csv` 记录两个模型和沪深 300 的绩效汇总、周度净值和年度收益。
- `active_summary.csv` 记录平均周超额收益和 Newey–West t 值，滞后阶数为 4。年化超额收益按两组各自的几何年化收益率之差计算，见 `model_summary.csv`。
- `rank_ic.png`、`decile_returns.png`、`net_value.png` 分别展示累计 Rank IC、十分组年化收益和三组净值。

[广发证券原研报](https://mp.weixin.qq.com/s?__biz=MzA4MDE0MDMwOA%3D%3D&mid=2650802441&idx=1&sn=48c7f4477884729f81fd1db7c3236963)
