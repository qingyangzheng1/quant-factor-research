# 原始数据目录

本目录不包含原始数据；请把自有数据按以下文件名放到这里（或修改 `挖掘库/因子分析/数据与引擎.py` 中的路径）。

| 文件 | 必需 | 说明 |
|---|---|---|
| `market_daily_a_share.parquet` | 是 | A 股日行情：`stock_code`, `trade_date`, `S_DQ_CLOSE`, `S_DQ_CLOSE_ADJ`, `S_DQ_VOLUME`, `S_DQ_AMOUNT`, `S_DQ_NEG_MARKET_VALUE`, `S_DQ_TURNOVER_RATE` 等 |
| `market_moneyflow_a_share.parquet` | 否 | 资金流：`stockcode`, `trade_date`, 超大/大/中/小单的金额、成交量、笔数 |
| `valuation_daily_a_share.parquet` | 否 | 估值：`TradingDay`, `stock_code`, 市值/估值字段 |
| `fundamental_daily_a_share.parquet` | 否 | 基本面：`trade_date`, `stock_code`, 财务字段 |
| `industry_membership_a_share.parquet` | 是（行业中性化需要） | 行业归属：`stock_code`, `trade_date`, 行业代码/名称 |
| `hf2lf_daily/hf2lf_daily_a_share.parquet` | 否 | 30/60 分钟高频衍生特征；字段见 `数据资料/数据说明/高频特征说明.md` |

口径约定：

- 评价区间：`2022-01-01` 至 `2026-08-31`；
- 股票池：全市场，剔除北交所 / ST，流通市值 ≥ 25 亿元，股价 ≥ 5 元，剔停牌；
- 时序预测：T 日因子值 → T+1 收益；
- 数据文件名、字段名和连接键需与 `数据资料/数据说明/特征字典.md` 一致。

详细字段说明见 `数据资料/数据说明/`。原始数据受上游数据条款约束，不随本仓库分发。
