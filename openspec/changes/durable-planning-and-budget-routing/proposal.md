# Durable planning and measured budget routing

自研阶段调度器组织业务阶段，SQLite保存运行状态与恢复游标。
Introduce per-RPS refresh receipts, a resumable human Scene review boundary, and
model admission based on approved measured quality, cost and latency profiles.

Scope: runtime, memory refresh, graph-write atomicity, router, CLI and regression tests.
No new model training, vector retrieval or planning algorithm changes are included.
