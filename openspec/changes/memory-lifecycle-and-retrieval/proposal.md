# Proposal: memory lifecycle and retrieval

Scene与Semantic记忆分别保存来源、生命周期和版本历史。业务Agent通过图仓储访问独立记忆版本，Neo4j保存城市长期记忆，自研运行内核与SQLite管理单次任务状态。
