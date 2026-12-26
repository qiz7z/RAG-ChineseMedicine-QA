> Q1:关键词覆盖率?
> - A1:关键词覆盖率（keyword coverage），是衡量「回答有没有说到标准答案里那些关键信息」的指标。
> - 每道测试题都在 data/eval/test_queries.json 里预置了一组 expected_answer_keywords，评测时统计回答中命中了几个
> - LLM抽取的关键词不一定都正确，我们做人工随机抽检，保证整体可用。
---
