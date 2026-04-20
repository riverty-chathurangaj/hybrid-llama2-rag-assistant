# Complex Query Example

## Query
Why does Llama2-Chat outperform many open-source baselines, and how do the paper's training and safety choices contribute to that result?

## Expected Hybrid Response Pattern
The best answer should connect benchmark gains to the staged training pipeline. It should explain that pretraining improves core language competence, supervised fine-tuning improves instruction following, and RLHF helps align outputs with user expectations. It should also mention that safety tuning and red teaming improve the quality of interactive behavior, but that these steps create trade-offs around openness and response diversity. Finally, it should reference retrieved evidence from the paper rather than relying only on generic model knowledge, because the live Ollama smoke test showed that fluent answers can still drift when evidence control is weak.
