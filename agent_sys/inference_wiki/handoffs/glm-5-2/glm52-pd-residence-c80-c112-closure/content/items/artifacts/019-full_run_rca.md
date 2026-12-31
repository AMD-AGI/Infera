259: ### 8.1 Prefill compute
260: 
261: Per-rank `prefill_effective_tokens_total{mode="input"}`:
262: 
263: | rank | actual compute tokens |
264: |---:|---:|
265: | 0 | 10.94M |
266: | 1 | 10.79M |
267: | 2 | 10.75M |
268: | 3 | 11.00M |
269: | 4 | 11.00M |
270: | 5 | 11.15M |
271: | 6 | 10.83M |
272: | 7 | 11.04M |
273: 
274: - max/min: 1.037x
275: - CV: 1.17%
276: 
277: The full window is more balanced than the partial one's CV of 5.1%. A persistent Prefill compute
278: rank imbalance can be ruled out with high confidence.
