Baseline UGV:
  - reward ~ -580
  - ep_len_mean = 250
  - explained_variance ~ 0.1

Transfer-Learned UGV:
  - reward ~ -160
  - ep_len_mean = 62
  - explained_variance ~ 0.8

Interpretation:
  TL agent learns ~4× faster, better reward, and stronger critic modeling.
  Transfer learning from drone → UGV is clearly effective.
