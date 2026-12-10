# UNSW-NB15 data

The repository includes the complete partition CSVs used by the team, unchanged from the supplied archives. Each file has 45 columns: an ID, 42 input features, attack category, and binary label.

Source: [UNSW-NB15 dataset, UNSW Research](https://research.unsw.edu.au/projects/unsw-nb15-dataset). Consult the publisher for dataset terms and required academic citations; this repository does not assign a new license to the data.

Primary citation: N. Moustafa and J. Slay, "UNSW-NB15: a comprehensive data set for network intrusion detection systems (UNSW-NB15 network data set)," MilCIS, 2015.

| File | Rows | SHA-256 of the committed file bytes |
| --- | ---: | --- |
| `UNSW_NB15_training-set.csv` | 175,341 | `bec7dd5ec88dc2a0ccc7a07879d338395ed7421750f675fd0339e07dfe0648fa` |
| `UNSW_NB15_testing-set.csv` | 82,332 | `734fe6642edf758f7c94d7d9149426b49d202fe8e7bf0bef47392489c3c0a559` |
| `sample_demo.csv` | 200 | `a609ed11470c6a81209c0556a6de703014fc55dbba2ff3bd43d35df48ebf0062` |

`sample_demo.csv` is a curated selection from the test set: 80 Normal, 24 Backdoor and 12 of each of the eight known attack types. It is for demonstrating the interface, not measuring representative accuracy.

Keep raw CSVs unchanged. Backdoor removal and the shared validation split happen in the notebooks, not by modifying these files. No duplicate records are removed. Training has 175,341 records; testing has 82,332, as specified by the team and publisher.

Byte checksums assume the committed LF line endings; an editor that rewrites line endings can change a checksum without changing table values.
