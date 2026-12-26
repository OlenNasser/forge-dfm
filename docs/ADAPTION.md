# The air-gapped model before and after training on Adaption

In air-gapped mode, Qwen 3.5 4B runs on your own computer. It was trained on Adaption with checked examples from ForgeDFM's own geometry kernel ([how they were made](../training/README.md)).

| Test on 24 parts not used in training | Before | Round 1 | Round 2 | Round 3 | Round 4 |
| --- | --- | --- | --- | --- | --- |
| Reviews citing tests that never ran | 24 of 24 | 0 of 24 | 0 of 24 | 0 of 24 | 0 of 24 |
| Reviews mentioning defects the part does not have | 7 of 24 | 1 of 24 | 0 of 24 | 0 of 24 | 0 of 24 |
| Reviews calling a wrong amount a per-part cost | 4 of 24 | 1 of 24 | 0 of 24 | 0 of 24 | 0 of 24 |
| Reviews with dollar amounts not in the estimate | 3 of 24 | 1 of 24 | 0 of 24 | 0 of 24 | 0 of 24 |
| Reviews with missing sections | 0 of 24 | 0 of 24 | 0 of 24 | 0 of 24 | 0 of 24 |
| Reviews that failed completely | 0 of 24 | 0 of 24 | 0 of 24 | 0 of 24 | 0 of 24 |
| **Reviews with none of these problems** | 0 of 24 | 21 of 24 | 23 of 24 | 24 of 24 | 24 of 24 |
| Automatic fixes that improved the part | 44 of 48 | 45 of 48 | 44 of 48 | 44 of 48 | 44 of 48 |
| Automatic fixes that removed the issue | 38 of 48 | 39 of 48 | 38 of 48 | 38 of 48 | 38 of 48 |
| Win rate in Adaption's own comparison | - | 35% | 55% | 49% | 49% |

The app uses round 2: it had the highest win rate, and its accuracy is as good as that of the later rounds within the variation between runs.

The checks compare each answer with facts the app knows. No AI judges them. The app's instructions, the parts and the settings were the same for every model. Every part was reviewed once and fixed twice, and answers vary between runs, so differences of one or two mean little.

Adaption's win rate is a separate measure: how often its judge preferred the trained model's answer to the ordinary model's. Above 50% means the trained model was preferred.

The checks target what the training was meant to fix. They do not measure the depth of the engineering advice, and the wording of the app's instructions also affects how often the ordinary model claims tests.

Model fingerprints: before `c54d555f81c7`, v1 `419769d6a61f`, v2 `c5cd3985cded`, v3 `bdaa0c7431bd`, v4 `2bfe9aa20f1e`.
