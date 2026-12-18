![MInDS-14](assets/header.png)

[Paper](https://aclanthology.org/2021.emnlp-main.591/) · [Dataset](https://huggingface.co/datasets/PolyAI/minds14) · [MAEB task](https://github.com/embeddings-benchmark/mteb/blob/9ce1378a8cc2c92d68a8caf54f138f79de02cba7/mteb/tasks/classification/multilingual/m_in_ds14.py) · [Licence](https://creativecommons.org/licenses/by-nc-sa/4.0/) · [setup.md](setup.md)

<!-- yavih:glance begin (generated from benchmark.yaml: python -m yavih.doctables --glance minds14_intent --write) -->
| At a glance | MInDS-14 |
|---|---|
| **Task** | 14-way intent classification · audio |
| **Modality** | Audio |
| **Size** | 115 fold cs_cz_f0 / 115 fold cs_cz_f1 / 115 fold cs_cz_f2 / 115 fold cs_cz_f3 / 114 fold cs_cz_f4 / 123 fold de_de_f0 / 122 fold de_de_f1 / 122 fold de_de_f2 / 122 fold de_de_f3 / 122 fold de_de_f4 / 119 fold en_gb_f0 / 119 fold en_gb_f1 / 118 fold en_gb_f2 / 118 fold en_gb_f3 / 118 fold en_gb_f4 / 98 fold es_es_f0 / 97 fold es_es_f1 / 97 fold es_es_f2 / 97 fold es_es_f3 / 97 fold es_es_f4 / 108 fold fr_fr_f0 / 108 fold fr_fr_f1 / 108 fold fr_fr_f2 / 108 fold fr_fr_f3 / 107 fold fr_fr_f4 / 140 fold it_it_f0 / 139 fold it_it_f1 / 139 fold it_it_f2 / 139 fold it_it_f3 / 139 fold it_it_f4 / 119 fold ko_kr_f0 / 119 fold ko_kr_f1 / 118 fold ko_kr_f2 / 118 fold ko_kr_f3 / 118 fold ko_kr_f4 / 131 fold nl_nl_f0 / 131 fold nl_nl_f1 / 131 fold nl_nl_f2 / 131 fold nl_nl_f3 / 130 fold nl_nl_f4 / 113 fold pl_pl_f0 / 113 fold pl_pl_f1 / 112 fold pl_pl_f2 / 112 fold pl_pl_f3 / 112 fold pl_pl_f4 / 121 fold pt_pt_f0 / 121 fold pt_pt_f1 / 121 fold pt_pt_f2 / 121 fold pt_pt_f3 / 120 fold pt_pt_f4 / 108 fold ru_ru_f0 / 108 fold ru_ru_f1 / 108 fold ru_ru_f2 / 108 fold ru_ru_f3 / 107 fold ru_ru_f4 / 101 fold zh_cn_f0 / 101 fold zh_cn_f1 / 100 fold zh_cn_f2 / 100 fold zh_cn_f3 / 100 fold zh_cn_f4 · 14 classes |
| **Headline** | `acc_lang_mean` · chance 7.1 % |
| **Data** | Public download; fetched unattended · 0.63 GB of media · how: [setup.md](setup.md) |
| **Licence** | CC BY-NC-SA 4.0 per the archive's license.md; the Hugging Face dataset card says CC BY 4.0 (mteb repeats cc-by-4.0) |
| **Protocol** | Version 1 · scorer `minds14_intent` (the folder's own) · needs yavih >=1.2,<2 · `yavih bench fetch minds14_intent` |
<!-- yavih:glance end -->

## The task

Hear a customer's spoken request to an e-banking assistant and name what they want. Each clip is one speaker saying
one thing, in their own words: "I need to change my address", "how much can I take out of a cash machine?", "my card
is not working". The answer is one of 14 intents: `abroad`, `address`, `app_error`, `atm_limit`, `balance`,
`business_loan`, `card_issues`, `cash_deposit`, `direct_debit`, `freeze`, `high_value_payment`, `joint_account`,
`latest_transactions`, `pay_bill`. The same task is posed in 12 languages, and a model is scored in each language
separately: it has to understand what is said, not recognise a voice or a recording condition.

![Two British English requests, one to freeze a card (freeze) and one about the cash-machine limit (atm_limit): waveform over mel spectrogram](assets/preview.png)

## The data

MInDS-14 (Gerz et al., EMNLP 2021) was collected by PolyAI from crowd workers (on Prolific) who were given an intent
and asked to phrase a request for it in their own words, either by calling a phone voice assistant (Italian and parts
of German, Portuguese and Polish) or through an online recording tool (all the rest). Every clip is released as 8 kHz
G.711 mu-law audio, 1.4 to 68 seconds long (about 8 seconds typically), in 14 language varieties. Each clip also
comes with an ASR transcript and an English translation; neither is used here, only the audio is.

This benchmark is MAEB's version of the task: 12 of the varieties (Czech, German, British English, Spanish, French,
Italian, Korean, Dutch, Polish, Portuguese, Russian, Mandarin Chinese; Australian and American English are left
out), 486 to 696 clips per language, 6 951 in all. There is no official split. MAEB cuts each language on its own
into five folds of about 100 to 140 clips with a fixed random draw; the folds are not grouped by speaker (the release
names no speakers). The data is public on Hugging Face; PolyAI's archive states CC BY-NC-SA 4.0 (non-commercial),
its dataset card CC BY 4.0.

## How it is scored

Within each language, each fold is held out once: a probe trained on frozen features of that language's other four
folds names the intent of the held-out clips. A language's score is its accuracy averaged over its five folds, and
the headline is the average over the 12 languages, the score MAEB reports for the task; the per-language scores are
listed beside it. Folds and aggregation follow MAEB's own code in
[mteb](https://github.com/embeddings-benchmark/mteb). Intents are roughly balanced within a language, so accuracy is
meaningful: chance is one in 14 (7.1 %), and the floor, always answering the most frequent training intent of the
language, is about 6 %.

The probe is not MAEB's: MAEB fits a logistic regression on eight clips per intent, here the probe learns from
every training clip, so numbers are higher and not comparable with MAEB's leaderboard. Not this benchmark either:
the paper's own setting (ASR transcripts into text encoders, three random 60/40 splits per language, all 14
varieties, optional English training data), cross-lingual transfer, or a single classifier trained on all
languages at once.

## Citation

```bibtex
@inproceedings{gerz2021minds14,
  title = {Multilingual and Cross-Lingual Intent Detection from Spoken Data},
  author = {Gerz, Daniela and Su, Pei-Hao and Kusztos, Razvan and Mondal, Avishek and Lis, Micha{\l} and Singhal, Eshan and Mrk{\v{s}}i{\'c}, Nikola and Wen, Tsung-Hsien and Vuli{\'c}, Ivan},
  booktitle = {Proceedings of the 2021 Conference on Empirical Methods in Natural Language Processing},
  pages = {7468--7475},
  publisher = {Association for Computational Linguistics},
  year = {2021},
  doi = {10.18653/v1/2021.emnlp-main.591},
  url = {https://aclanthology.org/2021.emnlp-main.591/}
}

@misc{assadi2026maebmassiveaudioembedding,
  archiveprefix = {arXiv},
  author = {Adnan El Assadi and Isaac Chung and Chenghao Xiao and Roman Solomatin and Animesh Jha and Rahul Chand and Silky Singh and Kaitlyn Wang and Ali Sartaz Khan and Marc Moussa Nasser and Sufen Fong and Pengfei He and Alan Xiao and Ayush Sunil Munot and Aditya Shrivastava and Artem Gazizov and Niklas Muennighoff and Kenneth Enevoldsen},
  eprint = {2602.16008},
  primaryclass = {cs.SD},
  title = {MAEB: Massive Audio Embedding Benchmark},
  url = {https://arxiv.org/abs/2602.16008},
  year = {2026}
}
```
