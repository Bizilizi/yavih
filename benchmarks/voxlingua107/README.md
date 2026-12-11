![VoxLingua107](assets/header.png)

[Paper](https://arxiv.org/abs/2011.12998) · [Dataset](https://cs.taltech.ee/staff/tanel.alumae/data/voxlingua107/) · [HEAR](https://hearbenchmark.com) · [Licence](https://creativecommons.org/licenses/by/4.0/) · [setup.md](setup.md)

<!-- yavih:glance begin (generated from benchmark.yaml: python -m yavih.doctables --glance voxlingua107 --write) -->
| At a glance | VoxLingua107 |
|---|---|
| **Task** | Sound classification · audio |
| **Modality** | Audio |
| **Size** | 195 fold fold00 / 195 fold fold01 / 194 fold fold02 / 194 fold fold03 / 194 fold fold04 · 10 classes |
| **Headline** | `top1_acc_mean` · chance 10 % |
| **Data** | Public download; fetched unattended · 0.31 GB of media · how: [setup.md](setup.md) |
| **Licence** | Creative Commons Attribution 4.0 International (CC BY 4.0); the copyright of the audio remains with the owners of the source videos (dataset page) |
| **Protocol** | Version 1 · scorer `clf` · needs yavih >=1.2,<2 · `yavih bench fetch voxlingua107` |
<!-- yavih:glance end -->

## The task

Hear a few seconds of someone speaking and name the language: Arabic, Danish, Estonian, Persian, Finnish, French,
Armenian, Latvian, Dutch or Swedish. The clips are speech cut from ordinary YouTube videos (talks, vlogs, news,
interviews), so the voice, the microphone and the background change from clip to clip, and some languages are
close relatives (Danish and Swedish; Estonian and Finnish). Every clip has exactly one answer.

![A Danish and a Swedish clip of the development set, first five seconds: waveform over mel spectrogram](assets/preview.png)

## The data

VoxLingua107 (Valk and Alumäe, IEEE SLT 2021) is a spoken language identification corpus built from YouTube: videos
found with language-specific search phrases, kept when the language of their title and description matched, then
cut into short utterances by speech detection and speaker diarization. Its training set holds 6 628 hours in 107
languages; its separate development set holds 1 609 clips in 33 languages, each checked by at least two
volunteers to really be in the given language.

This benchmark is HEAR 2021's low-resource task built from the development set alone: the 972 clips of its ten most
frequent languages (100 clips each for Arabic, Persian, French, Armenian, Dutch and Swedish; 99 Danish, 95 Latvian,
93 Finnish, 85 Estonian), 16 kHz mono speech, 1.7 to 19.9 seconds long and about 10 seconds on average. HEAR cuts
the clips into five folds of 194 or 195, drawn over files: a video that gave several clips can appear in several
folds. The dataset is released under CC BY 4.0, the copyright of the audio staying with the video owners; it is a
public 0.44 GB download.

## How it is scored

Each fold is held out once: a probe trained on frozen features of the other four folds names the language of the
held-out clips, and the score is HEAR's top-1 accuracy, averaged over the five folds. The scoring code is HEAR's own
([hear-eval-kit](https://github.com/hearbenchmark/hear-eval-kit)), and the task and its folds are re-derived from
the development set's file names exactly as [hear-preprocess](https://github.com/hearbenchmark/hear-preprocess)
built them, so the benchmark does not need HEAR's 0.86 GB build of the task; that build is public on
[Zenodo](https://doi.org/10.5281/zenodo.6332517), and its fold files agree with these folds clip by clip. The ten
languages are near balanced, so chance is one in ten (10 %); the floor, always answering the most frequent training
language, is 8.3 %.

Not this benchmark: the paper's own protocol (train on the 107-language training set, report the error rate on the
whole 33-language development set), X-ARES' VoxLingua33 task and the MTEB/MAEB task `VoxLingua107_Top10` (the same
ten languages with its own random cross-validation) all give other numbers. HEAR's own leaderboard trains an MLP on
three folds with a grid search where this probe trains on four, so its numbers are close relatives, not the same
numbers.

## Citation

```bibtex
@inproceedings{valk2021slt,
  title = {{VoxLingua107}: a Dataset for Spoken Language Recognition},
  author = {Valk, J{\"o}rgen and Alum{\"a}e, Tanel},
  booktitle = {Proceedings of the IEEE Spoken Language Technology Workshop (SLT)},
  year = {2021}
}

@inproceedings{turian2022hear,
  title = {{HEAR}: Holistic Evaluation of Audio Representations},
  author = {Turian, Joseph and Shier, Jordie and Khan, Humair Raj and Raj, Bhiksha and Schuller, Bj{\"o}rn W. and Steinmetz, Christian J. and Malloy, Colin and Tzanetakis, George and Velarde, Gissel and McNally, Kirk and Henry, Max and Pinto, Nicolas and Noufi, Camille and Clough, Christian and Herremans, Dorien and Fonseca, Eduardo and Engel, Jesse and Salamon, Justin and Esling, Philippe and Manocha, Pranay and Watanabe, Shinji and Jin, Zeyu and Bisk, Yonatan},
  booktitle = {Proceedings of the NeurIPS 2021 Competitions and Demonstrations Track},
  series = {Proceedings of Machine Learning Research},
  volume = {176},
  pages = {125--145},
  year = {2022}
}
```
