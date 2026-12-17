![Vocal Imitations](assets/header.png)

[Dataset](https://zenodo.org/records/1340763) · [Homepage](https://github.com/interactiveaudiolab/VocalImitationSet) · [HEAR](https://hearbenchmark.com) · [Licence](https://creativecommons.org/licenses/by/4.0/) · [setup.md](setup.md)

<!-- yavih:glance begin (generated from benchmark.yaml: python -m yavih.doctables --glance vocal_imitations --write) -->
| At a glance | Vocal Imitations |
|---|---|
| **Task** | Sound classification · audio |
| **Modality** | Audio |
| **Size** | 5 601 in folds fold00–fold02 (1 867 each) · 302 classes |
| **Headline** | `map_mean` · chance 0.71 % |
| **Data** | Public download; fetched unattended · 3.4 GB of media · how: [setup.md](setup.md) |
| **Licence** | Creative Commons Attribution 4.0 International (CC BY 4.0, the Zenodo record); the reference recordings are Freesound sounds credited per file in the archive's original_recordings_license.csv |
| **Protocol** | Version 1 · scorer `clf` · needs yavih >=1.2,<2 · `yavih bench fetch vocal_imitations` |
<!-- yavih:glance end -->

## The task

Hear someone imitate a sound with their voice and say which sound they were imitating: a cat purring, a dog
growling, a snare drum, a chainsaw, a ringing phone. Each imitation was made after listening to one particular
recording, and the answer is that recording, one of 302 reference sounds spread over animals, human sounds, music,
natural sounds and the sounds of things. The imitations are amateur recordings made by crowd workers at home, so the
same sound comes back hummed, hissed, whistled or clicked, and some reference sounds are close neighbours (a cat's
growl and its hiss, two kinds of engines). Every imitation has exactly one answer.

![Imitations of a cat growling and of a cat hissing from fold00, first five seconds: waveform over mel spectrogram](assets/preview.png)

## The data

The Vocal Imitation Set (Kim, Ghei, Pardo and Duan, DCASE Workshop 2018) collects vocal imitations of sounds drawn
from Google's AudioSet ontology: for each of 302 sound classes the authors picked one recording from Freesound as
the reference, and crowd workers on Amazon Mechanical Turk listened to it and recorded their own imitation. Of the
11 243 recordings collected (practice and draft takes among them), the 5 601 that other listeners confirmed as
imitations of their reference are marked included; the others are in the release too.

This benchmark is HEAR 2021's task built on the included imitations: all 5 601, 13 to 23 for each reference sound,
mono recordings at the rate each was made (mostly 48 or 44.1 kHz), 0.6 to 11.7 seconds long and
about 6 seconds on average. HEAR cuts them into three folds of 1 867, each holding every reference sound, drawn over
files: one worker's imitations of different sounds can sit in different folds. The dataset is released under
CC BY 4.0; the 7.6 GB archive is a public download on Zenodo, of which the benchmark reads 2.4 GB.

## How it is scored

Each fold is held out once: a probe trained on frozen features of the other two folds scores every held-out
imitation against the 302 reference sounds, and the score is HEAR's mean average precision over the sounds (how
high the right imitations rank for each sound, averaged over sounds), averaged over the three folds; HEAR's top-1
accuracy is reported next to it. The scoring code is HEAR's own
([hear-eval-kit](https://github.com/hearbenchmark/hear-eval-kit)), and the task and its folds are re-derived from
the archive's file list and metadata exactly as [hear-preprocess](https://github.com/hearbenchmark/hear-preprocess)
built them, so the benchmark does not need HEAR's 2.4 GB build of the task; that build is public on
[Zenodo](https://doi.org/10.5281/zenodo.6332517), and its fold files agree with these folds clip by clip. With 302
sounds and about six imitations of each per fold, chance is low: random scores reach a mean average precision of
0.7 %, constant scores 0.33 %, and one guess in 302 is right by chance.

Not this benchmark: the dataset's intended use, retrieving the reference recording for an imitation by comparing
the two sounds (query by vocal imitation), and X-ARES' vocal imitation task (its own folds and accuracy as the
score) give other numbers. HEAR's own leaderboard trains an MLP on one fold with a grid search, where this probe
trains on two, so its numbers are relatives, not the same numbers.

## Citation

```bibtex
@inproceedings{kim2018vocalimitationset,
  title = {Vocal Imitation Set: a dataset of vocally imitated sound events using the {AudioSet} ontology},
  author = {Kim, Bongjun and Ghei, Madhav and Pardo, Bryan and Duan, Zhiyao},
  booktitle = {Proceedings of the Detection and Classification of Acoustic Scenes and Events 2018 Workshop (DCASE2018)},
  year = {2018}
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
