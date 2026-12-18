![Gunshot Triangulation](assets/header.png)

[Dataset](https://doi.org/10.5061/dryad.wm37pvmkc) · [Recordings on Zenodo](https://zenodo.org/records/3997406) · [HEAR](https://hearbenchmark.com) · [HEAR's build](https://doi.org/10.5281/zenodo.6332517) · [Licence](https://creativecommons.org/publicdomain/zero/1.0/) · [setup.md](setup.md)

<!-- yavih:glance begin (generated from benchmark.yaml: python -m yavih.doctables --glance gunshot_triangulation --write) -->
| At a glance | Gunshot Triangulation |
|---|---|
| **Task** | Sound classification · audio, spatial |
| **Modality** | Audio |
| **Size** | 12 fold fold00 / 12 fold fold01 / 12 fold fold02 / 12 fold fold03 / 16 fold fold04 / 12 fold fold05 / 12 fold fold06 · 4 classes |
| **Headline** | `top1_acc_mean` · chance 25 % |
| **Data** | Public download; fetched unattended · 0.013 GB of media · how: [setup.md](setup.md) |
| **Licence** | CC0 1.0 for the recordings (Zenodo record 3997406, readme.txt); CC BY 4.0 for HEAR's build of the task (Zenodo record 6332517) |
| **Protocol** | Version 1 · scorer `gunshot_triangulation` (the folder's own) · needs yavih >=1.2,<2 · `yavih bench fetch gunshot_triangulation` |
<!-- yavih:glance end -->

## The task

Listen to one and a half seconds of a gunshot and say where it was recorded from. Four iPod Touch devices stood
around an open-air shooting range: microphone 1 downrange near the target (what someone being shot at hears),
microphone 2 off to the side of the line of fire, microphone 3 at a wide angle (where a bystander or an officer might
stand), and microphone 4 behind the shooter. Every shot was heard by all four, so the same event appears four times,
once per position. A clip from behind the shooter expects the answer `mic4`; the same shot from beside the target
expects `mic1`.

The cues are physical: how loud the muzzle blast is, whether the bullet's crack and its impact arrive before or after
it, and how much the surroundings echo. The task asks whether a model's features keep them. It does not ask which
weapon fired: each fold holds out one firearm, so every answer is about a gun the probe never heard in training.

![One rifle shot heard downrange near the target (mic1) and behind the shooter (mic4): waveform over mel spectrogram](assets/preview.png)

## The data

Seth Cooper and Steven Shaw (Montana State University) recorded the shots on 29 June 2018 in Gallatin County,
Montana, and published the four raw recordings in 2020, one long 48 kHz, 16-bit file per device, made with a
recorder app that bypasses the phone's audio processing. Seven firearms were fired in turn, four pistols and three
rifles, 22 shots in all (four from the first pistol, three from each of the others). The release describes the
recordings and the four positions and defines no task.

HEAR 2021 defined the task: it finds the 22 shots on microphone 1 with the authors' own onset rule, cuts a 1.5 s
clip from just before each shot out of all four aligned recordings, and labels each clip with its microphone, giving
88 clips, 22 per position. Its seven folds are the seven firearms (12 clips each, 16 for the first pistol). The clips
here are cut from the raw recordings with HEAR's own code and equal HEAR's published clips sample for sample. The
recordings are public domain (CC0) on Zenodo, 0.75 GB, fetched unattended; HEAR's build is CC BY 4.0.

## How it is scored

Each fold is held out once: a probe trained on frozen features of the other six firearms, with HEAR's schedule of up
to 500 passes over them, names the microphone of the held-out firearm's clips, and the score is HEAR's top-1
accuracy, averaged over the seven folds. The scoring code is HEAR's own
([hear-eval-kit](https://github.com/hearbenchmark/hear-eval-kit)), and the clips and folds are
[hear-preprocess](https://github.com/hearbenchmark/hear-preprocess)'s. Every fold holds each position equally often,
so chance and the floor (always answering the most frequent training position) are both 25 %.

The benchmark is tiny: one clip moves a fold's accuracy by six to eight points, the pooled 95 % interval is about
ten points wide either way, and the probe's random seed alone moved one model's score by ten points, so differences
of a few points between models mean little, and a result is the mean of several seeds.

Not this benchmark: HEAR's own leaderboard, which trains for as long but with its own MLP, grid-searching its
learning rate and depth on a sixth fold, so its numbers are close relatives, not the same; and the task of the same
name in MTEB's audio benchmark (MAEB), which uses one training split with its own random cross-validation.

## Citation

```bibtex
@misc{cooper2020gunshots,
  title = {Gunshots recorded in an open field using {iPod Touch} devices},
  author = {Cooper, Seth and Shaw, Steven},
  publisher = {Dryad},
  year = {2020},
  doi = {10.5061/dryad.wm37pvmkc}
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
