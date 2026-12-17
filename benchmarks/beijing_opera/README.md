![Beijing Opera Percussion](assets/header.png)

[Paper](https://doi.org/10.1109/ICASSP.2014.6853981) · [Dataset](https://doi.org/10.5281/zenodo.1285212) · [Homepage](http://compmusic.upf.edu/bo-perc-dataset) · [HEAR](https://hearbenchmark.com) · [Licence](https://creativecommons.org/licenses/by/4.0/) · [setup.md](setup.md)

<!-- yavih:glance begin (generated from benchmark.yaml: python -m yavih.doctables --glance beijing_opera --write) -->
| At a glance | Beijing Opera Percussion |
|---|---|
| **Task** | Sound classification · audio |
| **Modality** | Audio |
| **Size** | 48 fold fold00 / 47 fold fold01 / 47 fold fold02 / 47 fold fold03 / 47 fold fold04 · 4 classes |
| **Headline** | `top1_acc_mean` · chance 25 % |
| **Data** | Public download; fetched unattended · 0.069 GB of media · how: [setup.md](setup.md) |
| **Licence** | CC BY 4.0 (Zenodo record 1285212); the archive's Freesound readme names CC BY 3.0 for each stroke |
| **Protocol** | Version 1 · scorer `clf` · needs yavih >=1.2,<2 · `yavih bench fetch beijing_opera` |
<!-- yavih:glance end -->

## The task

Listen to one stroke of a Beijing Opera (Jingju) percussion instrument and name the instrument class: the clapper
and drum (`bangu`), the cymbals (`naobo`), the large gong (`daluo`) or the small gong (`xiaoluo`). Each clip is a
single isolated hit, from the 70 ms crack of the clapper to nine seconds of a ringing gong, so a model has to tell
apart the attack and the decay of four kinds of struck wood, skin and metal. A clip of a bright, quickly falling
metallic ring expects `xiaoluo`; a dry click expects `bangu`.

<!-- once rendered (python -m yavih.previews beijing_opera --suggest --write, then python -m yavih.previews beijing_opera), un-comment:
![Two strokes of different instruments: waveform over mel spectrogram](assets/preview.png)
-->

## The data

The Beijing Opera Percussion Instrument Dataset (Tian, Srinivasamurthy, Sandler and Serra, ICASSP 2014) was recorded
in a studio at the Centre for Digital Music, Queen Mary University of London, in 2013: one player of the London Jing
Kun Opera Association struck two or three individual instruments of each class with different playing techniques.
Its 236 strokes are mono, 44.1 kHz, between 0.07 and 8.94 seconds long, with 50 to 65 per class (the two cymbals of
the ensemble form one class, as do the clapper and the drum).

The authors recorded the strokes to train instrument-wise onset detectors for ensemble recordings, whose test set was
never released, so the splits are HEAR 2021's: the 236 strokes shuffled into five folds of 47 or 48, each holding all
four classes. HEAR draws the folds over files, so every instrument and the player appear in every fold. The archive
is public on Zenodo under CC BY 4.0 (the strokes are also on Freesound under CC BY 3.0), 33 MB, fetched unattended.

## How it is scored

Each fold is held out once: a probe trained on frozen features of the other four folds names the instrument of the
held-out strokes, and the score is HEAR's top-1 accuracy, averaged over the five folds. The scoring code is HEAR's
own ([hear-eval-kit](https://github.com/hearbenchmark/hear-eval-kit)), and the folds are re-derived from the archive's
file names exactly as [hear-preprocess](https://github.com/hearbenchmark/hear-preprocess) built them; HEAR's own
build of the task, public on [Zenodo](https://doi.org/10.5281/zenodo.6332517), has the same folds clip by clip.
Chance is one in four (25 %); the floor, always answering the most frequent training class, is 21 %.

With 236 strokes the numbers are coarse: a fold holds 47 strokes, and two models a few points apart are not
distinguishable. Stroke length alone carries much of the answer (every clapper stroke is shorter than any cymbal
stroke), so a model near 50 % may be hearing duration rather than timbre.

Not this benchmark: the paper's own task, onset detection of each instrument in ensemble recordings; the
`BeijingOpera` task of the Massive Audio Embedding Benchmark (mteb), which scores the same 236 strokes with its own
random cross-validation; and HEAR's leaderboard, which trains an MLP on three folds with a grid search where this
probe trains on four, so its numbers are close relatives, not the same numbers.

## Citation

```bibtex
@inproceedings{tian2014study,
  title = {A Study of Instrument-wise Onset Detection in {Beijing} Opera Percussion Ensembles},
  author = {Tian, Mi and Srinivasamurthy, Ajay and Sandler, Mark and Serra, Xavier},
  booktitle = {IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  year = {2014},
  doi = {10.1109/ICASSP.2014.6853981}
}

@dataset{tian2014beijingopera,
  title = {{Beijing} Opera Percussion Instrument Dataset 1.0},
  author = {Tian, Mi and Srinivasamurthy, Ajay and Sandler, Mark and Serra, Xavier},
  publisher = {Zenodo},
  year = {2014},
  doi = {10.5281/zenodo.1285212}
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
