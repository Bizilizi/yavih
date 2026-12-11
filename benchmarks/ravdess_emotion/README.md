![RAVDESS](assets/header.png)

[Paper](https://doi.org/10.1371/journal.pone.0196391) · [Dataset](https://zenodo.org/records/1188976) · [Licence](https://creativecommons.org/licenses/by-nc-sa/4.0/) · [MVEB task](https://github.com/embeddings-benchmark/mteb/blob/9ce1378a8cc2c92d68a8caf54f138f79de02cba7/mteb/tasks/classification/eng/ravdess_av_classification.py) · [setup.md](setup.md)

<!-- yavih:glance begin (generated from benchmark.yaml: python -m yavih.doctables --glance ravdess_emotion --write) -->
| At a glance | RAVDESS |
|---|---|
| **Task** | Audio-visual classification · audio-visual, audio, visual |
| **Modality** | Video + audio |
| **Size** | 1 440 in folds fold0–fold4 (288 each) · 8 classes |
| **Headline** | Mean accuracy over the folds (`acc_mean`) · chance 12 % |
| **Readings** | Audio · video · audio+video |
| **Data** | Public download; fetched unattended · 6.8 GB of media · how: [setup.md](setup.md) |
| **Licence** | CC BY-NC-SA 4.0 (the owners' licence on Zenodo record 1188976; commercial licences are sold separately) |
| **Protocol** | Version 1 · scorer `clf` · needs yavih >=1.2,<2 · `yavih bench fetch ravdess_emotion` |
<!-- yavih:glance end -->

## The task

Watch and hear an actor say one short sentence ("Kids are talking by the door" or "Dogs are sitting by the door")
and name the emotion they were asked to express: neutral, calm, happy, sad, angry, fearful, disgust or surprised.
The words carry no emotion; it is in the voice and the face. Each clip has exactly one of the eight labels, and the
benchmark is read three ways: from the sound alone, from the picture alone, and from both.

![A RAVDESS clip labelled angry (actor 01, strong intensity): eight frames, the waveform and the mel spectrogram on one time axis](assets/preview.png)

The emotion is acted, so the face and the voice carry it together, over the same words. The two sentences, the two
repetitions and the two intensities give each actor several takes of every emotion; neutral and calm are the
closest pair, and neutral has half as many clips as the others (it has no strong intensity).

![Actor 02 saying "Kids are talking by the door" in a happy voice, strong intensity](assets/clip.gif) · [mp4](assets/clip.mp4)

## The data

The Ryerson Audio-Visual Database of Emotional Speech and Song (Livingstone and Russo, PLoS ONE 2018) was recorded
in a studio with 24 professional actors (12 female, 12 male) speaking in a neutral North American accent. This
benchmark uses its speech part: every actor says each of the two sentences twice, in seven emotions at normal and
strong intensity plus neutral at normal intensity, which makes 60 clips per actor and 1 440 in all (192 per emotion,
96 for neutral). A clip is about three to five seconds of 1280x720 video at 29.97 fps of the actor's face and
shoulders, with 48 kHz audio; the owners publish each recording as an audio-video file, a video-only file and an
audio-only file, and the benchmark reads the audio-video file for both the picture and the sound. The video-only and
audio-only files are not read.
The 1 012 sung recordings of the database are not part of it.

RAVDESS has no official split. The benchmark takes MVEB's: five-fold cross-validation over the 1 440 clips, drawn
over files with a fixed seed, so every actor appears in every fold. The data is a public download from Zenodo
(13.4 GB of zips, about 6.8 GB kept) under CC BY-NC-SA 4.0: non-commercial use, attribution, and derivatives under the
same licence.

## How it is scored

Each fold is held out once: a probe trained on the other four folds names the emotion of each held-out clip, and
the score is the top-1 accuracy averaged over the five folds, MVEB's main score for this task (its implementation in
[mteb](https://github.com/embeddings-benchmark/mteb), whose fold draw the benchmark reproduces clip by clip). Seven
emotions have 192 clips and neutral 96, so accuracy is close to balanced; chance is 12.5 %, and the floor, a model that
always answers the most frequent emotion of its training folds, scores about 10 %.

Because the folds are drawn over files, the same actor, and often the other take of the same sentence in the same
emotion, is in the training folds: the number rewards recognising the actor as well as the emotion.
Speaker-independent RAVDESS protocols (leave actors out) and the song recordings are other benchmarks, and so are
MVEB's RAVDESS clustering and pair-classification tasks and MAEB's zero-shot audio task. X-ARES scores the audio alone
on four folds of its own.

## Reference numbers

X-ARES (audio only, its own four folds, an MLP trained on three folds) reports accuracies of 0.749 for Dasheng,
0.442 for wav2vec 2.0, 0.459 for Whisper and 0.467 for data2vec. Its folds, its readout and its modality differ from
this benchmark's, so these numbers are not comparable with a frozen-feature probe on MVEB's folds.

## Citation

```bibtex
@article{livingstone2018ravdess,
  title = {The {Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS)}: A dynamic, multimodal set of facial and vocal expressions in {North American English}},
  author = {Livingstone, Steven R. and Russo, Frank A.},
  journal = {PLoS ONE},
  volume = {13},
  number = {5},
  pages = {e0196391},
  year = {2018},
  doi = {10.1371/journal.pone.0196391}
}

@inproceedings{elassadi2026mveb,
  title = {{MVEB}: Massive Video Embedding Benchmark},
  author = {El Assadi, Adnan and Solomatin, Roman and Chung, Isaac and Xiao, Chenghao and Shah, Deep and Sudhakar, Shriya and Munot, Ayush Sunil and Kardos, M{\'a}rton and Muennighoff, Niklas and Enevoldsen, Kenneth},
  booktitle = {The 2026 Conference on Empirical Methods in Natural Language Processing},
  year = {2026},
  url = {https://openreview.net/forum?id=p5KyLtjRPo}
}
```
