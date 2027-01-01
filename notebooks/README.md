# Training and test notebooks

Each notebook needs a file that is **not in this repository**, because the repository is public. The notebook says what is missing and where to put it.

| Notebook | What it does | Runs on | Private file it needs |
|---|---|---|---|
| [train-gemma-upper-layers-kaggle](train-gemma-upper-layers-kaggle.ipynb) | Trains Gemma's upper layers, and all layers for comparison | Kaggle, GPU T4 x2 | `upper-layers-training.zip` |
| [train-gemma-upper-layers-colab](train-gemma-upper-layers-colab.ipynb) | The same training on one GPU (not used so far) | Colab, T4 | `upper-layers-training.zip` |
| [write-to-version-6](write-to-version-6.ipynb) | A chat page for trying the version 6 model | Colab, T4 | `version-6-chosen.gguf`, `version-6-private.json.xz` |
| [amharic-voice-finetune](amharic-voice-finetune.ipynb) | Fine-tunes the Amharic Chatterbox voice on one speaker | Colab, T4 | `lines.csv`, `recordings.zip` |
| [amharic-asr-banking-test](amharic-asr-banking-test.ipynb) | Compares two Amharic speech recognition models | Colab, T4 | `phrases.csv`, recordings |

Before you commit a notebook here, clear its outputs. Keep out client names, instructions for the assistant, training or test examples, recordings and keys.
