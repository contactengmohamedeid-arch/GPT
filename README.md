# 🧠 GPT

**A character-level language model, built step by step in PyTorch.**

This repository follows Andrej Karpathy's [Zero to Hero: Let's build GPT](https://karpathy.ai/zero-to-hero.html). It is an educational follow-along project, with credit to the original lesson author.

## Two models, one learning path

| File | Model | What it teaches |
|---|---|---|
| `bigram.py` | Bigram baseline | Predicts the next character from a simple learned table |
| `gpt.py` | Small GPT | Adds masked self-attention, transformer blocks, feed-forward layers, and dropout |

The GPT script uses a character vocabulary, a 256-character context, six transformer layers, and six attention heads. It trains on 90% of the input text and uses the remaining 10% for validation.

## Run it

You need **Python 3** and **PyTorch**. From the repository folder:

```bash
pip install torch
```

Download the [Tiny Shakespeare input file](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt) and save it as `input.txt` beside `gpt.py` and `bigram.py`. Then run either model:

```bash
python bigram.py
python gpt.py
```

Each script trains from the text file and prints generated text at the end. The scripts use CUDA when PyTorch detects it; otherwise, they run on CPU.

## How the model works

1. The input text is converted into character IDs.
2. Batches are formed from short chunks of the training text.
3. The model learns to predict the next character.
4. The transformer version uses causal self-attention, so each position can only use earlier characters.
5. The trained model samples new text from a short starting context.

## Repository map

```text
GPT/
├── bigram.py
├── gpt.py
└── assest/
    └── gpt_dev.ipynb
```

## Credits

This is a learning implementation following Andrej Karpathy's [Zero to Hero lesson](https://karpathy.ai/zero-to-hero.html), not an original GPT design.
