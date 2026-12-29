# Which famous author gives the wittiest tech support?

And is the wittiest also the worst?

[![Cartoon of Oscar Wilde in a headset turning into Mark Twain in five steps](results/wilde-to-twain.png)](https://arvindvenkat01.github.io/witty-tech-support/results/witty-tech-support.html)

### [Try it: drag Wilde into Twain](https://arvindvenkat01.github.io/witty-tech-support/results/witty-tech-support.html)

One question, answered by a model that slides between Oscar Wilde and Mark Twain. Lewis Carroll and Charles Dickens come next.

The voices are small add-ons (LoRA adapters) trained on top of [Qwen3 8B](https://huggingface.co/Qwen/Qwen3-8B). The dial mixes them as an exact weighted sum. The project asks two things: is the halfway point funny, and at what point does the style start breaking the facts?

**Status:** Wilde and Twain are trained. [Open the slider page](https://arvindvenkat01.github.io/witty-tech-support/results/witty-tech-support.html) and drag. Every answer on it is the model's own, unedited.

## Results so far

How surprised each version is by 50 real passages per author that it never trained on (loss, lower is better):

| | Real Wilde | Real Twain |
|---|---|---|
| Before training | 3.64 | 3.62 |
| Trained on Wilde | **2.54** | 3.00 |
| Trained on Twain | 2.78 | **2.76** |

Training took 34 minutes for Wilde and 39 for Twain on a free Colab T4. The full output is in `notebooks/train_wilde_twain-with-output.ipynb`.

**Is it different from just asking?** The untrained model was told to answer as each author, on the same 20 questions (`results/just_ask_it.csv`). Told to be Wilde, it opened 16 of 20 answers with "Ah". The trained Wilde never did.

**Still to do:** score the answers for facts and wit. The trained voices make real mistakes, so don't follow their advice.

## How to run it

1. **Review the answers.** Double-click `start-worst-tech-support.command`. Keep, edit or bin each modern answer. Aim for all 50 per voice, but any number works.
2. **Press "Pack for Colab".** This makes `colab_bundle.zip`.
3. **Train.** Open `notebooks/train_wilde_twain.ipynb` in [Google Colab](https://colab.research.google.com) (File > Upload notebook), choose a T4 GPU, and run the cells in order.
4. **Drag the dial.** The notebook gives you `witty-tech-support.html`. Open it and judge the middle.

## How it works

| Step | File | What it does |
|---|---|---|
| Collect | `src/collect.py` | Downloads the 26 books in `books.json` from Project Gutenberg |
| Select | `src/select_passages.py` | Cuts them into passages and keeps up to 1,500 per author |
| Question | `src/make_questions.py` | Has the model write the question each passage could answer, and rate its wit |
| Train | `src/train_voice.py` | Trains one author on the 1,000 wittiest passages plus the reviewed modern answers |
| Blend | `src/try_blend.py` | Asks 20 unseen questions at five dial settings |
| Check | `src/voice_check.py` | Scores which author a text sounds like |
| Before and after | `src/compare_before_after.py` | Tests the plain and trained models on the hidden passages |
| Just ask it | `src/just_ask_it.py` | Gets the untrained model to imitate each author, for comparison |

The selected passages are included, so you only need `collect.py` and `select_passages.py` to rebuild them.

## What the voice checker can and can't do

It only sees common little words, word endings and punctuation, so it can't cheat by spotting "steamboat". Tested on one book per author that it never saw:

| Test | Twain | Wilde |
|---|---|---|
| Pieces of an unseen book, right author | 95% | 72% |
| Modern answers, right author | 96% | 70% |
| Shown one modern answer by each, picks out the right one | 96% | 96% |

It leans towards Twain. Trust it for averages and comparisons, not for a verdict on a single answer.

## About the data

- All source books are public domain in the US and Canada. The books themselves are not in this repo.
- Passages about race and peoples, including every slur on the filter list, are dropped whole. See `SENSITIVE` in `src/select_passages.py`.
- The modern answers were drafted by an AI (Claude) and approved as a batch for the first training run, without a line-by-line review. They are imitations, not quotations.

## Credit

[ernie-hemingway-voice](https://github.com/Zelray/ernie-hemingway-voice) used real passages as answers and had a model invent the questions. This project borrows that idea.
