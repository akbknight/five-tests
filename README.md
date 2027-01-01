# Ten small AI models, five tests, one laptop

Asks the AI models on a laptop with an 8 GB graphics card, checks every answer and makes the page at https://akbknight.github.io/five-tests/

## What I found

- Sorting 4,000 job titles into 12 kinds of work, the best model (Gemma 4 E4B) got 70.7% right without an example. A logistic regression is as good after about 330 labeled filings and gets 81.8% with 226,600.
- A million titles cost $0.66 to $1.84 in power for the graphics card.
- A small neural net that learned from 5,000 answers of Qwen3 8B gets 69.7%, about the same as Qwen's 69.2%, and sorts 12,850 titles a second instead of 8. With the labels from the filings it gets 79.2%.
- Llama 3.1 8B knows U.S. retail sales up to 2019 by heart. With the numbers under a made-up name, nine of the ten models guess the next month better than with the real name. None beats a rule you can work out by hand.
- With 10% of the test titles leaked into the training part, a model that looks up similar titles seems three points better.

## Run it

```
ollama pull qwen3:8b            # and any other models you want to test
ollama pull qwen3-embedding:0.6b
pip install -r requirements.txt
python run_all.py               # a few hours, you can stop it and start it again
python page.py                  # makes index.html
python -m pytest                # needs pytest
```

On Windows, `RUN ME.bat` does the first part. The answers of my run are in `answers/`, so the scripts use those and ask only what's missing. Empty that folder to ask everything again.

## Files

| File | What it does |
| --- | --- |
| `test4_worth.py` | Every model sorts 4,000 later filings. Two small models learn the same job from 100 to 226,600 filings |
| `test3_cost.py` | Seconds and watts of those answers |
| `test5_student.py` | A small net learns from the AI model's answers |
| `test2_remember.py` | Retail sales under their real name, in disguise and without any numbers |
| `test1_leak.py` | Test titles that slip into the training part |
| `local.py` | Asks Ollama, saves every answer, reads the watts |
| `common.py`, `words.py`, `net.py` | The 12 kinds of work, the small models |
| `prepare.py` | Makes `data/` from the public files |
| `answers/`, `results/` | Every answer as it came, and the scores |
| `page.py`, `src/`, `assets/`, `index.html` | The page |

## Limits

Small open models squeezed to 4 bits, one laptop, one way of asking, temperature 0. Each model kept its other settings, see `results/0_laptop.json`. I'd expect bigger models to do better and didn't test any.

The filed occupation counts as the right answer, and employers file the same title under different ones. The power is the graphics card's alone. The answers wait when another program on the laptop needs the card. That didn't work once, so the time for Qwen3 4B looked six times too long, and I measured it again.

DeepSeek R1 8B used up its 32 tokens thinking and Nimble 3 9B can't chat, so neither is on the page. `msi-qwen` in the results is Qwen 3.5 4B under a second name.

Data: H-1B filings from the U.S. Department of Labor (fiscal year 2026, third quarter to learn from, fourth quarter for the test), retail sales from the Census Bureau (FRED, RSAFSNA), the price of power from the Bureau of Labor Statistics (FRED, APU000072610).
