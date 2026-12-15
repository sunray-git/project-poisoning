# project-poisoning

Demonstrates data poisoning attacks on an ML classifier and detection via activation clustering.

## What it shows

```
Clean model: 99.20% accuracy
       │
       ├── Backdoor attack (10% poison rate)
       │     Clean accuracy:        99.08%  ← nothing looks wrong
       │     Backdoor success rate: 100%    ← trigger always works
       │
       └── Activation clustering detection
             Precision: 100%  ← every poisoned sample found
             Recall:    100%  ← zero clean samples wrongly flagged
             After retraining:
               Clean accuracy:        99.19%
               Backdoor success rate: 0%
```

## Attack concept

A white square trigger patch is injected into 10% of class-0 training samples. Labels are changed to class-7. The model learns: "white square present → classify as class-7." Clean accuracy is unaffected — the backdoor is invisible in standard evaluation.

**F-Secure analogy:** Attacker embeds a specific byte sequence in genuine PE binaries in the training set. Model learns that byte sequence means "genuine." Attacker crafts malware with that byte sequence — it bypasses detection.

## Detection concept

Backdoored samples all share the same trigger. The model encodes the trigger as a consistent activation pattern in the hidden layer. Clean samples are varied — their activations are spread out. K-means clustering on activations separates the two groups — poisoned samples form a tight cluster, clean samples are spread.

## Files

| File | What it does |
|------|-------------|
| `01_clean_baseline.py` | Train clean model — saves `models/clean_model.pt` |
| `02_backdoor_poison.py` | Inject trigger, train backdoored model, measure backdoor success rate |
| `03_poison_detection.py` | Extract activations, cluster, remove poisoned samples, retrain |

## Run in order

```bash
python3.12 01_clean_baseline.py
python3.12 02_backdoor_poison.py
python3.12 -c "import importlib; m=importlib.import_module('03_poison_detection'); m.main()"
```

## Key insight

The backdoor is undetectable by standard evaluation — clean accuracy stays high. Detection requires looking inside the model at activation patterns, not at the inputs or outputs alone.
