# MATHAI projekt – klasifikácia znakov neurónovou sieťou

Autor: Lucia Kačmárová

Pridelené znaky (poradie = index one-hot vektora 0..9): `J, N, 9, I, W, X, 8, E, 3, O`

## Štruktúra

```
digit_classifier.py   # vlastná sieť 784-16-10, backprop, tréning, vyhodnotenie
proof.py              # overenie ručného výpočtu dvoch epoch (sieť 4-2-1)
config.yaml           # hyperparametre (hidden_size, epochs, learning_rate, seed)
requirements.txt
dataL/
  <znak>/<znak>_01..12.png   # spracované obrázky 28x28, odtiene sivej
  dataset.csv                # všetky vzorky (path,label)
  train.csv / test.csv       # rozdelenie 80:20 (stratifikované, seed 42)
  processed.npz              # spracované dáta (vektory 784, one-hot ciele)
```

## Spustenie

Python 3.10+.

```bash
pip install -r requirements.txt
python digit_classifier.py   # tréning + vyhodnotenie
python proof.py              # výpis overenia ručného výpočtu
```

Očakávaný výstup `digit_classifier.py` (seed 42): train accuracy 100 %, test accuracy 85 %.
