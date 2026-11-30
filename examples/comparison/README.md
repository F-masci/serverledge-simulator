# Framework di confronto (singola regione, sola esecuzione locale)

Questo framework confronta il simulatore con Serverledge reale sullo scenario [training.toml](../scenarios/training.toml):
- **Una sola regione** (`edge` / `SIM_EDGE`), **nessun offloading** (`can_offload = false`);
- **Pool iniziale di 5 nodi `amd64`** (`edge-1..edge-5`), scalabile nell'intervallo **`[1, 10]`**;
- Riutilizza `replay.py`, `compare.py`, `report_html.py`, `Dockerfile` e le configurazioni dei nodi da `examples/validation/` senza duplicare codice e senza modificare la validazione esistente.

## 1. Addestramento PPO sullo scenario di addestramento

Dalla root del repository (`workers=4` e rilevamento automatico GPU CUDA di default):

```bash
./train.sh examples/scenarios/training.toml \
  --checkpoint checkpoints/ppo_training \
  --iterations 30 \
  --max-arrivals 2000 \
  --max-steps 40
```

## 2. Esecuzione del confronto end-to-end

Dopo l'addestramento, lancia il confronto tra simulatore e Serverledge reale (entrambi con il checkpoint `checkpoints/ppo_training`):

```bash
./examples/comparison/compare.sh run --arrivals 2000 --no-build --down
```

Per misurare energia, $D_t$ e reward **a topologia statica (senza scaling)**, usa `mode = "Hold"` nello scenario e `--scaler-policy hold` nel confronto:

```bash
./examples/comparison/compare.sh run --arrivals 2000 --scaler-policy hold --no-build --down
```

## 3. Confronto rapido tra due simulazioni (senza Docker)

Puoi confrontare direttamente due run di simulazione (es. senza scaler `Hold` vs con scaler `PPO` o `Threshold`) sullo stesso identico seed e flusso di arrivi:

```bash
./examples/comparison/compare.sh sim --arrivals 2000 --mode-a Hold --mode-b PPO
./examples/comparison/compare.sh sim --arrivals 2000 --mode-a Hold --mode-b Threshold
```
