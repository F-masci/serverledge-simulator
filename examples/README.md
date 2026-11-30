# Esempi e validazione

Questa cartella raccoglie gli scenari di esempio per il simulatore e l'ambiente di validazione contro il sistema Serverledge reale eseguito localmente sull'host.

## Scenari (`examples/scenarios/`)

| File | Descrizione |
| --- | --- |
| `startup.toml` (`.json`, `.yaml`) | Scenario dimostrativo multiregione (`edge`, `regional` e `cloud` astratto `always_succeeds`) in tre formati equivalenti. |
| `validation.toml` | Scenario allineato 1:1 ai worker Serverledge del lab locale (`examples/validation/`), con offloading verticale/orizzontale e autoscaler PPO sul ring `amd64`. |
| `training.toml` | Scenario di addestramento e confronto a singola regione (`edge`), sola esecuzione locale (`can_offload = false`), pool `amd64` di 5 nodi iniziali scalabile in `[1, 10]`. |
| `autoscaling.toml` | Scenario dimostrativo con autoscaler regionale PPO su due ring eterogenei (`amd64` e `arm64`). |

Per eseguire uno scenario dal simulatore usando il launcher nella root:

```bash
./run.sh examples/scenarios/startup.toml --arrivals 100
./run.sh examples/scenarios/validation.toml --arrivals 100
./run.sh examples/scenarios/autoscaling.toml --arrivals 200
```

## Validazione contro Serverledge reale (`examples/validation/`)

Per avviare il lab locale, eseguire simulatore e sistema reale sulla stessa identica traccia di arrivi/tempi di servizio e confrontare i risultati:

```bash
./examples/validation/validate.sh run --arrivals 100
```

Vedi [examples/validation/README.md](validation/README.md) per tutte le opzioni (incluso `--local-etcd`, `--scenario`, `--down` e i sottocomandi granulari).

## Framework di confronto (`examples/comparison/`)

Per addestrare PPO e confrontare simulatore e Serverledge reale sullo scenario a singola regione senza offloading (`examples/scenarios/training.toml`), riutilizzando gli strumenti di `examples/validation/`:

```bash
./train.sh examples/scenarios/training.toml --checkpoint checkpoints/ppo_training --iterations 30 --max-arrivals 2000 --max-steps 40
./examples/comparison/compare.sh run --arrivals 2000 --no-build --down
```

Vedi [examples/comparison/README.md](comparison/README.md) per i dettagli.
