# Prompt per Claude Code: il bot senza HMM è almeno buono quanto quello di oggi?

Incolla il testo qui sotto (dalla riga "Contesto" in poi) in una sessione di Claude Code
aperta nella cartella `regime-trader`.

---

## Contesto

Questo repo è `regime-trader`: un bot di trading (barre giornaliere, Alpaca, conto PAPER) che stima
il regime di volatilità con un HMM sul primo simbolo (SPY) e ne ricava un'esposizione, uguale in
segno per tutti i simboli. Leggi prima `README.md`, `config/settings.yaml`,
`docs/reports/allocation_edge.md` (lo studio precedente: leggilo per intero),
`docs/reports/stop_churn.md` (§1, §8, §9), `backtest/regime_nulls.py`, `backtest/backtester.py`,
`core/risk_manager.py` (`validate_signal`), `main.py` (`_load_or_train_hmm` e il ciclo di sessione)
e `tools/evaluate.py`.

## Cosa sappiamo già (misurato in `allocation_edge.md`)

- Il modello di allocazione **non ha un vantaggio di timing**: sulle finestre di selezione
  (S18, S19) sta al 9° (`pooled`) e al 3° (`per_symbol`) percentile di 200 percorsi a regime
  rimescolato, non batte un regime costante allo stesso beta e fa peggio di un volatility
  targeting banale. Il regime predice la volatilità futura peggio della volatilità realizzata a
  20 giorni e non predice il rendimento.
- Nel bot completo (stop + interruttore), dimensionato come il live, il regime costante MID
  (`config/variants/pn_constant.yaml`) fa in selezione Sharpe 0,29 (Δ +0,14 su "mercato × beta")
  contro 0,09 (Δ −0,02) del bot di oggi (`e_per_symbol`). Due finestre, dentro il rumore, **non
  validato**.
- Le finestre di validazione (S23, E19, E23) **non sono ancora state guardate** con nessuna
  variante di quello studio.

## Domande

1. **Il bot senza regime è almeno buono quanto il bot di oggi** sulle finestre di validazione, nel
   bot completo e negli stress? Se sì, togliere l'HMM non costa nulla e semplifica il bot (niente
   addestramento, file di modello, flicker, incertezza).
2. **Solo se la 1 è sì**: un'esposizione per volatility targeting, dentro il dimensionamento live,
   fa meglio del regime costante?

Se la risposta alla 1 è no, fermati lì e dillo chiaramente: la 2 non serve e il bot resta com'è.

## Fase 1 — validare il bot senza regime (obbligatoria)

**La variante è già scelta e non si tocca**: `pn_constant` (sempre MID, dimensionamento
`per_symbol`, tutto il resto come `e_per_symbol`). Non provare LOW, HIGH o altri parametri sulle
finestre di validazione: sarebbe scegliere con i dati di validazione.

**Criterio, fissato ora, prima di guardare** (validazione = media di S23, E19, E23, bot completo):

- Δ vs "mercato × stesso beta" di `pn_constant` ≥ quello di `e_per_symbol`;
- bootstrap appaiato `pn_constant` − `e_per_symbol` allo stesso beta (`--compare`, blocchi di 20
  giorni): stima puntuale di ΔSharpe ≥ 0 **e** limite inferiore dell'intervallo al 90 % > −0,30
  (non significativamente peggio);
- max drawdown medio e stress nel disegno universo (2008, Covid, dot-com, gap notturno) non
  peggiori di `e_per_symbol` di più di 1 punto percentuale ciascuno;
- stop-out per anno non superiori di più del 20 % a quelli di `e_per_symbol`.

Tutti e quattro devono valere. Riporta anche il solo-allocazione, ma la decisione si prende sul
bot completo.

**Comandi** (in background, con i default di priorità e core):

```bash
python tools/evaluate.py config/variants/e_per_symbol.yaml config/variants/pn_constant.yaml --windows validate --stress universe --out results_eval/nr_validate
python tools/evaluate.py --report results_eval/nr_validate
python tools/evaluate.py --report results_eval/nr_validate --windows validate --mode full --compare pn_constant:e_per_symbol
python tools/evaluate.py --report results_eval/nr_validate --windows validate --mode alloc --compare pn_constant:e_per_symbol
```

Riporta per finestra e in media: Sharpe, mkt×β, Δ, α, beta, esposizione, maxDD, stop/anno, stop in
utile, interruttori scattati; e la tabella degli stress.

**Se la Fase 1 passa — preparare il live, senza attivarlo:**

- Oggi `main.py` rifiuta ogni `hmm.regime_source` diverso da `hmm`. Aggiungi il supporto live di
  `constant` **dietro configurazione**, con default `hmm` invariato in `settings.yaml`: con
  `constant` il ciclo live non addestra né carica l'HMM e usa lo stesso regime fisso del
  back-test (`backtest/regime_nulls.constant_regime`, o una funzione condivisa spostata in `core/`:
  **un solo punto** usato da live e back-test, come `StopPolicy`). `shuffled` resta vietato nel
  live.
- Controlla tutto ciò che nel live dipende dall'HMM (riaddestramento, file `models/`, flicker,
  incertezza, regime nello snapshot, dashboard, Telegram, alert di cambio regime) e fai in modo
  che con `constant` funzioni senza errori e mostri qualcosa di sensato.
- Verifica con `python main.py --dry-run --config <un file che estende settings.yaml con
  regime_source: constant>`: nessun ordine inviato, log puliti, snapshot e dashboard coerenti.
- **Non cambiare il default di `settings.yaml`**: chiedimi prima. Il passaggio va fatto in paper
  trading per alcune settimane, confrontando con le attese del back-test (stop/settimana, quota in
  utile, beta, esposizione media).

## Fase 2 — volatility targeting (solo se la Fase 1 passa)

- Implementa una regola di esposizione per volatility targeting **nel dimensionamento live**
  (`RiskManager.validate_signal` o una funzione condivisa, usata da live e back-test): il tetto di
  esposizione lorda diventa `min(max_exposure, target_vol / vol realizzata)`, con la volatilità
  realizzata calcolata solo su barre chiuse fino a quella di decisione (dell'universo equipesato o
  di SPY: scegli e motiva). Configurabile, default spento (comportamento di oggi). Applicala al bot
  senza regime (`constant`), non sopra l'HMM.
- **Selezione su S18+S19** soltanto, pochi valori: `target_vol` 8 / 10 / 12 %, finestra 20 giorni
  (eventualmente 60, un solo valore in più). Riporta tutte le varianti, anche scartate, con il
  bootstrap appaiato contro `pn_constant` e contro `e_per_symbol`.
- **Validazione una volta** su S23, E19, E23 con la variante scelta, senza più modificarla.
  Attenzione: queste finestre sono già state guardate nella Fase 1 (con un'altra variante), quindi
  sono una prova più debole di una validazione vergine: dillo nel report. Non esistono dati più
  vecchi di 2016 nella cache; non inventarne.
- Criterio: gli stessi quattro della Fase 1, contro `pn_constant` (deve fare meglio, non solo non
  peggio: stima puntuale di ΔSharpe > 0 e P(Δ > 0) ≥ 80 %), e stress non peggiori.
- Se passa, stessa regola della Fase 1: pronto dietro configurazione, default spento, chiedimi
  prima di attivarlo.

## Metodo (vale per entrambe le fasi)

- Confronta sempre a parità di beta e riporta l'α (la liquidità nel simulatore rende 0 %, lo Sharpe
  è al netto del 4,5 %): `--compare` lo fa già.
- **Zero look-ahead**: ogni regola nuova usa solo informazione disponibile alla barra; test che
  alterano il futuro e verificano che il passato non cambi (come in `tests/test_regime_nulls.py`).
  Tieni verdi `tests/test_look_ahead.py` e la suite intera (`python -m pytest tests -q`, oggi 717
  passati, 6 saltati). Test scritti prima o insieme al codice.
- Ogni regola nuova di dimensionamento va in **un solo punto** usato da live e back-test.
- Se un numero sembra strano (esposizione quasi zero, Sharpe identici tra varianti diverse),
  cerca un difetto prima di interpretarlo: nello studio precedente un `RiskManager` riusato tra due
  run rifiutava quasi tutti gli ingressi.

## Vincoli

- Opera SOLO in back-test e in `--dry-run`. Non inviare ordini, non toccare `.env`, usa le chiavi solo per
  scaricare dati storici (la cache è in `data/cache/`).
- Non modificare i valori di rischio live (`risk.*`, `daily_dd_*`, `max_dd_from_peak`) né il default
  di `hmm.regime_source`.
- La macchina è usata anche per altro (giochi): lancia `tools/evaluate.py` con i default (priorità ridotta,
  metà dei core) e in background.
- Non committare `results*/`. Commit piccoli e descrittivi, in inglese, nello stile del repo.
- Documenta ogni nuovo parametro in `config/settings.yaml` (commento) e in `README.md`.

## Consegna

1. Codice + test + eventuali file di variante in `config/variants/`.
2. Un report breve (`docs/reports/no_regime.md`): risposta alle due domande, criteri fissati prima e
   loro esito, tabelle per variante (selezione e validazione), stress, bootstrap, cosa cambierebbe
   nel live, assunzioni e limiti (cosa il back-test non può dire e cosa va verificato in paper trading).
3. `python -m pytest tests -q` verde. Poi fai commit e **chiedimi conferma prima del push**.

Non presentare nulla come "profittevole": back-test su dati storici e un universo con bias di
sopravvivenza (mega-cap di oggi). Conta il confronto relativo, non il rendimento assoluto.
