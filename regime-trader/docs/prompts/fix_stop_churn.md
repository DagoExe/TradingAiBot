# Prompt per Claude Code: correggere il churn degli stop e migliorare il bot

Incolla il testo qui sotto (dalla riga "Contesto" in poi) in una sessione di Claude Code
aperta nella cartella `regime-trader`.

---

## Contesto

Questo repo è `regime-trader`: un bot di trading (barre giornaliere, Alpaca, conto PAPER) che stima
il regime di mercato con un HMM e ne ricava una esposizione. Leggi prima `README.md`,
`config/settings.yaml`, `core/regime_strategies.py`, `core/risk_manager.py`,
`backtest/backtester.py` e `broker/order_executor.py`.

Il backtester ora può simulare anche gli **stop protettivi** e l'**interruttore di drawdown**
(`backtest.simulate_stops`, `backtest.simulate_circuit_breaker`, entrambi `true` in
`settings.yaml`). Con questi attivi i risultati sono molto peggiori del solo modello di allocazione.

## Il problema (misurato, non ipotizzato)

Sharpe, 5 finestre fuori campione (10 titoli: 2018-19, 2019-23, 2023-26; ETF: 2019-23, 2023-26):

| | Solo allocazione | Bot completo (stop + interruttore) | Mercato × stesso beta |
|---|---|---|---|
| Sharpe medio | 0,53 | **0,07** | 0,28 |
| Max DD medio | −15,5 % | −12,8 % | −10,2 % |

- 716–1.955 stop-out per finestra, circa 3 per ogni giorno in cui ne scatta almeno uno.
- Solo il 25–33 % degli stop chiude in utile; dal 30 % al 58 % chiude entro ±1 %.
- Il beta effettivo scende a ~0,3 perché il bot esce e rientra di continuo.
- Gli stop però aiutano nei crolli (stress: 2008 da −18 % a −13,5 %, Covid da −19,6 % a −8,6 %).
  Non farli peggiorare. Dot-com (−19,5 %) e gap notturno (−12,4 %) sono i punti deboli.

Cause da verificare nel codice, non da dare per scontate:
1. Sotto la EMA50 lo stop di MidVol/HighVol viene tagliato a `price − 0.5×ATR`
   (`min(stop, price − 0.5*atr)` in `core/regime_strategies.py`): praticamente sempre toccato dal rumore.
2. Dopo uno stop il live ricompra alla barra successiva se il segnale è ancora LONG, senza attesa
   (nessun cooldown in `main.py` / `broker/order_executor.py`).
3. Ogni giro stop+rientro paga slippage due volte (0,05 % per lato nel backtest).
4. Backtest e live non sono identici: il backtest divide l'allocazione in parti uguali tra i
   simboli, il live dimensiona ogni simbolo sul rischio e poi applica il tetto globale.

## Obiettivo

Ridurre il churn degli stop **senza perdere la protezione nei crolli**, e allineare backtest e live.
Criterio di successo (da misurare, non da assumere):
- Sharpe medio del bot completo ≥ "mercato × stesso beta" sulle finestre di validazione;
- drawdown negli stress test 2008 e Covid non peggiore di oggi (−13,5 % / −8,6 %);
- molti meno stop-out per anno e una quota maggiore di stop in utile.
Se nessuna variante soddisfa il criterio, dillo chiaramente: non forzare i numeri.

## Metodo (obbligatorio)

1. **Costruisci prima lo strumento di valutazione**: uno script nel repo (es. `tools/evaluate.py`) che, per una
   lista di config-variante (file YAML con `extends: settings.yaml`), lancia le 5 finestre sopra e stampa
   per ciascuna: rendimento, vol, Sharpe, max DD, n. stop-out, % stop in utile, beta, e il confronto con
   "solo allocazione" e "mercato × beta". Riusa `Backtester` e `main.py --backtest`; usa i dati Alpaca (SIP).
2. **Niente overfitting**: scegli i parametri su 2018-2023 (10 titoli) e **valida su 2023-2026 e sull'universo ETF**
   senza più modificarli. Prova pochi valori per parametro, non griglie fitte. Riporta anche le varianti scartate.
3. **Un cambiamento alla volta** (ablazione), ognuno dietro un parametro di config con default che
   riproduce il comportamento attuale. Poi combina solo quelli che aiutano da soli.
4. **Zero look-ahead**: tieni verdi `tests/test_look_ahead.py` e la suite intera (`python -m pytest tests -q`,
   oggi 635 passati, 6 saltati). Scrivi i test PRIMA o insieme al codice.
5. Modifiche alla formula degli stop o alle regole di rientro vanno applicate in **un solo punto** usato sia dal
   live sia dal backtester (oggi `signal.stop_loss` e `LiveTrader._update_trailing_stops` seguono la stessa formula:
   non farle divergere).

## Ipotesi da testare (in quest'ordine)

A. **Distanza minima dello stop**: pavimento di k×ATR sotto il prezzo (prova k = 1, 1,5, 2) al posto del
   `0.5×ATR`; valuta anche di non stringere lo stop sotto la EMA50 per i primi N giorni dall'ingresso.
B. **Cooldown dopo uno stop**: attendi N barre (prova 1, 3, 5) oppure rientra solo se il prezzo recupera
   la EMA50 / lo stop precedente. Implementalo in modo coerente nel live e nel backtester.
C. **Filtro di tendenza per i cali lenti** (dot-com): non aprire/aumentare posizioni se il prezzo è sotto la SMA200,
   o riduci il tetto di esposizione in quel caso. Verifica sullo scenario DOTCOM_BUBBLE.
D. **Gap notturno**: valuta se limitare la dimensione per posizioni con gap risk alto o se il rientro subito dopo
   un gap-down è la causa del peggioramento.
E. **Parità backtest/live sul dimensionamento**: il backtest usa split equo, il live usa size per simbolo da rischio
   + tetto globale (primo arrivato). Misura la differenza e, se è rilevante, rendi il backtester fedele al live
   (o rendi il live deterministico: stessa quota per simbolo sotto il tetto).
F. **Stabilità del regime**: il numero di stati dell'HMM cambia da fold a fold (3-7). Prova stati fissi (3-4) e
   confronta con una sorgente di regime semplice basata sulla volatilità realizzata (`regime_source: vol_rank`),
   che nei test precedenti ha dato i drawdown più bassi. Mantieni l'HMM come opzione.

## Vincoli

- Opera SOLO in backtest e in `--dry-run`. Non inviare ordini, non toccare `.env`, non usare chiavi per altro che
  scaricare dati storici.
- Non modificare i valori di rischio live (`risk.*`, `daily_dd_*`, `max_dd_from_peak`) a meno che l'analisi lo
  giustifichi; se lo fai, spiegalo.
- Non committare `results*/` (sono ignorati). Commit piccoli e descrittivi, in inglese, nello stile del repo.
- Documenta ogni nuovo parametro in `config/settings.yaml` (commento) e in `README.md`.

## Consegna

1. Codice + test + `tools/evaluate.py`.
2. Un report breve (`docs/reports/stop_churn.md`) con la tabella prima/dopo per ogni variante, le assunzioni
   della simulazione (fill allo stop, rientro, slippage, barre giornaliere) e i limiti: cosa il backtest non
   può dire e cosa va verificato in paper trading.
3. `python -m pytest tests -q` verde. Poi fai commit e **chiedimi conferma prima del push**.

Non presentare nulla come "profittevole": i backtest sono su dati storici e un universo con bias di
sopravvivenza (titoli mega-cap di oggi). Conta il confronto relativo, non il rendimento assoluto.
