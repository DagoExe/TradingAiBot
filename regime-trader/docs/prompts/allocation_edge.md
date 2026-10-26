# Prompt per Claude Code: il modello di allocazione ha un vantaggio quando è dimensionato come il live?

Incolla il testo qui sotto (dalla riga "Contesto" in poi) in una sessione di Claude Code
aperta nella cartella `regime-trader`.

---

## Contesto

Questo repo è `regime-trader`: un bot di trading (barre giornaliere, Alpaca, conto PAPER) che stima
il regime di volatilità con un HMM sul primo simbolo (SPY) e ne ricava un'esposizione, uguale in
segno per tutti i simboli. Leggi prima `README.md`, `config/settings.yaml`,
`docs/reports/stop_churn.md` (lo studio precedente: leggilo per intero), `core/regime_strategies.py`,
`core/risk_manager.py` (`validate_signal`), `backtest/backtester.py` (`_plan_per_symbol`,
`_risk_capped_allocation`) e `tools/evaluate.py`.

Il back-test ha due modi di dimensionare il book (`backtest.sizing`):
- `pooled`: somma le taglie dei segnali, applica il tetto di esposizione una volta e divide in parti
  uguali tra i simboli. Non è ciò che fa il live.
- `per_symbol` (default in `settings.yaml`): ogni segnale passa per `RiskManager.validate_signal`
  nell'ordine dei simboli, come nel live (rischio per trade, budget di rischio di portafoglio diviso per
  gli slot del giorno, tetto di esposizione per regime con il primo che arriva che lo prende,
  settore 30 %, correlazione 0,85 rifiuta / 0,70 dimezza, tetto di gap notturno, 15 % per simbolo).

## Il problema (misurato, non ipotizzato)

"Solo allocazione" = stop e interruttore spenti. Finestre di `tools/evaluate.py`.

| | `pooled` | `per_symbol` |
|---|---|---|
| Sharpe solo allocazione, selezione (S18, S19) | 0,43 | 0,02 |
| Sharpe solo allocazione, validazione (S23, E19, E23) | 0,60 | 0,34 |
| Sharpe bot completo, validazione | 0,01 | −0,03 |
| Δ bot completo vs "mercato × stesso beta", validazione | −0,25 | −0,02 |
| α annuo sopra β × mercato, validazione | −1,6 % | −0,2 % |

- In `per_symbol` il bot tiene in media ~6,6 posizioni (S18), QQQ solo l'11 % dei giorni
  (correlazione con SPY), beta ~0,2 verso l'universo equipesato.
- Non si sa ancora se lo 0,43 / 0,60 del modo `pooled` sia **capacità di timing del regime** o solo
  **esposizione al mercato** (un universo di mega-cap che è salito molto), né quale regola del live
  lo distrugga.
- La liquidità nel simulatore rende 0 % e lo Sharpe è al netto del 4,5 %: ridurre l'esposizione costa
  Sharpe meccanicamente. Confronta sempre a parità di beta, e riporta l'α (indipendente dal tasso).

## Domande a cui rispondere

1. **C'è un vantaggio di timing?** Il regime sceglie l'esposizione meglio di un'esposizione costante
   allo stesso livello medio, e meglio di un regime "a caso" con la stessa persistenza?
2. **Se c'è, dove si perde nel live?** Quanto ne toglie ciascuna regola di `validate_signal`?
3. **Si può tenerlo** con un dimensionamento live diverso, senza alzare il rischio (budget di rischio,
   drawdown, interruttore)?

Se la risposta alla 1 è no, fermati lì e dillo chiaramente: le domande 2 e 3 non servono.

## Metodo (obbligatorio)

1. **Benchmark nulli prima di tutto**, nel solo-allocazione, in entrambe le modalità di
   dimensionamento, sulle finestre di selezione:
   - esposizione costante pari all'esposizione media del modello (stessi simboli, stesso
     dimensionamento, nessun regime);
   - regime rimescolato: la serie dei regimi del fold permutata a blocchi (mantenendo la durata media
     dei regimi), ≥ 200 permutazioni, seme fisso. Il modello ha un vantaggio solo se batte una quota alta
     della distribuzione nulla (riporta il percentile, non solo la media);
   - due regole semplici come riferimento esterno: SMA200 su SPY (dentro/fuori) e volatility targeting
     (esposizione ∝ vol obiettivo / vol realizzata 20 giorni, con tetto).
   Implementali come opzioni di config (es. `hmm.regime_source: constant | shuffled`, con seme), così
   girano con `tools/evaluate.py`, e aggiungi a `evaluate.py` le colonne che servono (esposizione media,
   percentile contro la distribuzione nulla).
2. **Test diretto del segnale**: i rendimenti e la volatilità dei 5-20 giorni successivi differiscono
   davvero tra regimi LOW/MID/HIGH fuori campione? (rendimento e vol forward per regime, con intervalli
   bootstrap). Se il regime non predice la vol futura né il rendimento futuro, non può dare timing.
3. **Attribuzione (solo se la 1 dice sì)**: parti da `per_symbol` e spegni una regola alla volta
   (correlazione, budget di rischio di portafoglio, tetto per regime first-come, settore, tetto di gap,
   15 % per simbolo, uncertainty mode). Rendi configurabili quelle oggi fisse nel codice (settore 0,30,
   correlazione 0,85/0,70, gap 2 % / 3×) con default identici a oggi. Riporta quanto Sharpe/α recupera
   ciascuna, da sola.
4. **Niente overfitting**: scegli su S18+S19 (10 titoli 2018-2023), valida su S23, E19, E23 **una volta**,
   senza più modificare. Pochi valori per parametro. Riporta tutte le varianti, anche scartate, e il
   bootstrap appaiato (blocchi di 20 giorni) per ogni confronto, come in `docs/reports/stop_churn.md`.
5. **Zero look-ahead**: la permutazione e i benchmark usano solo informazione disponibile alla barra;
   tieni verdi `tests/test_look_ahead.py` e la suite intera (`python -m pytest tests -q`, oggi 684 passati,
   6 saltati). Test scritti prima o insieme al codice.
6. Ogni regola nuova di dimensionamento va in **un solo punto** usato da live e back-test
   (`RiskManager.validate_signal` o funzioni condivise), come gli stop in `StopPolicy`.

## Criterio di successo (da misurare, non da assumere)

Un vantaggio esiste se, sulle finestre di validazione e con il dimensionamento live:
- il solo-allocazione batte l'esposizione costante a pari beta (α > 0) e supera almeno il 90° percentile
  della distribuzione a regime rimescolato;
- il bot completo ha Sharpe ≥ "mercato × stesso beta" (equipesato, liquidità a 0);
- drawdown e stress (2008, Covid, disegno universo: `--stress universe`) non peggiori del bot di oggi.

Se nessuna configurazione ci arriva, scrivilo chiaramente e non cambiare il live: non forzare i numeri.

## Vincoli

- Opera SOLO in back-test e in `--dry-run`. Non inviare ordini, non toccare `.env`, usa le chiavi solo per
  scaricare dati storici (la cache è in `data/cache/`).
- Non modificare i valori di rischio live (`risk.*`, `daily_dd_*`, `max_dd_from_peak`) a meno che l'analisi
  lo giustifichi e passi la validazione; se lo fai, spiegalo.
- La macchina è usata anche per altro (giochi): lancia `tools/evaluate.py` con i default (priorità ridotta,
  metà dei core) e in background.
- Non committare `results*/`. Commit piccoli e descrittivi, in inglese, nello stile del repo.
- Documenta ogni nuovo parametro in `config/settings.yaml` (commento) e in `README.md`.

## Consegna

1. Codice + test + estensioni di `tools/evaluate.py` + file di variante in `config/variants/`.
2. Un report breve (`docs/reports/allocation_edge.md`): risposta alle tre domande, tabelle per variante
   (selezione e validazione), distribuzione nulla, attribuzione, assunzioni e limiti (cosa il back-test non
   può dire e cosa va verificato in paper trading).
3. `python -m pytest tests -q` verde. Poi fai commit e **chiedimi conferma prima del push**.

Non presentare nulla come "profittevole": back-test su dati storici e un universo con bias di
sopravvivenza (mega-cap di oggi). Conta il confronto relativo, non il rendimento assoluto.
