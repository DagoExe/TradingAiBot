# Prompt per Claude Code (Fable 5.2): più rischio controllato + filtro notizie

Come usarlo:

1. Apri una sessione di Claude Code nella cartella `regime-trader`.
2. Nel selettore del modello scegli **Fable 5.2** e imposta l'impegno (effort) su **max**.
3. Compila la riga `BUDGET DI RISCHIO` qui sotto (è una scelta tua, non del modello).
4. Incolla il testo dalla riga "ultracode" in poi.

---

ultracode

## Budget di rischio (scelto da me, non modificarlo)

- **BUDGET DI RISCHIO — massimo drawdown che accetto sul conto: `___ %`**
- Se il campo è vuoto, **fermati e chiedimelo** prima di lanciare qualsiasi back-test. Non
  sceglierlo tu.

## Contesto

Questo repo è `regime-trader`: un bot di trading (barre giornaliere, Alpaca, conto PAPER) che stima
il regime di volatilità con un HMM su SPY e ne ricava un'esposizione. Il conto reale previsto è
piccolo (~200 €, profilo `config/settings_small.yaml`: azioni frazionarie, 3 simboli, leva 1,0,
niente margine).

Leggi prima, per intero: `README.md`, `config/settings.yaml`, `config/settings_small.yaml`,
`docs/reports/stop_churn.md`, `docs/reports/allocation_edge.md`, `docs/reports/no_regime.md`,
`core/risk_manager.py`, `backtest/backtester.py`, `main.py`, `tools/evaluate.py`,
`broker/alpaca_client.py`, `data/market_data.py`.

## Cosa sappiamo già (non ridimostrarlo)

- Il bot **non ha un vantaggio di timing**: non batte "mercato × stesso beta" fuori campione. Il
  suo rendimento viene quasi tutto dall'esposizione al mercato.
- Togliere l'HMM ha fallito la validazione (stress 2008). Il live è invariato.
- **Le finestre di validazione (S23, E19, E23) sono già state usate.** Non esiste più una
  validazione storica vergine. Ogni regola nuova scelta sui dati storici va quindi considerata
  "non validata" finché non passa un periodo di **paper trading in avanti**.

Conseguenza: aumentare il rischio **aumenta il rendimento atteso solo perché aumenta il beta**, e
aumenta i drawdown nella stessa proporzione. Lo scopo della Parte A non è "trovare più profitto",
ma costruire un profilo più aggressivo **che rispetti il mio budget di drawdown** negli stress.

## Parte A — profilo più aggressivo, dentro il budget

Crea `config/settings_aggressive.yaml` che estende `settings_small.yaml`. Leve candidate, **tutte
configurabili, nessuna attiva di default**:

1. Tetti di esposizione più alti (`risk.max_exposure`, quote per regime, `max_single_position`,
  `max_concurrent`), restando a leva 1,0 sul conto (niente margine: il conto è troppo piccolo).
2. Universo più ad alto beta (es. QQQ al posto di parte di SPY), sempre con SPY primo simbolo
  perché l'HMM si addestra su quello.
3. **ETF a leva** (es. SSO, QLD) come variante separata. Modella correttamente il decadimento da
  volatilità usando i prezzi storici reali degli ETF, non "SPY × 2". Verifica che Alpaca li renda
  negoziabili in frazioni; se non puoi verificarlo, dillo.
4. Allentamento degli interruttori (`daily_dd_reduce`, `daily_dd_halt`, `max_dd_from_peak`)
  **solo in questo file di profilo**, mai in `settings.yaml`.

**Criterio, fissato ora, prima di guardare:**

- Scegli le varianti **solo** sulle finestre di selezione (S18, S19), con pochi valori (al massimo
  6 varianti in tutto, elencate nel report prima di lanciarle).
- Una variante è ammessa solo se **in ogni stress** (2008, Covid, dot-com, gap notturno) e in ogni
  finestra il max drawdown è ≤ al BUDGET DI RISCHIO.
- Tra le ammesse, scegli quella con il beta più alto. Non scegliere sul rendimento o sullo Sharpe
  delle singole finestre: con la Parte A stiamo comprando beta, non alpha.
- Riporta sempre, per ogni variante: rendimento annuo, volatilità, beta, Sharpe, "mercato × beta",
  Δ, max drawdown, tempo di recupero dal drawdown, stop/anno, commissioni e slippage stimati in
  percentuale del capitale (con 200 € pesano molto più che con 100.000 €).
- Poi fai girare la variante scelta **una volta** su S23, E19, E23 e riportala come "già vista,
  prova debole".

## Parte B — notizie ed eventi come filtro di rischio (gratuito)

Il bot decide su barre giornaliere, quindi non servono notizie al millisecondo: servono le notizie
disponibili **prima della chiusura della barra di decisione**. Costruisci la parte notizie in due
livelli, nell'ordine.

### B1 — Calendario eventi (prima, più robusto)

Blocca i **nuovi ingressi** o riduce la size (configurabile) intorno a eventi programmati:

- risultati trimestrali (earnings) dei titoli singoli dell'universo;
- riunioni FOMC, CPI, payroll (NFP);
- deposito di un 8-K SEC rilevante per un titolo in portafoglio.

Fonti gratuite, in ordine di preferenza:

| Uso | Fonte | Note |
|---|---|---|
| Notizie per simbolo, live + storico | **Alpaca News API** (`/v1beta1/news`, stream websocket) | Già incluso nell'account Alpaca, usa le stesse chiavi; storico dal 2015, quindi è back-testabile |
| Depositi societari (8-K, 10-Q) | **SEC EDGAR** (`data.sec.gov` submissions JSON, feed Atom) | Gratuito, nessuna chiave; serve un User-Agent con un contatto **che mi chiederai**, non inventarlo; max 10 richieste/s |
| Date degli earnings | **Finnhub** piano free (earnings calendar, company news) | Chiave gratuita, 60 chiamate/min; la chiave la inserisco io nel `.env` |
| FOMC | Calendario pubblico della Federal Reserve + feed RSS della Fed | Date note con mesi di anticipo: un file YAML aggiornato a mano va bene |
| CPI / NFP | Calendario delle pubblicazioni BLS | Idem |
| Macro (opzionale) | **FRED** (API gratuita) | Dati, non notizie; solo se serve |

Escludi le fonti che sul piano gratuito sono in ritardo o vietano l'uso in produzione (NewsAPI.org
free ha 24 h di ritardo ed è solo per sviluppo) e lo scraping di siti che lo vietano nei termini
d'uso (Yahoo, Reuters, Bloomberg). Se trovi un'altra fonte gratuita migliore, proponila nel report
senza integrarla.

### B2 — Sentiment delle notizie (dopo, solo se B1 è in piedi)

- Classifica i titoli delle notizie Alpaca con un **modello locale e gratuito**: FinBERT
  (`ProsusAI/finbert` via `transformers`, CPU) oppure il modello Qwen locale su Ollama già presente
  sulla macchina. **Niente API a pagamento**, niente chiamate LLM esterne.
- Aggrega per simbolo e per giorno con una regola semplice e fissata prima (es. media del sentiment
  delle notizie delle ultime 24 h prima della decisione, con un numero minimo di notizie).
- Uso **solo come filtro**: un sentiment fortemente negativo può bloccare un nuovo ingresso o
  ridurne la size. Non deve mai aprire posizioni da solo e non deve aumentare l'esposizione oltre i
  tetti del profilo.
- Salva in cache su disco (`data/cache/news/`) sia le notizie sia i punteggi, così il back-test è
  ripetibile e non rifà le chiamate.

**Criterio per B1 e B2, fissato ora:**

- Confronto appaiato contro la stessa configurazione senza filtro, sulle finestre di selezione, con
  bootstrap a blocchi di 20 giorni (`--compare`).
- Il filtro è utile solo se riduce il max drawdown **e** gli stop-out senza peggiorare lo Sharpe
  in modo significativo (limite inferiore al 90 % di ΔSharpe > −0,30).
- Riporta quanti ingressi ha bloccato e cosa sarebbe successo a quei trade: se il filtro blocca
  soprattutto trade che sarebbero andati bene, è da scartare.
- Anche se passa, è **non validato**: va in paper trading in avanti (almeno 8 settimane) con il log
  di ogni blocco, prima di qualsiasi uso col conto reale.

### Requisiti tecnici della Parte B

- Un modulo `data/news_feed.py` con un'interfaccia unica e un provider per fonte. Rispetta i limiti
  di chiamate di ogni fonte e usa backoff sui 429.
- **Zero look-ahead**: usa solo notizie con timestamp di pubblicazione precedente al momento della
  decisione. Scrivi test che spostano notizie nel futuro e verificano che le decisioni passate non
  cambino (come `tests/test_look_ahead.py`).
- **Se una fonte non risponde, il bot continua** con il comportamento senza filtro e lo segnala
  (log + Telegram). Una fonte di notizie giù non deve mai bloccare stop-loss, uscite o interruttori.
- Mostra nella dashboard e nel riepilogo Telegram gli eventi in arrivo e gli ingressi bloccati, con
  il motivo.
- Le chiavi nuove (Finnhub) vanno documentate in `config/credentials.yaml.example`. **Non toccare
  `.env`.**
- Tutto disattivato di default in `settings.yaml`.

## Metodo

- Confronta sempre a parità di beta e riporta l'α.
- Ogni regola nuova di dimensionamento o di filtro va in **un solo punto** usato sia dal live sia
  dal back-test.
- Test scritti prima o insieme al codice. Tieni verde l'intera suite (`python -m pytest tests -q`).
- Se un numero sembra strano (esposizione quasi zero, Sharpe identici tra varianti), cerca un
  difetto prima di interpretarlo.

## Vincoli

- Opera SOLO in back-test e in `--dry-run`. Non inviare ordini, nemmeno sul conto paper.
- Non modificare `settings.yaml` (valori di rischio e default). Il nuovo profilo vive solo in
  `settings_aggressive.yaml`, e **chiedimi prima** di usarlo nel live paper.
- La macchina è usata anche per altro: lancia `tools/evaluate.py` con i default (priorità ridotta,
  metà dei core) e in background.
- Non committare `results*/`, né le cache delle notizie, né chiavi. Commit piccoli e descrittivi,
  in inglese, nello stile del repo.
- Documenta ogni nuovo parametro in `config/settings.yaml` (commento, valore spento) e nel
  `README.md`.

## Consegna

1. Codice, test, `config/settings_aggressive.yaml` ed eventuali varianti in `config/variants/`.
2. Un report `docs/reports/risk_and_news.md`: budget usato, varianti della Parte A (tutte, anche
  scartate), stress, scelta finale; risultati di B1 e B2 con i trade bloccati; cosa cambierebbe nel
  live; limiti (bias di sopravvivenza dell'universo, nessuna validazione vergine, notizie storiche
  Alpaca forse incomplete) e il piano di paper trading.
3. Suite di test verde. Poi fai commit e **chiedimi conferma prima del push**.

Non presentare nulla come "profittevole". Più rischio significa perdite più grandi quando il mercato
scende. Conta il confronto relativo e il rispetto del budget di drawdown, non il rendimento
assoluto.
