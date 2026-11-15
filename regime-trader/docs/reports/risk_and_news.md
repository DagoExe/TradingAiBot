# Più rischio dentro un budget, e le notizie come filtro

Novembre 2026, base `af1bfb0`.  Back-test su barre giornaliere, universo con
**bias di sopravvivenza**.  Conta il confronto relativo e il rispetto del
budget di drawdown, non il rendimento assoluto: nulla qui dice che il bot sia
"profittevole".  Più rischio significa perdite più grandi quando il mercato
scende.

> Documento in costruzione: la sezione 1 (protocollo) è scritta e committata
> **prima** di lanciare le varianti.  I risultati vengono aggiunti dopo.

## 1. Protocollo, fissato prima di guardare

### 1.1 Budget

**Massimo drawdown accettato sul conto: 30 %** (scelto dall'utente il
2026-11-15, non dal modello).

### 1.2 Cosa si misura e dove

* **Universo**: quello del profilo (`broker.symbols` della variante), non i
  10 titoli delle finestre standard: un profilo a 3 ETF va giudicato sui suoi
  3 ETF.  `tools/evaluate.py --universe config` tiene le date delle finestre e
  cambia solo i simboli.  SPY resta il primo simbolo (l'HMM si addestra lì).
* **Finestre di selezione**: le date di S18 (dati 2016-06 → 2020-01, fuori
  campione 2018-02 → 2019-08) e di S19 (dati 2018-01 → 2024-01, fuori campione
  2019-09 → 2023-09, con dentro il Covid vero e il 2022).  E19 ha le stesse
  date di S19 e E23 le stesse di S23: sull'universo del profilo non sono
  finestre distinte.
* **Stress**: 2008, Covid, dot-com, gap notturno, nel disegno "universo"
  (ogni simbolo del profilo con lo stesso crollo dalla stessa barra, barre
  2021-10 → 2026-10).  Un ETF a leva vive il crollo al suo multiplo
  **giornaliero** composto (un percorso che dimezza l'indice porta un 2× a un
  quarto), sopra i suoi prezzi storici veri.
* **Conto simulato**: 230 $, azioni frazionarie (3 decimali), slippage 0,05 %
  per lato, commissione regolamentare di 0,01 $ per vendita (la SEC fee di
  Alpaca arrotondata al centesimo), dimensionamento `per_symbol` (le regole
  del live), stop e interruttori simulati.
* **Beta**: verso **SPY**, non verso l'universo equipesato della variante: è
  l'unico metro comune a varianti con universi diversi.  "Mercato × beta" è
  SPY × beta, con la liquidità a rendimento zero come nella simulazione.

### 1.3 Regola di scelta

1. Una variante è **ammessa** solo se il max drawdown è ≤ 30 % in **ogni**
   finestra di selezione (S18, S19) e in **ogni** scenario di stress (2008,
   Covid, dot-com, gap notturno).
2. Tra le ammesse si sceglie quella con il **beta verso SPY più alto** (media
   delle due finestre di selezione, bot completo).  Non si sceglie sul
   rendimento né sullo Sharpe: qui si compra beta, non alpha.
3. La scelta gira poi **una volta** sulle date di S23 (2022-01 → 2026-09) con
   il suo universo e viene riportata come "già vista, prova debole".  Non
   cambia la scelta.
4. Se nessuna è ammessa, il risultato è "nessuna": il profilo aggressivo
   resta sui valori del profilo small.

Lo scenario `BASE` (le barre dello stress senza crollo) è riportato ma non
entra nella regola: copre gli anni della finestra S23.

### 1.4 Controllo meccanico fatto prima di fissare l'elenco

Prima di scegliere le varianti ho guardato **quale limite decide la size**,
con le sole formule e i prezzi (nessun back-test, nessun rendimento di
strategia):

* Il controllo di correlazione (rifiuto sopra 0,85, metà size sopra 0,70,
  finora costanti nel codice) tiene il profilo small quasi vuoto: con SPY in
  portafoglio QQQ è sopra 0,85 nell'84 % dei giorni (mediana 0,93), IWM nel
  42 % (sopra 0,70 nell'89 %), SSO nel 98 %, QLD nell'84 %.  Il tetto di
  settore (30 %, anche lui una costante) mette SPY e QQQ nello stesso secchio
  "Broad Index".  Nessun tetto di esposizione può avere effetto finché questi
  due cancelli restano chiusi: per questo **ogni** variante li apre, e sono
  diventati parametri (`risk.correlation_reject`, `risk.correlation_reduce`,
  `risk.max_sector_exposure`, default = i valori di prima).
* Le regole di rischio per operazione (1 % per trade, 2 % su un gap di 3
  stop, 2,5 % di rischio totale diviso per gli slot) dimensionano sulla
  distanza dello stop: la mediana è 22-32 % del NAV per SPY, 17-25 % per QQQ,
  22-29 % per IWM, ma **13-17 % per SSO e 10-14 % per QLD**.  Un ETF 2× ha un
  ATR doppio, quindi riceve metà size: con queste regole la leva dell'ETF si
  annulla quasi da sola, e torna a contare solo dove a decidere è un tetto
  (stop stretti, cioè prezzo sotto la EMA50).  **Le regole di rischio per
  operazione non vengono toccate in nessuna variante.**
* Il controllo del potere d'acquisto confrontava l'intero target con la
  liquidità: su un conto senza margine e quasi tutto investito avrebbe
  rifiutato ogni aumento di una posizione già aperta.  Ora confronta ciò che
  l'ordine compra davvero (target meno posizione), e il back-test dà a un
  profilo senza margine la sola liquidità invece di 2× il capitale.

### 1.5 Le varianti (6, più il riferimento)

Tutte estendono `config/settings_small.yaml`, restano a leva 1,0 sul conto
(niente margine), 3 simboli, `max_concurrent: 3`, ordine di arrivo
(`first_come`), regole di rischio per operazione invariate.  File in
`config/variants/`.

| variante | universo | tetto lordo (`max_exposure`) | quote LOW / MID / HIGH | posizione max | cancelli (correlazione, settore) | interruttori (riduci / stop giorno / dal picco) |
|---|---|---|---|---|---|---|
| `r0_small` (riferimento: il profilo small di oggi) | SPY QQQ IWM | 0,80 | 1,0 / 0,6 / 0,3 | 0,15 | chiusi (0,85 / 0,70 / 30 %) | 2 % / 3 % / 10 % |
| `ra1_gates` | SPY QQQ IWM | 0,80 | 1,0 / 0,6 / 0,3 | 0,33 | aperti | 2 % / 3 % / 10 % |
| `ra2_caps_mid` | SPY QQQ IWM | 0,90 | 1,0 / 0,7 / 0,4 | 0,33 | aperti | 2 % / 3 % / 10 % |
| `ra3_caps_high` | SPY QQQ IWM | 0,98 | 1,0 / 0,8 / 0,5 | 0,33 | aperti | 2 % / 3 % / 10 % |
| `ra4_caps_high_cb` | SPY QQQ IWM | 0,98 | 1,0 / 0,8 / 0,5 | 0,33 | aperti | 3 % / 5 % / 15 % |
| `ra5_lev1` | SPY QQQ **SSO** | 0,98 | 1,0 / 0,8 / 0,5 | 0,33 | aperti | 2 % / 3 % / 10 % |
| `ra6_lev2` | SPY **SSO QLD** | 0,98 | 1,0 / 0,8 / 0,5 | 0,33 | aperti | 2 % / 3 % / 10 % |

Come le quattro leve del prompt entrano nell'elenco:

1. **Tetti di esposizione**: tre gradini (`ra1` → `ra2` → `ra3`).  0,98 e non
   1,00 per lasciare spazio a slippage e commissioni su un conto senza
   margine.
2. **Universo a beta più alto**: QQQ (beta 1,18 verso SPY) e IWM (1,12) sono
   già nel profilo small, ma il cancello di correlazione non li lasciava
   comprare; aprirlo è ciò che mette "QQQ al posto di parte di SPY".  Un
   universo senza leva con beta molto più alto non esiste senza scegliere a
   posteriori i settori che sono andati bene; l'inclinazione al Nasdaq è
   provata con QLD in `ra6`.
3. **ETF a leva**: due gradini, uno slot (`ra5`, SSO = 2× S&P 500) e due
   (`ra6`, SSO e QLD = 2× Nasdaq-100), sui prezzi storici veri.
4. **Interruttori**: una variante (`ra4`), sopra i tetti più alti.  15 % dal
   picco perché, con la ripartenza dopo 21 barre da un nuovo picco, due
   arresti di fila fanno −27,75 %: il massimo che sta nel budget.
   Gli interruttori settimanali (5 % / 7 %) restano dove sono.

Per ogni variante il report dà: rendimento annuo, volatilità, beta, Sharpe,
"mercato × beta", Δ, α, max drawdown, tempo di recupero, stop/anno, slippage
e commissioni in percentuale del capitale, rotazione, operazioni aperte e
chiuse nello stesso giorno.

## 2. Risultati della Parte A

*(da compilare dopo i run)*

## 3. Parte B — notizie ed eventi

### 3.1 Protocollo, fissato prima dei run della Parte B

Scritto e committato prima di lanciare qualunque back-test con il filtro
acceso.  A quel punto erano noti solo: i risultati della Parte A, quante
notizie Alpaca restituisce (poche per alcuni simboli e anni) e come FinBERT
giudica cinque titoli di prova.  Nessun rendimento con il filtro.

**Il filtro.**  Una sola regola (`core/news_filter.py`), chiamata dal
pianificatore di sessione del live e dal back-test `per_symbol`, applicata dal
`RiskManager`.  Può solo **rifiutare un nuovo ingresso o un aumento**
(`action: block`); non apre, non aumenta, non vende, non tocca stop, uscite e
interruttori.

**Momento della decisione.**  La chiusura della barra di decisione (16:00 New
York).  Una notizia conta se il suo `available_at` (il più tardo tra creazione
e ultimo aggiornamento) è prima di quell'istante; un 8-K se la SEC lo ha
accettato prima.  Le notizie uscite dopo la chiusura e prima dell'apertura
successiva **non** vengono usate, anche se il live potrebbe leggerle: è il
prezzo per decidere esattamente come può fare il back-test.

**B1 — calendario** (parametri fissati qui, un solo valore ciascuno):

| evento | fonte | regola |
|---|---|---|
| FOMC (comunicato alle 14:00) | `config/event_calendar.yaml` | nessun ingresso all'apertura del giorno del comunicato (`before: 1`) |
| CPI (08:30) | idem | nessun ingresso nella seduta precedente (`before: 1`) |
| Payroll / NFP (08:30) | idem | nessun ingresso nella seduta precedente (`before: 1`) |
| Earnings (solo titoli singoli) | 8-K item 2.02 su SEC EDGAR | nessun ingresso nella seduta che precede la prima seduta che scambia sui risultati, né in quella seduta (`before: 1, after: 1`) |
| 8-K rilevante (item 1.03, 2.04, 2.05, 2.06, 3.01, 4.01, 4.02) | SEC EDGAR | nessun ingresso deciso alle prime 2 chiusure dopo l'accettazione (`after: 2`) |

Le sedute si contano sul calendario del NYSE, non in giorni.  Solo le
riunioni FOMC programmate: quelle straordinarie del marzo 2020 non erano su
nessun calendario il giorno prima e non ci sono.

**B2 — sentiment**: FinBERT (`ProsusAI/finbert`, in locale sulla CPU) sui
titoli Alpaca; punteggio = P(positivo) − P(negativo); per simbolo, media dei
titoli delle **24 ore** prima della chiusura di decisione, contando solo i
titoli con **al massimo 3 ticker** associati; serve un minimo di **3 titoli**;
blocco se la media è **≤ −0,30**.

**Cosa si confronta.**  Sempre la stessa configurazione con e senza filtro,
bot completo, finestre di selezione S18 e S19:

* principale: il bot di oggi dimensionato come il live (`e_per_symbol`, 10
  titoli, 100 000 $), dove esistono tutti i tipi di evento — `nb0_shadow`
  (filtro che osserva soltanto: è `e_per_symbol` barra per barra, più il log)
  contro `nb1_calendar` (B1), `nb2_sentiment` (B2), `nb3_both` (B1 + B2);
* secondario: il profilo scelto nella Parte A sul suo universo —
  `nra0_shadow` contro `nra1_calendar` e `nra2_sentiment`.  Lì i simboli sono
  fondi: restano solo FOMC / CPI / NFP e i titoli di SPY.

**Criterio** (per ciascuna delle varianti, contro il suo riferimento): il
filtro è "utile" solo se, in media sulle due finestre,

1. il max drawdown è più basso, **e**
2. gli stop-out per anno sono meno, **e**
3. il limite inferiore al 90 % di ΔSharpe (bootstrap appaiato a blocchi di 20
   giorni, riferimento riportato allo stesso beta, `--compare`) è **> −0,30**.

In più si riporta quanti ingressi avrebbe bloccato e che fine hanno fatto
quei trade nel run senza filtro (`--blocked`): se finiscono in utile più
spesso, o in media meglio, della generalità degli ingressi, il filtro è da
scartare anche se i tre punti passano.

**In ogni caso** il filtro resta "non validato" (le finestre di validazione
sono già state usate) e spento di default: l'unico passo successivo ammesso è
il paper trading in avanti in modalità osservazione.

### 3.2 Risultati

*(da compilare dopo i run)*
