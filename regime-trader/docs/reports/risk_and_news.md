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

*(protocollo e risultati: da compilare; il protocollo verrà fissato e
committato prima dei run della Parte B)*
