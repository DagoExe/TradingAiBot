# Più rischio dentro un budget, e le notizie come filtro

Novembre 2026, base `af1bfb0`.  Back-test su barre giornaliere, universo con
**bias di sopravvivenza**.  Conta il confronto relativo e il rispetto del
budget di drawdown, non il rendimento assoluto: nulla qui dice che il bot sia
"profittevole".  Più rischio significa perdite più grandi quando il mercato
scende.

I due protocolli (§1 e §3.1) sono stati scritti e committati **prima** dei
rispettivi run (`7a68b3f`, `0e3baef`); il testo qui sotto è quello di allora.

## In breve

**Parte A — più rischio dentro il budget del 30 %.**

* **Tutte e sei le varianti stanno nel budget.**  Il peggior drawdown, tra
  finestre di selezione e stress, va da −18,0 % a −25,0 %.  La regola (beta
  verso SPY più alto tra le ammesse) sceglie **`ra6_lev2`**: SPY più due ETF
  2× (SSO, QLD), tetti di esposizione 98 / 78 / 49 % per regime, interruttori
  invariati.  Beta 0,37 contro 0,10 del profilo small di oggi; peggior
  drawdown −21,9 % (stress 2008), −18,1 % nella finestra 2019-23.  È il
  contenuto di `config/settings_aggressive.yaml`.
* **Quel beta si paga caro.**  Gli stop fanno uscire e rientrare una
  posizione 75-90 volte l'anno: la rotazione è di 48-58 volte il capitale,
  cioè **2,4-2,9 % l'anno di slippage e 0,7-0,9 % di commissioni** su un conto
  da 230 $ (il profilo small ne paga 0,8 % e 0,3 %).  Contro "SPY × stesso
  beta" il profilo scelto ha reso **6,1 % l'anno in meno** nel 2018-19, 1,6 %
  in più nel 2019-23 e 2,6 % in meno nel 2023-26 (già vista).  Non è un modo
  efficiente di comprare esposizione: è il bot di sempre con posizioni più
  grandi, e i suoi costi crescono con loro.
* **Il budget non è il vincolo.**  Con le regole di rischio per operazione
  lasciate intatte (1 % per trade), i sei gradini si fermano a beta 0,37 e a
  tre quarti del budget.  Gli ETF a leva aggiungono poco (0,29 → 0,33 → 0,37):
  ricevono metà size perché hanno un ATR doppio.
* **Il profilo small di oggi è quasi vuoto** (esposizione media 14 %) per due
  costanti nel codice, non per i tetti: il controllo di correlazione rifiuta
  QQQ e dimezza IWM quasi sempre.  Ora sono parametri, con i default di prima.

**Parte B — notizie ed eventi come filtro.**

* **Sul bot di oggi (10 titoli) nessun filtro passa il criterio.**  Calendario,
  sentiment e i due insieme riducono un po' gli stop-out (230 → 212 / 224 /
  207 l'anno) ma **peggiorano** il max drawdown (−10,4 % → −11,0 / −11,9 /
  −12,0 %) e lo Sharpe; il sentiment in modo quasi significativo (ΔSharpe
  −0,15 [−0,32; −0,00], P(meglio) 4 %).  I 258 ingressi che il filtro avrebbe
  bloccato sono andati come gli altri: 37 % in utile contro 40 %, +0,36 % in
  media contro +0,44 %.  Non riconosce i trade cattivi.
* **Sul profilo scelto (3 fondi) il solo calendario macro passa i tre punti**
  (ΔSharpe +0,19 [+0,02; +0,28]), e lì gli ingressi bloccati sono andati
  peggio della media (28 % in utile contro 40 %).  È un confronto favorevole
  su cinque, su 49 ingressi bloccati in cinque anni e mezzo, e l'altro universo
  dice il contrario: **non lo considero un risultato**.  Il sentiment fallisce
  anche lì.
* **La regola sugli 8-K non è mai scattata**: nel 2018-2023 nessuno degli otto
  titoli ha depositato un 8-K con le voci "rilevanti" (i licenziamenti di Meta
  del novembre 2022 sono usciti come voce 7.01).  Non è valutabile.
* **Tutto resta spento.**  L'unico passo che il protocollo ammette è il paper
  trading in avanti con il filtro in sola osservazione.

**Nel live cambia una cosa sola**, e non riguarda i profili in uso: il
controllo del potere d'acquisto ora confronta ciò che l'ordine compra, non
l'intero target (§4).  Tutto il resto è spento di default.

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

Bot completo (stop e interruttori simulati), conto da 230 $, universo di ogni
variante.  β, α e "SPY × β" sono verso SPY.  Δ = Sharpe del bot − Sharpe di
SPY × β.  **Recupero** = barre dal minimo del drawdown al ritorno al picco;
`>N` vuol dire che a fine finestra, N barre dopo il minimo, il picco non era
stato ripreso.  Slippage e commissioni in % del capitale medio per anno.
"Giri in giornata" = acquisti e vendite dello stesso titolo sulla stessa barra,
e il massimo in 5 sedute.

### 2.1 Finestre di selezione

**S18** (fuori campione 2018-02 → 2019-08; SPY × β rende tra +0,5 e +1,8 %
l'anno a questi beta):

| variante | rend. annuo | vol | β | Sharpe | SPY×β | Δ | α %/anno | espos. | max DD | recupero | stop/anno | slippage | commiss. | rotaz. | giri in giornata (max in 5 sed.) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `r0_small` | −0,9 % | 2,1 % | 0,10 | −2,56 | −2,58 | +0,02 | −1,3 | 0,14 | −3,5 % | >153 | 59 | 0,83 % | 0,27 % | 17× | 34 (5) |
| `ra1_gates` | −2,8 % | 5,8 % | 0,21 | −1,23 | −1,06 | −0,17 | −3,7 | 0,34 | −6,4 % | >134 | 54 | 1,85 % | 0,48 % | 37× | 24 (4) |
| `ra2_caps_mid` | −4,5 % | 7,1 % | 0,31 | −1,25 | −0,61 | −0,64 | −5,8 | 0,42 | −9,5 % | >153 | 76 | 2,64 % | 0,65 % | 53× | 40 (4) |
| `ra3_caps_high` | −5,6 % | 7,5 % | 0,32 | −1,33 | −0,60 | −0,73 | −7,0 | 0,46 | −10,9 % | >130 | 86 | 3,00 % | 0,77 % | 60× | 47 (4) |
| `ra4_caps_high_cb` | −4,1 % | 7,8 % | 0,35 | −1,07 | −0,50 | −0,57 | −5,6 | 0,48 | −10,5 % | >153 | 89 | 3,09 % | 0,78 % | 62× | 49 (4) |
| `ra5_lev1` | −5,4 % | 8,1 % | 0,36 | −1,20 | −0,50 | −0,70 | −7,0 | 0,44 | −14,6 % | >153 | 84 | 2,83 % | 0,77 % | 57× | 48 (4) |
| `ra6_lev2` | −4,5 % | 9,8 % | 0,40 | −0,89 | −0,41 | −0,48 | −6,1 | 0,39 | −10,9 % | >130 | 92 | 2,92 % | 0,86 % | 58× | 51 (5) |

**S19** (fuori campione 2019-09 → 2023-09, con il Covid vero e il 2022; SPY × β
rende tra +1,5 e +4,9 % l'anno):

| variante | rend. annuo | vol | β | Sharpe | SPY×β | Δ | α %/anno | espos. | max DD | recupero | stop/anno | slippage | commiss. | rotaz. | giri in giornata (max in 5 sed.) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `r0_small` | +1,1 % | 3,1 % | 0,10 | −1,09 | −1,32 | +0,22 | −0,3 | 0,14 | −5,7 % | >168 | 56 | 0,77 % | 0,31 % | 15× | 65 (4) |
| `ra1_gates` | +1,7 % | 7,1 % | 0,18 | −0,36 | −0,48 | +0,12 | −0,6 | 0,31 | −12,8 % | >168 | 54 | 1,72 % | 0,54 % | 34× | 81 (6) |
| `ra2_caps_mid` | +1,3 % | 8,3 % | 0,25 | −0,35 | −0,18 | −0,17 | −1,9 | 0,38 | −18,3 % | >112 | 74 | 2,47 % | 0,66 % | 49× | 119 (6) |
| `ra3_caps_high` | +2,8 % | 9,2 % | 0,27 | −0,14 | −0,11 | −0,03 | −0,6 | 0,40 | −20,5 % | >168 | 84 | 2,82 % | 0,69 % | 56× | 138 (7) |
| `ra4_caps_high_cb` | +4,7 % | 10,3 % | 0,36 | +0,06 | +0,07 | −0,02 | +0,0 | 0,42 | −17,5 % | >168 | 87 | 2,94 % | 0,70 % | 59× | 147 (7) |
| `ra5_lev1` | +4,0 % | 10,0 % | 0,31 | −0,01 | −0,03 | +0,02 | +0,1 | 0,38 | −20,3 % | >168 | 77 | 2,48 % | 0,67 % | 50× | 123 (7) |
| `ra6_lev2` | +6,0 % | 11,6 % | 0,35 | +0,17 | +0,05 | +0,12 | +1,6 | 0,35 | −18,1 % | >209 | 81 | 2,46 % | 0,69 % | 49× | 137 (8) |

In **nessuna** finestra e per **nessuna** variante, riferimento compreso, il
drawdown massimo era stato recuperato a fine finestra: nel 2019-23 il minimo
arriva dopo 282-533 barre dal picco (uno-due anni) e 112-209 barre dopo il
conto è ancora sotto.  Chi adotta uno di questi profili deve aspettarsi di
restare sotto il massimo per anni, non per settimane.

Gli Sharpe molto negativi a esposizione bassa sono un effetto del tasso privo
di rischio al 4,5 % con la liquidità simulata a rendimento zero: un conto
investito al 14 % "perde" contro il 4,5 % per costruzione.  Per questo il
confronto è con SPY × stesso beta, che ha la stessa liquidità a zero.

### 2.2 Stress (disegno universo, barre 2021-10 → 2026-10)

Max drawdown; tra parentesi le barre di recupero.

| variante | senza crollo | 2008 | Covid | dot-com | gap notturno |
|---|---|---|---|---|---|
| `r0_small` | −3,4 % (99) | −7,6 % (122) | −3,4 % (99) | −6,2 % (>69) | −3,7 % (86) |
| `ra1_gates` | −9,0 % (48) | −7,6 % (179) | −8,1 % (>69) | −18,0 % (>69) | −11,6 % (511) |
| `ra2_caps_mid` | −10,7 % (116) | −14,4 % (87) | −7,8 % (58) | −18,7 % (>1) | −13,7 % (140) |
| `ra3_caps_high` | −11,1 % (116) | −13,8 % (86) | −7,2 % (52) | −20,4 % (>1) | −10,2 % (293) |
| `ra4_caps_high_cb` | −10,9 % (42) | −14,6 % (87) | −7,2 % (52) | **−25,0 %** (>69) | −11,5 % (286) |
| `ra5_lev1` | −11,0 % (117) | −14,3 % (75) | −9,9 % (>69) | −21,2 % (>1) | −11,0 % (237) |
| `ra6_lev2` | −12,4 % (>291) | **−21,9 %** (115) | −10,2 % (>49) | −20,7 % (>69) | −14,8 % (237) |

Lo scenario dot-com (un calo lento del 49 % in tre anni, di cui qui entrano
due e mezzo) è il peggiore per cinque varianti su sei, e non recupera entro la
fine dei dati.  Il 2008 è il peggiore per `ra6_lev2`: è lì che i due ETF 2×
pesano (il crollo li colpisce al doppio del movimento giornaliero).  Il Covid
simulato è più mite perfino del percorso senza crollo per tutte e sei le
varianti:
come negli studi precedenti, uno scenario è un solo percorso e va letto come
ordine di grandezza, non al decimale.

### 2.3 Ammissione e scelta

| variante | β verso SPY (media S18, S19) | peggior finestra | peggior stress | peggiore in assoluto | ammessa (≤ 30 %) |
|---|---|---|---|---|---|
| `r0_small` | 0,10 | −5,7 % (S19) | −7,6 % (2008) | −7,6 % | sì |
| `ra1_gates` | 0,20 | −12,8 % (S19) | −18,0 % (dot-com) | −18,0 % | sì |
| `ra2_caps_mid` | 0,28 | −18,3 % (S19) | −18,7 % (dot-com) | −18,7 % | sì |
| `ra3_caps_high` | 0,29 | −20,5 % (S19) | −20,4 % (dot-com) | −20,5 % | sì |
| `ra5_lev1` | 0,33 | −20,3 % (S19) | −21,2 % (dot-com) | −21,2 % | sì |
| `ra4_caps_high_cb` | 0,36 | −17,5 % (S19) | −25,0 % (dot-com) | −25,0 % | sì |
| **`ra6_lev2`** | **0,37** | −18,1 % (S19) | −21,9 % (2008) | −21,9 % | **sì — scelta** |

**Scelta: `ra6_lev2`**, per la regola del §1.3.  Due cose da sapere su questa
scelta:

* è **quasi un pari merito** con `ra4_caps_high_cb` (0,374 contro 0,358): la
  differenza di beta è dentro il rumore di due finestre.  `ra4` arriva allo
  stesso punto senza ETF a leva, allentando gli interruttori, con il drawdown
  più profondo dei sei (−25 %);
* **nessuna variante sfiora il budget**.  La regola doveva scegliere il
  gradino più alto sotto il 30 %; il gradino più alto che avevo fissato si
  ferma al 22-25 %.  Per usare tutto il budget servirebbe toccare le regole di
  rischio per operazione, che ho lasciato fuori di proposito (§2.6).

### 2.4 La scelta sulle date di S23 — già vista, prova debole

Un solo run, dopo la scelta, sull'universo del profilo (dati 2022-01 →
2026-09, fuori campione 2023-09 → 2026-09).  Queste date sono già state
guardate dagli studi precedenti e gli stress girano sulle stesse barre: non è
una validazione.

| variante | rend. annuo | vol | β | Sharpe | SPY×β | Δ | α %/anno | espos. | max DD | recupero | stop/anno | slippage | commiss. | rotaz. | giri in giornata (max in 5 sed.) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `r0_small` | +2,3 % | 2,7 % | 0,14 | −0,81 | −0,80 | −0,01 | −0,5 | 0,15 | −2,4 % | 43 | 53 | 0,66 % | 0,35 % | 13× | 47 (7) |
| `ra6_lev2` | +8,1 % | 10,5 % | 0,54 | +0,36 | +0,78 | −0,41 | −2,6 | 0,38 | −10,6 % | >32 | 75 | 2,40 % | 0,76 % | 48× | 90 (8) |

Il drawdown resta nel budget (−10,6 %), il beta è più alto che in selezione
(0,54: tre anni di mercato in salita, regime calmo più a lungo), e il profilo
rende +8,1 % l'anno dove SPY allo stesso beta ne avrebbe resi +11,1 %.

### 2.5 Da dove vengono costi e drawdown

Due numeri sembravano strani, e li ho scomposti prima di interpretarli.

**La rotazione di 50-60 volte il capitale** non è un difetto del simulatore:
sono gli stop.  In `ra3_caps_high` sulla S18, per anno: 25 volte il capitale
venduto dagli stop, 30 ricomprato dagli ordini (i rientri del giorno dopo), 4,5
venduto dai ribilanciamenti.  Con tre simboli e 86 stop l'anno, ogni posizione
viene fermata in media una volta ogni nove sedute, e ogni giro (uscita più
rientro) muove metà del capitale di quella posizione due volte.  È il churn
misurato in `stop_churn.md`, con posizioni tre volte più grandi: lo slippage
(0,05 % per lato) passa da 0,8 % a 2,4-3,0 % l'anno, le commissioni da 0,3 % a
0,7-0,9 % (un centesimo per vendita, 170-200 vendite l'anno).

**Il drawdown è fatto di arresti in fila, non di un crollo.**  L'interruttore
`max_dd_from_peak` ferma il bot a −10 % dal picco, lo tiene fuori 21 barre e lo
fa ripartire da un **nuovo** picco: non è un tetto al drawdown del conto.  In
`ra3_caps_high` sulla S19 ci sono tre arresti (64 barre senza regime = 3 × 21),
e il −20,5 % è la somma di due di questi più un pezzo.  Per questo allentarlo a
15 % (`ra4`) migliora la S19 (un solo arresto dal picco: −17,5 %) e peggiora il
dot-com (−25,0 %): meno arresti, ma più profondi.

**I tetti agiscono come previsto** (esposizione massima raggiunta: 0,97 in
regime calmo, 0,79 in MID, 0,50 in HIGH per i tetti alti), ma l'esposizione
**media** è molto più bassa — 0,54-0,62 in LOW, 0,43-0,49 in MID, 0,24-0,33 in
HIGH — perché il conto è piatto il 15-25 % delle barre (dopo gli stop e
durante gli arresti) e le regole di rischio dimensionano sotto il tetto quando
lo stop è largo.

### 2.6 Cosa dicono le leve

1. **Cancelli di correlazione e settore** (da `r0` a `ra1`): è la leva che
   conta di più.  Da sola raddoppia il beta (0,10 → 0,20) e porta
   l'esposizione media dal 14 al 33 %.  Il profilo small di oggi non è
   "prudente per i suoi tetti": è quasi vuoto perché compra SPY e basta.
2. **Tetti di esposizione** (`ra1` → `ra2` → `ra3`): +0,08 di beta al primo
   gradino, +0,01 al secondo.  Oltre il 90 % non comprano più niente: decidono
   le regole di rischio per operazione, non il tetto.
3. **Interruttori** (`ra3` → `ra4`): +0,06 di beta, il secondo contributo per
   dimensione, perché il bot resta meno tempo fuori dopo le giornate storte.
   È anche la variante con lo stress peggiore.
4. **ETF a leva** (`ra3` → `ra5` → `ra6`): +0,04 e +0,04.  Poco, e nel modo
   sbagliato: il dimensionamento all'1 % di rischio dà a SSO e QLD metà size
   quando lo stop è largo (regime calmo, prezzo sopra la EMA50) e la stessa
   size degli altri quando lo stop è stretto (prezzo sotto la EMA50, cioè in
   discesa).  La leva pesa di più proprio dove serve meno.
5. **Universo a beta più alto**: non separabile dal punto 1; QQQ e IWM erano
   già nel profilo e bastava lasciarli comprare.

**Ciò che non ho toccato**: `max_risk_per_trade` (1 %), `max_portfolio_risk`
(2,5 %) e il tetto sul gap notturno.  Sono loro, ora, a limitare
l'esposizione.  Alzarli è l'unica leva rimasta per avvicinarsi al budget, ma
non era nell'elenco del prompt, cambia la disciplina di rischio per operazione
e — visto §2.5 — aumenterebbe ancora la rotazione.  Prima di cercare più
esposizione, il dato di questo studio è che **l'esposizione di questo bot
costa 3-4 % l'anno**: la leva che ridurrebbe quel costo è una regola di
rientro dopo lo stop (`stop_churn.md`), non un tetto più alto.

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

### 3.2 I dati raccolti

Tutto in cache su disco (`data/cache/news/`, fuori da git): il back-test non
tocca la rete e si ripete identico.

**Notizie Alpaca**, 2017-11 → 2023-10, e quanto spesso il sentiment è
giudicabile (almeno 3 titoli con al massimo 3 ticker nelle 24 ore):

| simbolo | titoli | con ≤ 3 ticker | sedute giudicabili S18 / S19 | di cui "molto negative" S18 / S19 |
|---|---|---|---|---|
| SPY | 50 550 | 44 176 | 97 % / 100 % | 5 % / 7 % |
| TSLA | 22 337 | 14 159 | 71 % / 94 % | 18 % / 4 % |
| AAPL | 16 852 | 9 950 | 58 % / 86 % | 24 % / 11 % |
| AMZN | 13 249 | 7 154 | 58 % / 77 % | 8 % / 11 % |
| MSFT | 8 352 | 4 040 | 7 % / 50 % | 0 % / 10 % |
| GOOGL | 8 334 | 3 882 | 21 % / 45 % | 15 % / 17 % |
| NVDA | 6 156 | 2 710 | 8 % / 28 % | 16 % / 9 % |
| AMD | 4 537 | 1 995 | 10 % / 16 % | 5 % / 7 % |
| META | 3 523 | 1 879 | 0 % / 25 % | — / 19 % |
| QQQ | 2 625 | 526 | 0,5 % / 4 % | 8 sedute in tutto |
| IWM, SSO, QLD | 870, 1, 0 | 106, 0, 0 | mai | — |

Lo storico Alpaca è **molto disuguale**: fitto per SPY, TSLA, AAPL e AMZN,
rado per gli altri (MSFT e NVDA nel 2018-19 sono giudicabili meno di un giorno
su dieci), quasi assente per gli ETF diversi da SPY.  META non ha titoli prima
di metà 2022: fino ad allora il ticker era FB, e l'archivio è etichettato col
ticker dell'epoca.  FinBERT ha dato un punteggio a tutti i 91 208 titoli
giudicabili (circa 35 titoli al secondo sulla CPU, 43 minuti in tutto).

**SEC EDGAR**: gli 8-K di ogni società.  La voce 2.02 (risultati) dà la data e
l'ora esatta di ogni trimestrale; Tesla la usa anche per i dati trimestrali di
produzione e consegne, che quindi contano come "earnings".  **Nessun 8-K con le
voci "rilevanti" nel periodo** per nessuno degli otto titoli: i licenziamenti
di Meta (2022-11-09) sono voce 7.01, quelli di Amazon e Alphabet del gennaio
2023 non compaiono sotto 2.05.  La regola sugli 8-K non è mai scattata.

**Calendario macro**: `config/event_calendar.yaml`, costruito dalle pagine
della Fed (riunioni programmate 2016-2027) e dalle date di pubblicazione di CPI
ed Employment Situation (ALFRED per il passato, calendario BLS per il futuro).
8 FOMC, 12 CPI e 12 NFP l'anno, con le eccezioni vere: 7 FOMC nel 2020 (la
riunione di marzo fu annullata dopo quelle straordinarie), 11 CPI e 11 NFP nel
2025 (lo shutdown).

**Finnhub**: la chiave presente in `.env` viene rifiutata (HTTP 401, "Invalid
API key").  Il provider è scritto e testato con risposte finte; il calendario
earnings in avanti non è stato provato dal vivo.  Nel back-test non serve (le
date vengono dagli 8-K); nel live, senza una chiave valida, la regola "prima
degli earnings" si fa da parte e lo segnala.

**Quanto spesso il filtro ha qualcosa da dire** (run in osservazione): sul bot
a 10 titoli c'è almeno un verdetto di blocco nel 52-54 % delle sedute (710
verdetti simbolo-giorno in S18, 1 861 in S19: gli eventi macro valgono per
tutti i simboli); sul profilo a 3 fondi nel 17-18 % (155 e 426).

### 3.3 Sul bot di oggi (10 titoli, `e_per_symbol`)

`nb0_shadow` riproduce al centesimo il riferimento degli studi precedenti
(Sharpe 0,09, max DD −10,4 %, 230 stop l'anno): in osservazione il filtro non
cambia nulla, come da test.

| variante | rend. S18 / S19 | Sharpe (media) | max DD S18 / S19 (media) | stop/anno | arresti | ΔSharpe vs `nb0_shadow` [90 %] | P(Δ>0) | Δα %/anno [90 %] |
|---|---|---|---|---|---|---|---|---|
| `nb0_shadow` (nessun filtro) | −2,6 % / +57,3 % | 0,09 | −8,8 / −11,9 % (−10,4 %) | 230 | 0 / 0 | — | — | — |
| `nb1_calendar` (B1) | −5,3 % / +57,4 % | −0,09 | −11,3 / −10,8 % (−11,0 %) | 212 | 1 / 1 | −0,12 [−0,44; +0,17] | 21 % | −0,9 [−3,5; +1,0] |
| `nb2_sentiment` (B2) | −5,1 % / +53,1 % | −0,06 | −9,9 / −14,0 % (−11,9 %) | 224 | 0 / 0 | −0,15 [−0,32; −0,00] | 4 % | −1,3 [−2,7; −0,1] |
| `nb3_both` (B1 + B2) | −6,0 % / +52,6 % | −0,16 | −11,0 / −13,0 % (−12,0 %) | 207 | 1 / 1 | −0,19 [−0,57; +0,13] | 14 % | −1,6 [−4,5; +0,7] |

| criterio | B1 | B2 | B1 + B2 |
|---|---|---|---|
| 1. max drawdown più basso | **no** (−11,0 contro −10,4 %) | **no** (−11,9 %) | **no** (−12,0 %) |
| 2. meno stop-out | sì (212 contro 230) | sì (224) | sì (207) |
| 3. limite inferiore di ΔSharpe > −0,30 | **no** (−0,44) | **no** (−0,32) | **no** (−0,57) |

Nessuna delle tre passa.  Il sentiment è l'unico con un intervallo tutto sotto
lo zero: bloccare gli ingressi dopo notizie negative, su questi titoli e in
questi anni, ha tolto rendimento.  Il calendario fa meno operazioni (nelle
due finestre emette 257 + 644 verdetti di blocco su simboli non in portafoglio
e 294 + 825 su simboli già tenuti) e in entrambe finisce in un arresto
dell'interruttore che il bot senza filtro non ha: un ingresso rimandato di un
giorno cambia il percorso abbastanza da cambiare il drawdown, in peggio o in
meglio.

### 3.4 Sul profilo scelto nella Parte A (SPY, SSO, QLD)

Tre fondi: niente earnings, niente 8-K.  Restano FOMC, CPI, NFP e il sentiment
dei titoli di SPY (SSO e QLD non hanno notizie).

| variante | rend. annuo S18 / S19 | Sharpe (media) | max DD S18 / S19 (media) | stop/anno | ΔSharpe vs `nra0_shadow` [90 %] | P(Δ>0) | Δα %/anno [90 %] |
|---|---|---|---|---|---|---|---|
| `nra0_shadow` (nessun filtro) | −4,5 % / +6,0 % | −0,36 | −10,9 / −18,1 % (−14,5 %) | 86,5 | — | — | — |
| `nra1_calendar` (B1) | −1,4 % / +6,7 % | −0,16 | −9,5 / −18,2 % (−13,8 %) | 85,4 | +0,19 [+0,02; +0,28] | 98 % | +2,2 [+0,1; +3,5] |
| `nra2_sentiment` (B2) | −8,5 % / +7,5 % | −0,54 | −13,7 / −15,7 % (−14,7 %) | 86,8 | −0,17 [−0,62; +0,08] | 16 % | −1,6 [−5,5; +1,0] |

| criterio | B1 | B2 |
|---|---|---|
| 1. max drawdown più basso | sì (−13,8 contro −14,5 %) | **no** (−14,7 %) |
| 2. meno stop-out | sì (85,4 contro 86,5) | **no** (86,8) |
| 3. limite inferiore di ΔSharpe > −0,30 | sì (+0,02) | **no** (−0,62) |

**`nra1_calendar` passa i tre punti.**  Va letto per quello che è:

* i margini sono minimi: il drawdown migliora di 0,7 punti e solo nella S18
  (nella S19 è identico), gli stop-out di uno l'anno;
* l'intervallo di ΔSharpe esclude lo zero per due centesimi, e dietro ci sono
  49 ingressi bloccati in cinque anni e mezzo (§3.5);
* è **uno su cinque** confronti; con cinque tentativi, un esito a questo
  livello capita per caso circa una volta su dieci;
* sull'altro universo lo stesso calendario ha il segno opposto.

### 3.5 Che fine hanno fatto i trade bloccati

Letto nel run senza filtro: un "trade" è una posizione dal primo acquisto a
quando torna a zero; P&L su quanto pagato, costi compresi.

**Bot di oggi, 10 titoli** (S18 + S19):

| | ingressi | chiusi in utile | P&L medio | P&L mediano |
|---|---|---|---|---|
| tutti gli ingressi | 1 245 | 40 % | +0,44 % | −0,62 % |
| quelli che il filtro avrebbe bloccato | 258 | 37 % | +0,36 % | −0,77 % |
| … per FOMC | 30 | 57 % | +1,68 % | +0,50 % |
| … per CPI | 46 | 37 % | +0,13 % | −0,77 % |
| … per NFP | 65 | 29 % | −0,09 % | −1,04 % |
| … per earnings | 32 | 41 % | +0,91 % | −1,14 % |
| … per sentiment | 100 | 34 % | +0,10 % | −0,67 % |

Gli ingressi bloccati sono **indistinguibili dalla media**.  Quelli del giorno
del FOMC e intorno agli earnings sono andati **meglio** della media: il filtro
li butta via.  Solo quelli della vigilia dei dati sul lavoro vanno un po'
peggio (29 % in utile).  È il caso che il prompt indicava come motivo di
scarto.

**Profilo scelto, 3 fondi** (S18 + S19):

| | ingressi | chiusi in utile | P&L medio | P&L mediano |
|---|---|---|---|---|
| tutti gli ingressi | 478 | 40 % | −0,05 % | −0,49 % |
| quelli che il filtro avrebbe bloccato | 74 | 28 % | −0,28 % | −0,81 % |
| … per FOMC | 9 | 33 % | −0,81 % | −1,58 % |
| … per CPI | 17 | 18 % | +0,10 % | −1,05 % |
| … per NFP | 24 | 25 % | −0,60 % | −0,81 % |
| … per sentiment (solo SPY) | 25 | 40 % | +0,11 % | −0,13 % |

Qui gli ingressi bloccati per il calendario sono andati peggio della media
(49 ingressi, 22 % in utile, −0,48 % in media), coerentemente col §3.4.
Quarantanove trade.

Quasi tutti i trade (96-97 %) finiscono con uno stop, bloccati o no: è il churn
di sempre, e il filtro non lo tocca.

### 3.6 Esito

* **B1, calendario**: non passa sul bot di oggi; passa di misura sul profilo a
  tre fondi.  Due risposte opposte su due universi sono ciò che ci si aspetta
  dal rumore.  **Non attivato.**  È l'unica parte che vale la pena di
  osservare in avanti, e solo sui fondi, solo per gli eventi macro.
* **B2, sentiment**: fallisce su entrambi, e sul bot di oggi peggiora in modo
  quasi significativo.  Con la regola fissata (FinBERT sui titoli, media a 24
  ore, soglia −0,30) **è da scartare** come filtro di ingresso.  Il codice
  resta, spento.
* **8-K**: nessun evento nel campione, quindi nessuna misura.
* In ogni caso nulla è validato: restano tutti spenti in `settings.yaml`.

## 4. Cosa cambia nel codice e nel live

**Nel comportamento live dei profili in uso: una correzione, e nient'altro.**

* **Controllo del potere d'acquisto** (`RiskManager._validate_order`):
  confrontava l'intero target dell'ordine con il potere d'acquisto; ora
  confronta ciò che l'ordine compra (target meno posizione già tenuta).  Sul
  conto paper da 100 000 $ a margine e sul profilo small non cambia nulla (il
  potere d'acquisto è sempre molto sopra ogni target).  Su un conto senza
  margine e quasi tutto investito, come il profilo aggressivo, il vecchio
  controllo avrebbe rifiutato ogni aumento di una posizione aperta.
* **Cancelli di correlazione e settore**: le tre costanti sono ora lette da
  `settings.yaml`, con gli stessi valori.  Il pianificatore di sessione chiede
  la soglia al RiskManager invece di usare la costante.
* **Filtro notizie**: un solo punto di chiamata, nel piano di sessione; con
  `news.enabled: false` (il default) è una funzione che ritorna subito.  Lo
  snapshot ha un blocco `news` in più (`{"enabled": false}`).
* Tutto il resto è nuovo codice dietro interruttori spenti, o strumenti solo
  back-test.

Il bot **non è stato avviato né riavviato**, nemmeno in `--dry-run`: di
domenica il piano di sessione non gira, e un secondo processo avrebbe
sovrascritto i file di stato di quello vero.  Il percorso live del filtro è
stato provato in due modi: con i test (`tests/test_news_live.py`, che
attraversano il vero `_process_bar`) e con una prova a parte contro le fonti
vere, senza loop di trading e con Telegram sostituito da un registratore —
Alpaca, SEC e FinBERT rispondono, Finnhub viene segnalato giù una volta e la
sua regola si fa da parte, e per la seduta del 2026-11-16 il filtro (in
osservazione) avrebbe fermato MSFT per le notizie di venerdì (−0,41 su 15
titoli).

**Se il filtro venisse acceso**, nel live:

* un thread separato aggiorna le fonti ogni 30 minuti e dà i punteggi ai
  titoli nuovi; il loop di trading legge solo la cache su disco, quindi una
  fonte lenta o morta non gli costa né tempo né eccezioni;
* al primo poll della seduta, il piano chiede al filtro un verdetto per
  simbolo, sulla barra da cui nascono i segnali — la stessa chiamata che il
  back-test fa sulla stessa barra;
* un ingresso rifiutato non riceve uno slot nel piano e viene respinto dal
  RiskManager (`NEWS_FILTER`); le vendite non passano mai dal filtro, e un test
  legge il sorgente per verificare che nessun percorso di uscita lo nomini;
* ogni verdetto va in `logs/news_filter.jsonl`, nel registro eventi, su
  Telegram e nella scheda "Notizie ed eventi" della dashboard, con il motivo;
  una fonte necessaria che cade, o torna, viene detta una volta.

## 5. Parametri nuovi

Tutti documentati in `config/settings.yaml` e nel README; tutti con default
uguale al comportamento di prima, o spento.

| chiave | default | a cosa serve |
|---|---|---|
| `risk.correlation_reject` | 0,85 | correlazione a 60 giorni sopra cui un ingresso è rifiutato (era una costante) |
| `risk.correlation_reduce` | 0,70 | … sopra cui è dimezzato (era una costante) |
| `risk.max_sector_exposure` | 0,30 | quota massima per settore (era una costante) |
| `broker.leverage_factors` | `{}` | multiplo giornaliero degli ETF a leva, per gli stress |
| `backtest.sell_fee_usd` | 0,0 | commissione fissa per vendita simulata |
| `news.enabled` | `false` | interruttore generale del filtro |
| `news.enforce` | `false` | `false` = solo osservazione (registra, non agisce) |
| `news.action`, `news.scale_mult` | `block`, 0,5 | blocco o riduzione di size |
| `news.cache_dir`, `news.calendar_file`, `news.refresh_minutes` | — | cache, calendario macro, frequenza di aggiornamento |
| `news.calendar.enabled` | `false` | B1 |
| `news.calendar.{fomc,cpi,nfp,earnings}.{before,after}` | 0 / 0 | sedute di attesa prima e dopo |
| `news.calendar.sec_8k.{after,items}` | 0 | decisioni di attesa dopo un 8-K rilevante |
| `news.calendar.funds` | elenco ETF | simboli senza earnings né depositi |
| `news.sentiment.*` | spento; 24 h, 3 titoli, 3 ticker, −0,30 | B2 |
| `monitoring.telegram.alerts.news` | `true` | avvisi del filtro (muti finché il filtro è spento) |

Variabili d'ambiente nuove (in `.env`; documentate in
`config/credentials.yaml.example` e `.env.example`): `FINNHUB_API_KEY`,
`SEC_EDGAR_USER_AGENT`.

`tools/evaluate.py`: `--universe config`, `--risk-table`, `--budget X`,
`--blocked VARIANTE`.  `tools/news_cache.py`: riempie e mostra la cache.

Test: 931 passati, 6 saltati (prima 727 + 6).  Nuovi: `test_risk_profile.py`,
`test_trading_calendar.py` (il calendario delle sedute coincide con tutte le
barre in cache, 2016-2026), `test_news_feed.py`, `test_news_filter.py`,
`test_news_look_ahead.py`, `test_news_live.py`, `test_blocked_trades.py`, più
i test della pagina (`webapp/src/lib/news.test.ts`).

## 6. Assunzioni e limiti

**Su tutto lo studio**

* **Nessuna validazione vergine.**  Le finestre di validazione erano già
  usate; la scelta della Parte A è fatta su due finestre e quattro percorsi di
  stress, e l'unico run su S23 è "già visto".  Vale per il filtro tanto quanto
  per il profilo.
* **Il max drawdown è un numero solo per percorso.**  Non ha un intervallo di
  confidenza: "ammessa al 22 %" vuol dire che in questi sei percorsi non ha
  superato il 22 %, non che non lo supererà.  Un mercato peggiore di quelli
  provati può portare qualunque variante oltre il budget; l'interruttore dal
  picco non lo impedisce (§2.5).
* **Bias di sopravvivenza.**  I dieci titoli sono i mega-cap di oggi.  SPY,
  QQQ, IWM, SSO e QLD sono fondi sopravvissuti; altri prodotti a leva, su
  altri sottostanti, sono stati chiusi durante il 2020.  Il decennio 2016-2026
  è stato molto favorevole per un 2× sull'azionario USA: SSO ha moltiplicato
  per 8,9, e anche così ha reso un terzo in meno di "SPY × 2 composto ogni
  giorno" (13,3), tra commissioni e costo del finanziamento.
* **Barre giornaliere.**  Uno stop è eseguito al suo prezzo, o all'apertura se
  il gap lo ha superato; il percorso intraday non esiste.  Il live è più
  nervoso del simulato (`stop_churn.md` §9).
* **Il walk-forward riparte piatto a ogni fold** (ogni 126 barre): le posizioni
  aperte escono all'ultima chiusura senza costi e rientrano la barra dopo.
  Vale per tutte le varianti e per gli studi precedenti; ora è scritto nel
  registro degli eseguiti (tipo `fold`).  Sottostima un poco i costi.

**Sulla Parte A**

* **Costi.**  Slippage a 0,05 % per lato per ogni simbolo; SSO e QLD hanno
  spread più larghi di SPY.  La commissione di 0,01 $ per vendita è la SEC fee
  (0,00206 % del venduto) arrotondata al centesimo, come dichiara Alpaca
  (tariffario di ottobre 2026: TAF 0, CAT 0,0003 centesimi per azione).  Non è
  documentato come venga arrotondata la CAT fee: se fosse un centesimo per
  eseguito, acquisti compresi, sarebbero altri ~380 centesimi l'anno, cioè
  **+1,6 % del capitale**.
* **Gli stress sono percorsi lisci.**  Il crollo iniettato scende in linea
  retta: su un indice che si dimezza un 2× perde il 75 %.  Nel 2008 vero i
  fondi 2× sull'S&P 500 persero oltre l'80 % (dato storico, non ricalcolato
  qui: i prezzi in cache partono dal 2016), perché la volatilità giorno per
  giorno erode i fondi a leva.  Il −21,9 % di `ra6_lev2` nel 2008 è da leggere
  come un minimo.
* **Conto da 230 $.**  Il simulatore arrotonda a 3 decimali di azione; Alpaca
  accetta frazioni da 1 $.  Resta aperto il punto di `settings_small.yaml`: non
  è documentato che un ordine con stop collegato (OTO/bracket) funzioni con
  quantità frazionarie.  Senza, il profilo non ha stop lato broker.
* **Operazioni in giornata.**  Il back-test conta fino a 8 acquisti e vendite
  dello stesso titolo nella stessa seduta in 5 sedute.  La vecchia regola sui
  "pattern day trader" (massimo 3 in 5 giorni sotto i 25 000 $) è stata
  abolita dalla FINRA con effetto dal 4 giugno 2026 (Regulatory Notice 26-10),
  ma i broker possono adeguarsi per gradi e la documentazione di Alpaca
  descrive ancora la sua protezione PDT.  Sotto i 2 000 $ il conto non ha
  margine: va chiesto ad Alpaca se un ricavo di vendita si può riusare lo
  stesso giorno.  **Il conto paper da 100 000 $ non mostra nessuno di questi
  vincoli.**
* **ETF a leva.**  Rischi che il back-test non misura: ricalcolo giornaliero
  in mercati laterali e volatili, gap notturni al doppio, possibile chiusura
  del fondo.  Alpaca li dà negoziabili e frazionabili (verificato via API
  sull'endpoint paper il 2026-11-15, non sul conto reale).

**Sulla Parte B**

* **Notizie storiche incomplete e disuguali** (§3.2): il sentiment è giudicato
  su una minoranza delle sedute per metà dei titoli, e per niente sugli ETF
  diversi da SPY.  I cambi di ticker (FB → META) spezzano lo storico.
* **Il testo in archivio è l'ultima versione del titolo.**  Il filtro lo conta
  dal più tardo tra creazione e ultimo aggiornamento; nei campioni controllati
  i due coincidono entro due secondi, ma non posso escludere titoli riscritti.
* **Solo i titoli**, non il corpo degli articoli, e un modello generico
  (FinBERT): "Tesla alza la guidance, il titolo sale" prende +0,17.
* **Le date degli earnings nel back-test sono quelle vere**, prese dagli 8-K:
  il filtro le usa come se fossero note una seduta prima.  Per questi titoli
  lo sono (le annunciano con settimane di anticipo), ma la cache non registra
  quando.
* **Il taglio alla chiusura** esclude le notizie della sera e del pre-mercato,
  che per i titoli singoli sono le più importanti (gli earnings escono quasi
  tutti a mercato chiuso).  È la definizione del prompt, ed è l'unica uguale
  tra live e back-test senza simulare l'apertura.
* **Una soglia sola, fissata a priori** (−0,30): non è stata cercata quella
  migliore.  Un'altra soglia darebbe altri numeri, e sceglierla ora sarebbe
  adattarsi al campione.
* **Calendario a mano.**  Oltre il 2027-12-31 il file non garantisce più nulla
  e il filtro lo tratta come una fonte giù (lo dice su log, Telegram e
  dashboard).  Le riunioni straordinarie della Fed non ci sono, per
  definizione.

## 7. Piano di paper trading

**Niente di questo è partito.**  Sia il profilo sia il filtro aspettano una
conferma esplicita.

**A. Profilo `settings_aggressive.yaml`**

1. Una settimana in `--dry-run`, per vedere gli ordini che manderebbe (taglie,
   stop, rifiuti del RiskManager) senza inviarli.
2. Poi paper, almeno 8 settimane.  Se Alpaca lo consente, su un conto paper
   separato con un saldo vicino a quello reale: quello da 100 000 $ nasconde
   ordini minimi, commissioni al centesimo e limiti sui conti senza margine.
3. Cosa confrontare ogni settimana con le attese del back-test:

   | grandezza | attesa |
   |---|---|
   | esposizione media | 0,35-0,40 del capitale |
   | beta verso SPY | 0,35-0,55 |
   | stop-out | 1,5-1,8 a settimana (75-90 l'anno) |
   | rotazione | circa una volta il capitale a settimana |
   | slippage medio per eseguito | ≤ 0,05 % (più alto su SSO e QLD?) |
   | ordini rifiutati dal broker | nessuno; in particolare quelli con stop collegato |
   | acquisti e vendite nello stesso giorno | fino a 8 in 5 sedute |

4. Fermarsi e rivedere se: un ordine con stop viene rifiutato perché
   frazionario; lo slippage reale è sistematicamente oltre il doppio di quello
   simulato; il drawdown del paper supera quello del peggior percorso provato
   (22 %) molto prima del budget.  La soglia a cui fermarsi resta una scelta
   tua, come il budget.

**B. Filtro notizie, solo in osservazione**

1. `news.enabled: true`, `news.enforce: false`, il calendario macro acceso e
   il sentiment a scelta, per almeno 8 settimane.  Il bot fa esattamente ciò
   che fa oggi; ogni verdetto finisce in `logs/news_filter.jsonl`.
2. Prima: una chiave Finnhub valida in `.env` (quella presente è rifiutata) e
   `SEC_EDGAR_USER_AGENT`; sui soli fondi non servono.
3. Alla fine, la stessa lettura del §3.5 fatta sui dati veri: gli ingressi che
   avrebbe bloccato (da `news_filter.jsonl`) contro tutti gli ingressi (da
   `fill_log.jsonl`).  Fissato ora: non si accende nulla se gli ingressi
   bloccati sono meno di 30, o se non sono finiti chiaramente peggio degli
   altri.
4. **Cosa possono dire otto settimane, onestamente.**  Che il meccanismo
   funziona dal vivo: fonti, verdetti, registro, avvisi.  **Non** se il filtro
   è utile: in otto settimane cadono circa cinque sedute di blocco per eventi
   macro, e sul profilo a tre fondi il back-test conta 49 ingressi bloccati in
   cinque anni e mezzo, nove l'anno.  Per arrivare a 30 servono anni.  Sul bot
   a 10 titoli sono circa 25 l'anno: poco più di un anno.

## 8. Altre fonti gratuite, proposte e non integrate

* **API di FRED per le date di pubblicazione** (`fred/release/dates`, chiave
  gratuita): è la fonte da cui ho costruito CPI e NFP.  Servirebbe a
  controllare in automatico che il calendario a mano non sia rimasto indietro,
  non a sostituirlo.
* **Feed RSS dei comunicati di politica monetaria della Fed**: l'unico modo
  gratuito di accorgersi di una riunione straordinaria.  Utile solo dal vivo;
  nel back-test, per costruzione, non può esserci.
* **GDELT** (archivio mondiale di notizie con un punteggio di tono, gratuito,
  senza chiave, aggiornato ogni 15 minuti, dal 2015): coprirebbe proprio dove
  Alpaca è vuoto (QQQ, IWM, i fondi a leva), ma è un tono "di mercato" più che
  per simbolo, e i termini d'uso andrebbero letti prima di un uso operativo.

Scartate, come da prompt: NewsAPI.org (24 ore di ritardo e solo sviluppo sul
piano gratuito) e lo scraping di Yahoo, Reuters e Bloomberg.

## Riprodurre

```bash
# Parte A: riferimento + 6 varianti sulle finestre di selezione e sugli stress, e la scelta
python tools/evaluate.py config/variants/r0_small.yaml config/variants/ra1_gates.yaml config/variants/ra2_caps_mid.yaml config/variants/ra3_caps_high.yaml config/variants/ra4_caps_high_cb.yaml config/variants/ra5_lev1.yaml config/variants/ra6_lev2.yaml --universe config --windows select --no-alloc --stress universe --risk-table --budget 0.30 --out results_eval/ra_select
python tools/evaluate.py config/variants/r0_small.yaml config/variants/ra6_lev2.yaml --universe config --windows S23 --no-alloc --risk-table --out results_eval/ra_validate

# Parte B: la cache (notizie, 8-K, punteggi), poi i confronti
python tools/news_cache.py --universe stocks etf --start 2017-11-01 --end 2023-10-05 --news --filings --score
python tools/evaluate.py config/variants/nb0_shadow.yaml config/variants/nb1_calendar.yaml config/variants/nb2_sentiment.yaml config/variants/nb3_both.yaml --windows select --no-alloc --out results_eval/nb_select
python tools/evaluate.py --report results_eval/nb_select --windows select --mode full --compare nb1_calendar:nb0_shadow nb2_sentiment:nb0_shadow nb3_both:nb0_shadow
python tools/evaluate.py --report results_eval/nb_select --blocked nb0_shadow
python tools/evaluate.py config/variants/nra0_shadow.yaml config/variants/nra1_calendar.yaml config/variants/nra2_sentiment.yaml --universe config --windows select --no-alloc --risk-table --out results_eval/nra_select
python tools/evaluate.py --report results_eval/nra_select --windows select --mode full --compare nra1_calendar:nra0_shadow nra2_sentiment:nra0_shadow
python tools/evaluate.py --report results_eval/nra_select --blocked nra0_shadow

python -m pytest tests -q
```

SEC EDGAR richiede `SEC_EDGAR_USER_AGENT` in `.env`; i titoli di SSO e QLD
vanno scaricati a parte (`--symbols SSO QLD`).  I `results_eval/` e la cache
delle notizie non sono in git.
