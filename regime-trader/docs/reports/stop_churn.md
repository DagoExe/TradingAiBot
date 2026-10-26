# Churn degli stop: diagnosi, ablazione, raccomandazione

Ottobre 2026, base `66c3aa4`.  Tutti i numeri sono back-test su barre
giornaliere, conto simulato da 100 000 $, universo con **bias di
sopravvivenza** (i mega-cap di oggi).  Conta il confronto tra varianti, non il
rendimento assoluto: nulla qui dice che il bot sia "profittevole".

## In breve

**Nessuna variante soddisfa il criterio.**  Sulle finestre di validazione
(titoli 2023-26, ETF 2019-23 e 2023-26) nessuna configurazione fedele al live
batte "mercato × stesso beta", e nessuna, in nessuna modalità, ha un
rendimento positivo sopra il proprio beta (α < 0 per tutte).  Per questo
**il comportamento live non cambia**: tutte le leve nuove sono nel codice ma
spente, con default che riproducono il bot di prima.

Cosa resta di solido:

* **Il churn si può togliere.**  Le regole di rientro dopo uno stop
  (`reentry_rule: reclaim_stop`: si ricompra solo dopo una chiusura sopra il
  prezzo di uscita) dimezzano gli stop-out (validazione: 465 → 187/anno nel
  back-test com'era, 203 → 123 in quello fedele al live) e alzano la quota in
  utile; il back-test com'era migliora anche gli stress (2008 −13,5 → −6,1 %,
  Covid −8,6 → −7,5 %).  Ma il bot finisce semplicemente più fuori dal
  mercato (beta 0,30 → 0,18): meno rischio, non più rendimento per unità di
  rischio.
* **Il back-test non simulava il book del live (ipotesi E).**  Sommare le
  taglie e dividerle in parti uguali dava al modello di allocazione Sharpe
  0,43 sulle finestre di selezione; dimensionato come fa il live (rischio per
  simbolo, budget di rischio condiviso, correlazione, settore, tetto in ordine
  di arrivo) fa 0,02.  Il back-test ora usa il dimensionamento live
  (`backtest.sizing: per_symbol`); con esso il bot di oggi sta praticamente
  sulla linea del mercato × beta (Δ −0,02 in validazione).
* **Allargare lo stop (ipotesi A) peggiora il bot vero**, in modo
  significativo: con il budget di rischio per slot fisso, uno stop più largo
  vuol dire posizioni più piccole, e il crollo costa lo stesso.
* **Tre difetti del live** trovati e uno corretto: il ratchet usava una mappa
  dei regimi diversa da quella del segnale (corretto); il ratchet gira sulla
  barra non chiusa e il live può ricomprare un nome nella stessa sessione dello
  stop (entrambi lasciati come oggi, chiudibili con `ratchet_on: close` e una
  regola di rientro, da provare in paper trading).

## 1. Lo strumento

`tools/evaluate.py` lancia ogni variante (un file YAML con `extends:`) sulle
cinque finestre fuori campione delle misure precedenti, con gli stessi
`--start`/`--end` (i fold cadono sulle stesse date):

| finestra | universo | dati | fuori campione | ruolo |
|---|---|---|---|---|
| S18 | 10 titoli | 2016-06 → 2020-01 | 2018-02 → 2019-08 | selezione |
| S19 | 10 titoli | 2018-01 → 2024-01 | 2019-09 → 2023-09 | selezione |
| S23 | 10 titoli | 2022-01 → 2026-09 | 2023-09 → 2026-09 | validazione |
| E19 | 10 ETF | 2018-01 → 2024-01 | 2019-09 → 2023-09 | validazione |
| E23 | 10 ETF | 2022-01 → 2026-09 | 2023-09 → 2026-09 | validazione |

Per ogni finestra: bot completo (stop + interruttore) e "solo allocazione"
(entrambe le simulazioni spente); rendimento, vol, Sharpe (rf 4,5 %), max DD,
stop-out/anno, % stop in utile, % stop entro ±1 %, beta, e il confronto con
**"mercato × stesso beta"**.  Il "mercato" è l'universo equipesato (ribilanciato
ogni giorno), scalato per il beta del bot verso di esso, con la liquidità a
rendimento zero come nella simulazione.  Questa definizione riproduce i numeri
del prompt (max DD medio −10,2 % identico, Sharpe 0,30 contro 0,28); SPY × beta
dava 0,05 e −8,8 %.

Stress: gli scenari di `main.py --stress-test` (2008, Covid, dot-com, gap
notturno) sulle stesse barre delle misure precedenti (2021-10-27 → 2026-10-23),
in due disegni:

* **SPY×10**: ogni simbolo è una copia di SPY, come `--stress-test`.
  Riproduce esattamente i numeri del prompt (−13,5 / −8,6 / −19,5 / −12,4 %).
* **universo**: i 10 titoli veri, ciascuno moltiplicato per lo stesso percorso
  di crollo dalla stessa barra.  Serve perché, con il dimensionamento fedele al
  live (§3.4), dieci copie identiche di SPY sono correlate al 100 % e il
  controllo di correlazione ne ammette una sola: SPY×10 lì non dice nulla.

Riproduzione del punto di partenza (finestre in media, bot attuale):

| | prompt | misurato |
|---|---|---|
| Sharpe bot completo | 0,07 | 0,07 |
| Sharpe solo allocazione | 0,53 | 0,53 |
| Max DD medio bot | −12,8 % | −12,8 % |
| Mercato × beta (Sharpe / DD) | 0,28 / −10,2 % | 0,30 / −10,2 % |
| Stop-out per finestra | 716–1955 | 716–1955 |
| Stress 2008 / Covid / dot-com / gap | −13,5 / −8,6 / −19,5 / −12,4 % | identici |

Il refactoring degli stop (§7) riproduce le cinque finestre al centesimo con i
valori di default.

Per misurare il rumore: bootstrap a blocchi di 20 giorni, appaiato (stessi
giorni per variante, riferimento e mercato), della differenza del criterio
Sharpe(bot) − Sharpe(β × mercato) sulle due finestre di selezione.

## 2. Le cause, verificate nel codice

1. **Pavimento a 0,5 ATR — confermato.**  MidVol (EMA50 − 0,5 ATR) e HighVol
   (EMA50 − 1 ATR) sotto la EMA50 danno uno stop *sopra* il prezzo; il clamp
   `min(stop, price − 0,5×ATR)` diventa lo stop, e il ratchet a ogni chiusura
   più alta lo porta a (chiusura − 0,5 ATR).  Con l'ATR giornaliero, un minimo
   0,5 ATR sotto la chiusura precedente è un giorno qualunque.
2. **Nessun cooldown — confermato, e nel live è peggio del back-test.**  Il
   back-test ricompra all'apertura successiva; il live può ricomprare **nella
   stessa sessione**: dopo lo stop `_daily_signals` restituisce il segnale
   della giornata, e l'unico filtro è "prezzo > stop del segnale", calcolato
   sulla chiusura di ieri e quindi quasi sempre più basso dello stop live
   appena scattato.
3. **Slippage due volte — confermato.**  Ogni giro stop + rientro costa
   0,10 % della posizione.  Nella finestra S18 (posizione media 5,1 % del NAV,
   ~477 stop/anno) sono ~2,4 % del NAV all'anno, prima di qualunque P&L.
4. **Back-test e live diversi — confermato, ed è la differenza più grande.**
   Il back-test somma le taglie, applica il tetto una volta e divide in parti
   uguali; il live dimensiona ogni simbolo sul rischio, divide il budget di
   rischio (`max_portfolio_risk`) per gli slot del giorno, e rifiuta gli ordini
   oltre il tetto di esposizione, il 30 % di settore o la correlazione 0,85, in
   ordine di arrivo.  Misurato in §3.4.

Trovate strada facendo:

5. **Il ratchet live usa la barra non chiusa.**  Ogni 5 minuti ricalcola lo
   stop sul prezzo corrente e sulla barra del giorno in corso: un massimo
   intraday alza lo stop e il ritracciamento lo colpisce.  Il back-test (barre
   giornaliere) non può vederlo: il live è più nervoso del simulato.
6. **Il ratchet live sceglieva la formula con un'altra mappa dei regimi**
   (`VolRegime` dell'HMM, a terzi) rispetto al segnale (rango di volatilità
   dell'orchestratore).  Con 5 stati il regime di rango 1 era LOW per il
   segnale e MID per lo stop.  Corretto: ora entrambi chiedono la strategia
   all'orchestratore.
7. **Il back-test ricomprava sotto lo stop dopo un gap.**  Con un'apertura già
   sotto lo stop del segnale, il ribilanciamento comprava e lo stop rivendeva
   alla stessa apertura: 182 dei 2389 stop della baseline (7,6 %) sono questo,
   P&L ≈ −0,1 %.  Il live salta quei segnali; la modalità `per_symbol` anche.

## 3. Ablazione (finestre di selezione: 10 titoli, 2018-2023)

Δ = Sharpe bot − Sharpe mercato × β (criterio del prompt).  α = rendimento
annuo sopra β × mercato (entrambi con liquidità a zero: non dipende dal tasso
privo di rischio).  Stress = max DD dello scenario.

### 3.1 Back-test com'era (`sizing: pooled`)

Medie su S18 e S19.  "2008/Covid univ." = disegno universo; i prefissi sono
le ipotesi del prompt (a = A, b = B, f = F, c = combinazioni).

| variante | Sharpe | Δ | α %/anno | maxDD % | stop/anno | stop in utile % | entro ±1 % | beta | solo alloc. Sh | 2008 SPY×10 | Covid SPY×10 | 2008 univ. | Covid univ. | Dot-com SPY×10 | Gap SPY×10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 0.16 | -0.18 | -0.3 | -15.1 | 449 | 29 | 32 | 0.31 | 0.43 | -13.5 | -8.6 | -9.2 | -15.8 | -19.5 | -12.4 |
| `a_floor_1.0` | 0.19 | -0.16 | -0.2 | -17.1 | 289 | 34 | 19 | 0.32 | 0.43 | -15.2 | -10.0 | – | – | -20.7 | -12.3 |
| `a_floor_1.5` | 0.21 | -0.17 | -0.4 | -17.6 | 213 | 40 | 13 | 0.34 | 0.43 | -14.1 | -10.7 | – | – | -18.4 | -12.6 |
| `a_floor_2.0` | 0.35 | -0.04 | +1.0 | -16.3 | 173 | 49 | 11 | 0.35 | 0.43 | -14.7 | -10.7 | -10.0 | -11.2 | -15.5 | -12.2 |
| `a_grace_5` | 0.20 | -0.15 | -0.2 | -15.8 | 347 | 28 | 24 | 0.32 | 0.43 | -13.7 | -9.4 | – | – | -18.6 | -12.4 |
| `b_cool_1` | 0.30 | +0.06 | +1.8 | -13.3 | 335 | 32 | 34 | 0.26 | – | -13.2 | -8.8 | – | – | -19.8 | -13.5 |
| `b_cool_3` | 0.32 | +0.20 | +2.5 | -9.6 | 245 | 34 | 28 | 0.22 | – | -10.2 | -7.7 | -7.7 | -10.2 | -14.3 | -7.1 |
| `b_cool_5` | -0.01 | +0.02 | +0.5 | -10.2 | 198 | 36 | 32 | 0.18 | – | -6.6 | -8.8 | – | – | -10.0 | -11.3 |
| `b_reclaim_ema50` | 0.28 | +0.21 | +3.3 | -9.9 | 155 | 42 | 16 | 0.20 | – | -5.4 | -6.1 | -8.2 | -10.3 | -10.5 | -5.9 |
| `b_reclaim_stop` | 0.22 | +0.33 | +3.3 | -8.4 | 161 | 39 | 23 | 0.17 | – | -6.1 | -7.5 | -7.9 | -10.4 | -12.8 | -7.4 |
| `f_states_3` | 0.27 | -0.03 | +1.0 | -14.6 | 450 | 30 | 33 | 0.29 | 0.65 | -10.2 | -10.7 | – | – | -17.0 | -9.3 |
| `f_states_4` | 0.04 | -0.28 | -1.7 | -19.9 | 450 | 29 | 33 | 0.30 | 0.29 | -13.8 | -8.6 | – | – | -16.6 | -7.8 |
| `f_vol_rank` | 0.47 | +0.18 | +3.2 | -17.1 | 483 | 30 | 33 | 0.28 | 0.66 | -14.9 | -5.8 | -19.2 | -12.7 | -16.5 | -5.8 |
| `c_cool3_rstop` | 0.28 | +0.63 | +3.7 | -6.6 | 107 | 48 | 18 | 0.14 | – | -5.3 | -6.7 | -6.8 | -9.1 | -10.9 | -13.0 |
| `c_vr_rstop` | 0.39 | +0.55 | +4.3 | -7.1 | 164 | 40 | 23 | 0.16 | – | -4.0 | -6.6 | -9.1 | -9.8 | -12.2 | -6.4 |
| `c_vr_cool3_rstop` | 0.46 | +0.92 | +4.6 | -6.0 | 107 | 52 | 17 | 0.13 | – | -4.0 | -5.5 | -7.8 | -6.9 | -10.4 | -5.2 |

### 3.2 Back-test fedele al live (`sizing: per_symbol`)

Stesse ipotesi, con ogni simbolo dimensionato da `RiskManager.validate_signal`
come nel live (`e_per_symbol` è il bot di oggi simulato così).  Lo stress
SPY×10 qui non ha senso (vedi §1): solo il disegno universo.  `pc_*` sono le
combinazioni.

| variante | Sharpe | Δ | α %/anno | maxDD % | stop/anno | stop in utile % | entro ±1 % | beta | solo alloc. Sh | 2008 univ. | Covid univ. | Dot-com univ. | Gap univ. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `e_per_symbol` | 0.09 | -0.02 | +0.0 | -10.4 | 230 | 34 | 27 | 0.21 | 0.02 | -6.7 | -10.0 | -18.0 | -10.0 |
| `e_per_symbol_equal` | -0.12 | -0.16 | -1.1 | -10.9 | 350 | 31 | 27 | 0.19 | 0.13 | -7.5 | -10.0 | -14.8 | -11.2 |
| `p_floor_1.0` | -0.35 | -0.48 | -3.8 | -17.3 | 203 | 35 | 18 | 0.22 | 0.14 | -10.7 | -11.9 | -22.7 | -10.2 |
| `p_floor_1.5` | -0.27 | -0.37 | -2.7 | -14.1 | 180 | 39 | 13 | 0.21 | 0.13 | -10.8 | -10.7 | -17.5 | -9.6 |
| `p_floor_2.0` | -0.03 | -0.05 | -0.3 | -10.2 | 160 | 46 | 12 | 0.19 | 0.10 | -10.0 | -8.5 | -13.2 | -8.0 |
| `p_grace_5` | -0.21 | -0.30 | -2.5 | -16.4 | 191 | 33 | 21 | 0.21 | 0.02 | -8.1 | -12.3 | -20.7 | -13.7 |
| `p_cool_1` | 0.02 | -0.05 | -0.4 | -11.4 | 198 | 33 | 28 | 0.20 | – | -8.8 | -10.0 | -18.2 | -12.0 |
| `p_cool_3` | 0.04 | +0.01 | +0.0 | -11.0 | 168 | 35 | 27 | 0.19 | – | -10.9 | -8.9 | -11.7 | -9.5 |
| `p_cool_5` | 0.16 | +0.12 | +0.8 | -10.5 | 145 | 36 | 26 | 0.19 | – | -11.9 | -9.8 | -19.9 | -11.5 |
| `p_reclaim_ema50` | -0.31 | -0.17 | -1.3 | -10.4 | 115 | 41 | 19 | 0.16 | – | -10.1 | -10.3 | -10.6 | -11.8 |
| `p_reclaim_stop` | -0.07 | +0.23 | +0.7 | -7.4 | 118 | 39 | 21 | 0.14 | – | -9.8 | -9.3 | -12.5 | -8.9 |
| `p_trend_hold` | -0.14 | +0.07 | +0.5 | -8.1 | 157 | 36 | 25 | 0.15 | 0.06 | -7.2 | -10.1 | -17.3 | -12.4 |
| `p_trend_half` | -0.19 | -0.20 | -1.3 | -9.9 | 282 | 32 | 27 | 0.19 | 0.07 | -7.9 | -10.1 | -17.2 | -11.9 |
| `p_trend_exit` | -0.05 | +0.16 | +1.0 | -8.0 | 155 | 36 | 25 | 0.15 | 0.12 | -7.3 | -10.3 | -16.9 | -13.4 |
| `p_states_3` | 0.11 | -0.01 | +0.2 | -12.0 | 228 | 35 | 25 | 0.22 | 0.26 | -8.6 | -10.0 | -15.0 | -13.6 |
| `p_vol_rank` | 0.17 | +0.19 | +1.6 | -10.9 | 207 | 35 | 28 | 0.18 | 0.28 | -13.0 | -10.8 | -13.1 | -10.2 |
| `pc_cool3_rstop` | -0.28 | +0.09 | +0.0 | -6.9 | 92 | 42 | 22 | 0.13 | – | -10.8 | -10.1 | -10.8 | -10.1 |
| `pc_rstop_trend` | 0.16 | +0.61 | +2.5 | -5.7 | 99 | 42 | 20 | 0.12 | – | -7.8 | -10.6 | -14.2 | -9.4 |
| `pc_vr_rstop` | -0.06 | +0.27 | +1.0 | -7.2 | 115 | 40 | 19 | 0.13 | – | -12.1 | -9.2 | -12.3 | -8.8 |
| `pc_vr_cool3_rstop` | -0.10 | +0.30 | +1.1 | -7.2 | 88 | 44 | 17 | 0.12 | – | -11.7 | -7.3 | -12.3 | -7.6 |

### 3.3 Cosa dicono, ipotesi per ipotesi

Bootstrap del criterio (Δ rispetto al riferimento della stessa modalità,
intervallo al 90 %, probabilità che il miglioramento sia positivo) accanto a
ogni conclusione.  Con due finestre (1,5 e 4 anni) le differenze di Sharpe
sotto ~0,3 sono rumore.

**A — distanza minima dello stop.**  Con il back-test com'era funziona sugli
stop (449 → 173/anno a k = 2, quota in utile 29 → 49 %, quota "piatta" 32 →
11 %) e poco sul rendimento (Δ +0,03 [−0,15; +0,20]); peggiora però lo stress
(2008 −13,5 → −14,7 %, Covid −8,6 → −10,7 %).  Con il dimensionamento live è
**dannosa in modo significativo** a k = 1 e 1,5 (Δ −0,48 e −0,42, intervallo
tutto sotto zero): stop più larghi = posizioni più piccole (il budget di rischio
per slot è fisso), quindi meno esposizione, e i crolli costano lo stesso perché
lo stop è più lontano.  Il periodo di grazia (N = 5) peggiora in entrambe le
modalità.  **Scartata.**

**B — regole di rientro.**  È la leva che spiega il churn: il nome fermato
viene ricomprato nel rumore e rifermato.  Con il back-test com'era tutte le
regole aiutano, `reclaim_ema50` (+0,34 [+0,05; +0,72]) e `reclaim_stop`
(+0,37 [−0,03; +0,86]) più di tutte, e migliorano tutti gli stress (2008 fino a
−5,4 %, Covid −6,1 %).  Con il dimensionamento live solo `reclaim_stop`
(+0,10, P 75 %) e il cooldown a 5 barre (+0,04) restano positivi;
`reclaim_ema50` no.  Il cooldown non è monotono (1, 3, 5 barre danno −0,05,
−0,10, +0,04 in modalità live; +0,05, +0,16, −0,01 nel back-test com'era): segno di rumore, non di un valore giusto.
**Tenuta `reclaim_stop`.**

**C — filtro di tendenza (SMA200).**  Lavora nel RiskManager, quindi si vede
solo in modalità live.  `hold` (niente ingressi né aumenti sotto la SMA200,
+0,19 [−0,14; +0,55], P 82 %) ed `exit` (+0,22, P 87 %) abbassano beta e
drawdown e migliorano il dot-com nel disegno universo solo di poco
(−18 → −17 %); `half` peggiora.  Sul DOTCOM_BUBBLE SPY×10 non si può leggere
(una sola posizione).  **Tenuta `hold`** (non vende ciò che si ha: la
protezione resta agli stop).

**D — gap notturno.**  Il 20 % degli stop della baseline è un riempimento in
gap (P&L medio −0,5 %, contro +0,4 % degli altri); 182 di questi sono il rientro
sotto lo stop descritto in §2.7, che il live non fa.  Lo scenario
OVERNIGHT_GAP è un singolo −10 % che rientra il giorno dopo: lo stop vende
all'apertura e realizza la perdita che senza stop sarebbe rientrata — è il
costo assicurativo dello stop, non un difetto del rientro.  Il tetto esistente
sul rischio di gap (3 × distanza dallo stop ≤ 2 % del NAV) resta il limitatore
di taglia; le regole di B migliorano comunque il gap (−12,4 → −7,4 %, SPY×10).
**Nessun parametro nuovo.**

**E — parità di dimensionamento.**  Vedi §3.4: la differenza è grande e
cambia il segno di A e di parte di B.  **Il back-test passa a `per_symbol`.**
L'alternativa "live deterministico" (`exposure_split: equal_share`, ogni slot
ha tetto / slot) dà un book più diversificato ma peggiora in modo
significativo (−0,21 [−0,46; +0,03]): **scartata**, resta un'opzione.

**F — stabilità del regime.**  Stati fissi: 3 stati aiuta l'allocazione nel
back-test com'era (solo allocazione 0,43 → 0,65) ma non il bot (Δ −0,07);
4 stati peggiora.  `vol_rank` (terzili della volatilità realizzata, sempre 3
stati) è la sorgente migliore in entrambe le modalità (+0,11 e +0,21, P 66 % e
84 %) ma **peggiora il 2008 in tutti i disegni** (SPY×10 −14,9 %, universo
−19,2 % e −13,0 %): il segnale di volatilità arriva tardi su un crollo lento.
In più oggi esiste solo nel back-test.  **Non adottata**; resta un'opzione
(`hmm.regime_source: vol_rank`) da riprovare insieme a un rimedio per i crolli
lenti.

### 3.4 Quanto pesa la differenza back-test / live (E)

Stesso bot, stesse finestre di selezione, cambia solo come il back-test
dimensiona il book:

| | `pooled` (com'era) | `per_symbol` (come il live) |
|---|---|---|
| Sharpe solo allocazione | 0,43 | 0,02 |
| Sharpe bot completo | 0,16 | 0,09 |
| Beta verso il mercato equipesato | 0,31 | 0,21 |
| Max DD | −15,1 % | −10,4 % |
| Stop-out/anno | 449 | 230 |
| Posizioni tenute (S18, media) | 7,5, a quote uguali | 6,6 |

Il live non tiene quasi mai QQQ (correlazione > 0,85 con SPY, già in
portafoglio: 11 % dei giorni), divide il budget di rischio del 2,5 % per gli
slot del giorno (≈ 0,25–0,4 % a posizione, quindi taglie piccole quando lo stop
è largo) e si ferma al tetto di esposizione nell'ordine in cui arrivano gli
ordini.  Il modello di allocazione che il back-test valutava (Sharpe 0,43) non
è quello che il bot esegue (0,02).  È anche il motivo per cui A cambia segno:
con il dimensionamento live allargare lo stop rimpicciolisce le posizioni.

Da qui in poi le decisioni si prendono in modalità `per_symbol`; i numeri
`pooled` restano per continuità con le misure precedenti.

## 4. Scelta e combinazione

Regola fissata prima di guardare la validazione: in modalità `per_symbol`,
combinare solo ciò che ha aiutato da solo (Δ > 0: `reclaim_stop`, `cool_5`/
`cool_3`, `trend_hold`/`trend_exit`, `vol_rank`), poi scegliere la combinazione
col Δ medio più alto sulle finestre di selezione tra quelle realizzabili nel
live.

| combinazione (`per_symbol`) | Δ | bootstrap vs bot di oggi |
|---|---|---|
| `reclaim_stop` + `trend: hold` (`pc_rstop_trend`) | +0,61 | +0,46 [+0,10; +0,99], P 98 % |
| `vol_rank` + cooldown 3 + `reclaim_stop` | +0,30 | +0,23 [−0,27; +0,76], P 79 % |
| `vol_rank` + `reclaim_stop` | +0,27 | +0,19 [−0,23; +0,67], P 78 % |
| cooldown 3 + `reclaim_stop` | +0,09 | +0,09 [−0,35; +0,62], P 68 % |

**Scelta: `pc_rstop_trend`.**  È l'unica il cui intervallo esclude lo zero, usa
l'HMM (già nel live) e i suoi due pezzi hanno aiutato anche da soli.  Il
cooldown non aggiunge nulla sopra `reclaim_stop` (che già impone di aspettare
una chiusura sopra il prezzo di uscita).  Nel back-test com'era la stessa
configurazione è `b_reclaim_stop` (il filtro SMA200 lì non agisce): Δ +0,33,
stress 2008 / Covid −6,1 / −7,5 % (SPY×10) e −7,9 / −10,4 % (universo).

Il costo, sulle finestre di selezione: beta 0,21 → 0,12 e rendimento più
basso in assoluto (S19 +57 % → +40 %); il guadagno è nel rendimento per unità
di beta (α 0 → +2,5 %/anno) e nel drawdown (−10,4 → −5,7 %).

## 5. Validazione (2023-26 titoli, ETF 2019-23 e 2023-26)

Le finestre di validazione sono state lanciate solo dopo la scelta, e la
scelta non è stata toccata dopo.  Riferimenti e variante scelta:

| variante | Sharpe | mkt×β | Δ | α %/anno | maxDD % | stop/anno | stop in utile % | entro ±1 % | beta | solo alloc. Sh |
|---|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 0.01 | 0.27 | -0.25 | -1.6 | -11.3 | 465 | 30 | 48 | 0.30 | 0.60 |
| `e_per_symbol` | -0.03 | -0.01 | -0.02 | -0.2 | -7.6 | 203 | 35 | 44 | 0.22 | 0.34 |
| `b_reclaim_stop` | -0.36 | -0.29 | -0.08 | -1.4 | -7.5 | 187 | 36 | 36 | 0.18 | 0.60 |
| `pc_rstop_trend` | -0.74 | -0.56 | -0.19 | -2.4 | -7.3 | 107 | 37 | 34 | 0.15 | 0.18 |

Per completezza, le principali varianti scartate (informative: lanciate dopo
la scelta, non usate per farla):

| variante | Sharpe | mkt×β | Δ | α %/anno | maxDD % | stop/anno | stop in utile % | entro ±1 % | beta |
|---|---|---|---|---|---|---|---|---|---|
| `b_reclaim_ema50` | -0.21 | -0.18 | -0.03 | -0.7 | -7.2 | 166 | 41 | 23 | 0.19 |
| `c_cool3_rstop` | -0.43 | -0.62 | +0.20 | -0.6 | -6.1 | 122 | 43 | 28 | 0.14 |
| `pc_cool3_rstop` | -0.72 | -0.28 | -0.44 | -2.7 | -7.5 | 97 | 36 | 34 | 0.17 |
| `p_reclaim_stop` | -0.40 | -0.19 | -0.21 | -1.7 | -7.8 | 123 | 37 | 37 | 0.19 |
| `p_trend_hold` | -0.54 | -0.44 | -0.10 | -1.7 | -7.1 | 165 | 35 | 40 | 0.16 |
| `p_cool_5` | -0.47 | -0.06 | -0.41 | -2.2 | -7.6 | 135 | 35 | 39 | 0.21 |
| `p_vol_rank` | -0.40 | -0.19 | -0.21 | -1.6 | -7.3 | 173 | 36 | 43 | 0.19 |

* La scelta (`pc_rstop_trend`) peggiora il criterio rispetto al bot di oggi
  simulato allo stesso modo: −0,19 [−0,58; +0,19] al 90 %, P(meglio) 20 %.
  Su S23 rende +2 % in tre anni, contro +22 % del bot di oggi.
* Nessuna variante `per_symbol` fa meglio del bot di oggi (Δ −0,02).
* Nel back-test com'era le regole di rientro migliorano la baseline
  (`b_reclaim_stop` +0,15, P 77 %) e `c_cool3_rstop` arriva a Δ +0,20, ma con
  α −0,6 %/anno: il suo "vantaggio" è il beta 0,14 contro un mercato × β
  zavorrato dalla liquidità a zero (§8).  La stessa combinazione dimensionata
  come il live fa Δ −0,44.

## 6. I criteri del prompt

Per la variante scelta (`pc_rstop_trend`, dimensionamento live) e, tra
parentesi, per la sua gemella nel back-test com'era (`b_reclaim_stop`):

| criterio | esito |
|---|---|
| Sharpe medio ≥ mercato × stesso beta (validazione) | **no**: −0,74 contro −0,56 (−0,36 contro −0,29) |
| Stress 2008 e Covid non peggiori di oggi | **no** nel disegno universo: −7,8 / −10,6 % contro −6,7 / −10,0 % (**sì** SPY×10: −6,1 / −7,5 % contro −13,5 / −8,6 %) |
| Molti meno stop-out, più stop in utile | **sì**: 203 → 107/anno, 35 → 37 % in validazione (465 → 187, 30 → 36 %) |

Il primo criterio, quello che conta, non è soddisfatto da nessuna variante
fedele al live.

## 7. Cosa cambia

**Nel comportamento live: niente, salvo una correzione.**  Il ratchet ora
chiede all'orchestratore la strategia del regime invece di usare la mappa
`VolRegime` dell'HMM: identico per 3, 4, 6 e 7 stati, diverso (e ora
coerente con il segnale) per 5.

Parametri nuovi, tutti con default = comportamento di prima
(`config/settings.yaml`, README, sezione *Configuration Guide*):

| chiave | valori | a cosa serve |
|---|---|---|
| `strategy.stops.min_distance_atr` | 0,5 | pavimento dello stop sotto il prezzo (A) |
| `strategy.stops.entry_grace_bars` | 0 | niente ratchet per N barre dopo l'ingresso (A) |
| `strategy.stops.reentry_cooldown_bars` | 0 | barre di attesa dopo uno stop (B) |
| `strategy.stops.reentry_rule` | none / reclaim_ema50 / reclaim_stop | condizione di rientro (B) |
| `strategy.stops.ratchet_on` | intraday / close | ratchet live sulla barra non chiusa o solo sulle chiuse |
| `strategy.trend_filter.below_sma200` | off / scale / hold | filtro SMA200 nel RiskManager (C) |
| `strategy.trend_filter.below_sma200_mult` | 1,0 | moltiplicatore per `scale` |
| `risk.exposure_split` | first_come / equal_share | come si divide il tetto di esposizione (E) |
| `hmm.regime_source` | hmm / vol_rank | sorgente del regime; `vol_rank` solo back-test (F) |
| `backtest.sizing` | pooled / **per_symbol** | dimensionamento del back-test (E) |

`backtest.sizing` è l'unico valore cambiato in `settings.yaml`: tocca solo i
back-test.  Una serie unica copiata su tutti i simboli (`--stress-test`)
resta dimensionata `pooled`, quindi i numeri di stress non cambiano.

Regole di rischio live (`risk.*`, `daily_dd_*`, `max_dd_from_peak`): invariate.

Se si vuole comunque meno churn come scelta di rischio (meno operazioni,
drawdown più bassi, rendimento più basso), la configurazione meno costosa nei
test è `strategy.stops.reentry_rule: reclaim_stop` con `ratchet_on: close`,
da provare prima in paper trading; non è un miglioramento del rendimento
aggiustato per il rischio.

## 8. Assunzioni della simulazione

* **Barre giornaliere.**  Il percorso intraday non esiste: uno stop toccato dal
  minimo del giorno è eseguito al prezzo di stop, o all'apertura se il gap lo
  ha già superato; l'ordine di eventi dentro la barra è sconosciuto.
* **Esecuzione:** segnale sulla chiusura, ordine all'apertura successiva;
  slippage 0,05 % per lato su ogni riempimento, stop compresi; nessuna
  commissione; quantità intere (frazionarie nel profilo small).
* **Rientro:** con le regole di default il nome fermato è ricomprato
  all'apertura successiva se il segnale è LONG.  Le regole nuove (§7) lo
  giudicano sulla chiusura del giorno decisionale, uguale nel live e nel
  back-test (`StopPolicy.reentry_allowed`).
* **Interruttore:** quello live; un HALT esce alla soglia (o all'apertura se il
  gap la supera), HALT_ALL resta piatto 21 barre e riparte da un nuovo picco.
* **Liquidità a rendimento zero**, Sharpe al netto del 4,5 %: ogni riduzione di
  esposizione costa Sharpe meccanicamente.  Per questo il confronto giusto è
  con mercato × stesso beta (stessa liquidità a zero), e per questo α è
  riportato a parte.
* `per_symbol`: il book segue `validate_signal` simbolo per simbolo
  nell'ordine di configurazione, ogni approvazione aggiorna il book visto dal
  simbolo successivo (come se il fill fosse immediato), potere d'acquisto =
  2 × equity − lordo, nessuno spread, nessun limite di trade giornalieri.

## 9. Limiti: cosa il back-test non può dire

* **Rumore statistico.**  Due finestre di selezione, una di 1,5 anni: un
  intervallo di Sharpe largo ±0,4.  Quasi tutte le differenze della tabella
  sono dentro il rumore; una sola combinazione ne esce (§4) e anche lei con un
  margine modesto.  Le scelte sono state fatte prima di guardare la
  validazione e non toccate dopo, ma il numero di varianti provate (~35)
  rende probabile che la migliore sia un po' fortunata.
* **Lo stress è un solo percorso per scenario.**  Pochi punti di drawdown
  cambiano a seconda di quando scattano stop e interruttore; nel disegno
  universo il 2008 del bot di oggi (−6,7 %) è più mite della sua finestra
  senza crollo (−11,7 %).  Va letto come ordine di grandezza.
* **Il back-test non vede l'intraday.**  Non può dire quante volte il ratchet
  live sulla barra non chiusa (§2.5) alzi lo stop e lo faccia colpire, né quanti
  rientri nella stessa sessione (§2.2) il live faccia oggi: entrambi rendono il
  live più nervoso del simulato.  `ratchet_on: close` e le regole di rientro
  chiudono queste due strade, ma solo il paper trading mostra quanto valgono.
* **`per_symbol` è vicino al live, non identico.**  Ordine di arrivo degli
  ordini (l'ordine del poller, non quello della configurazione), riempimenti
  parziali e limit non eseguiti, spread reali, budget di trade giornalieri,
  riavvii (al riavvio `holding_bars` riparte da 0) non sono simulati.
* **Bias di sopravvivenza e universo piccolo**: NVDA, TSLA, AMD, META sono nel
  paniere perché sono andati bene.  Un filtro che compra ciò che sale (SMA200,
  rientro sopra lo stop) ne beneficia più di quanto farebbe su un universo
  scelto a priori.
* **Liquidità a rendimento zero.**  Con un conto che remunera la liquidità le
  varianti a beta basso guadagnerebbero di più in assoluto, ma il confronto con
  mercato × stesso beta non cambierebbe.

Da verificare in paper trading (il bot resta com'è):

1. **che il back-test fedele al live sia davvero fedele**: stop-out per
   settimana, quota chiusa in utile, beta ed esposizione media del paper
   contro le attese di `per_symbol` (~200 stop/anno su 10 titoli, ~35 % in
   utile, beta ~0,2 verso l'universo equipesato);
2. **quanto churn aggiunge l'intraday**: quanti stop scattano dopo che il
   ratchet ha alzato lo stop su un massimo della sessione, e quanti nomi
   vengono ricomprati nella stessa sessione dello stop (log `POSITION CLOSE`
   seguito da un `ORDER buy` dello stesso simbolo nello stesso giorno);
3. se si prova `reentry_rule: reclaim_stop` con `ratchet_on: close` come
   scelta di rischio: che dopo uno stop il nome resti fuori finché una
   chiusura non supera il prezzo di uscita (log `Stop-out recorded`, poi
   `held back` a ogni sessione; campo `stop_outs` nello snapshot) e che lo
   stop cambi una volta per sessione.

## Riprodurre

```bash
python tools/evaluate.py config/variants/baseline.yaml config/variants/e_per_symbol.yaml --windows select --stress both --out results_eval/ref
python tools/evaluate.py --report results_eval/ref
python -m pytest tests -q
```

I file di variante usati sono in `config/variants/` (tutti estendono
`baseline.yaml`, che fissa esplicitamente il comportamento di partenza).
