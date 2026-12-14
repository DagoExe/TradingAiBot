# Perché il bot resta così indietro rispetto a comprare e tenere

Dicembre 2026.  Domanda: il profilo da 200 $ (`settings_lowbudget.yaml`, SPY /
QQQ / IWM) fa +29 % fuori campione su 2020-09 → 2026-09, contro +140 % di SPY
comprato e tenuto e +55 % del benchmark SMA-200 del back-tester.  Come si
chiude il distacco?

## In breve

**1. Il distacco è esposizione, non timing.**  Regredendo i rendimenti
giornalieri del back-test su quelli di SPY: **beta 0,20, alpha +1,2 % l'anno**,
allocazione obiettivo media ~28 %.  Il bot si comporta come "20 % SPY + 80 %
contanti", appena meglio del caso: SPY × 0,20 avrebbe fatto +21 %, il bot +29 %.
Le regole di rischio per trade (1 % fino allo stop, tetti, stop stretti) lo
tengono poco investito per costruzione, e gli studi precedenti
(`stop_churn.md`, `no_regime.md`, `allocation_edge.md`) non hanno trovato una
regolazione della pipeline regime/rischio che dia un vantaggio.  Nessun ritocco
di quella pipeline chiude un distacco che viene dall'esposizione.

**2. Una regola ad alta esposizione sì.**  Regole confrontate sulla storia
lunga, con il criterio fissato prima: drawdown massimo ≤ 30 % (il budget di
novembre), poi rendimento più alto.  Vince **SPY sopra la sua media a 200
giorni con banda del 2 %**: 9,6 % l'anno con drawdown −23 % su 1994-2026,
contro 10,5 % e −55 % di SPY comprato e tenuto.

**3. Solo la leva batte il comprare e tenere, e sfora il budget.**  La stessa
regola tenendo SSO (2× giornaliero su SPY) fa 13,4 % l'anno con drawdown −41 %
sull'SSO vero (2006-2026).  **È la variante scelta dall'utente il 14/12/2026**,
sapendo che supera il budget del 30 %.  Implementata come `strategy.mode:
trend_core` (`core/trend_core.py`, profilo `config/settings_trend_core.yaml`).

## Metodo

* Prezzi di chiusura yfinance aggiustati per i dividendi; contanti al T-bill a
  3 mesi (`^IRX`); costo 0,05 % del valore scambiato per lato.
* Decisione sulla chiusura del giorno N, posizione dal giorno N+1: nessun
  look-ahead.  È anche come lavora il bot dal vivo.
* Leva prima del 2006 (anno di nascita di SSO): ETF giornaliero sintetico,
  L × r − (L − 1) × (T-bill + 0,5 %) − 0,9 %/anno.  Sull'SSO vero 2006-2026:
  correlazione giornaliera 0,996, rendimento annuo 14,7 % contro 14,5 %;
  la regola fa 13,5 % sintetica contro 13,6 % vera, drawdown −42,2 % contro
  −41,9 %.
* Le finestre di validazione erano già state usate dagli studi di ottobre:
  questi numeri **non sono una prova fuori campione**.  La regola però non è
  stata scelta qui: la media a 200 giorni con una banda è un classico della
  letteratura, e in uno studio su schiavo (ottobre 2026, versione a leva 3×,
  1950-2026) tutte le bande fra 0 e 5 % davano risultati simili: la banda del
  2 % non è un punto fortunato.

## Risultati

Sullo SPY, intero periodo 1994-2026 (le versioni a leva con il sintetico
prima del 2006):

| Regola | Annuo | Drawdown max | Anno peggiore | Cambi/anno |
|---|---|---|---|---|
| SPY comprato e tenuto | 10,5 % | −55,2 % | −36,8 % | 0 |
| QQQ comprato e tenuto | 8,6 % | −83,0 % | −41,7 % | 0 |
| SMA200 SPY, banda 0 | 8,5 % | −24,2 % | −15,5 % | 6,4 |
| **SMA200 SPY, banda 2 %** | **9,6 %** | **−23,2 %** | −13,4 % | 1,5 |
| SMA200 QQQ, banda 2 % | 8,3 % | −46,7 % | −17,9 % | 1,9 |
| Volatilità obiettivo 15 % | 9,1 % | −44,4 % | −20,8 % | 15 |
| SMA200 banda 2 % × vol. obiettivo 15 % | 8,8 % | −15,8 % | −11,4 % | 9,9 |
| Momentum assoluto 12 mesi | 10,5 % | −33,7 % | −11,4 % | 0,6 |
| SMA200 banda 2 %, SPY a leva 1,5× | 11,8 % | −33,2 % | −20,6 % | 1,5 |
| **SMA200 banda 2 %, SPY a leva 2× (SSO)** | **14,3 %** | **−42,2 %** | −27,2 % | 1,5 |

Sulle finestre del back-test del bot:

| | 2020-09 → 2026-09 | 2022-05 → 2026-11 |
|---|---|---|
| Bot attuale (profilo da 200 $) | +29 % (DD −7,6 %) | +5 % (DD −9,4 %) |
| SPY comprato e tenuto | +132 % (DD −24,5 %) | +86 % (DD −18,8 %) |
| SMA200 SPY, banda 2 % | +101 % (DD −17,0 %) | +71 % (DD −10,0 %) |
| SMA200 banda 2 %, SSO | +188 % (DD −34,0 %) | +119 % (DD −20,6 %) |

`tools/trend_core_backtest.py` riproduce la riga SSO con il profilo reale
(2 % tenuto in contanti): 2006-2026 +13,4 % l'anno, drawdown −41,2 %;
2020-09 → 2026-09 +181 %, drawdown −33,4 %.

## Cosa aspettarsi

* **Drawdown grandi.**  −41 % nel caso peggiore storico, −27 % nell'anno
  peggiore.  Su un conto da 200 $ vuol dire vederlo scendere a ~120 $.
* **Resta indietro nei lunghi rialzi rispetto a SSO comprato e tenuto**
  (2020-26: +181 % contro +243 %): paga l'uscita nei ribassi, che SSO da solo
  subisce interi (−85 % nel 2008).
* **Falsi segnali.**  ~1,5 cambi l'anno, e alcuni giri dentro-fuori chiudono
  in perdita.  Con la banda del 2 % sono pochi, e i costi sono trascurabili.
* **Al 14/12/2026 la regola è fuori**: SPY 705 contro una media di 733;
  rientra sopra ~748.  Il primo acquisto arriverà solo allora.
* Nessuna variante si avvicina all'obiettivo di 200 → 1000 $ in due anni.

## Cosa cambia nel bot

`strategy.mode: trend_core` salta HMM, RiskManager, stop protettivi e trailing:
l'uscita è la media.  Una decisione per seduta sulle barre complete del simbolo
segnale, poi i pesi passano all'esecutore a ogni poll (un limit non eseguito
riprova dopo 5 minuti; a obiettivo raggiunto la soglia di ribilanciamento rende
i giri successivi nulli).  Qualsiasi posizione non prevista dal profilo viene
venduta.  Il file `trading_halted.lock` blocca ancora gli acquisti, `/pause`
ferma tutto.  Il circuit breaker vede ogni eseguito: il profilo spegne le
soglie giornaliere e settimanali (un fondo 2× le supererebbe in un giorno
qualunque) e tiene il freno a −50 % dal picco, oltre il peggio storico.
`--backtest` e `--stress-test` rifiutano questo profilo, perché simulano l'altra
strategia.
