# Il bot senza HMM è almeno buono quanto quello di oggi?

Ottobre 2026, base `c07f1b6`.  Back-test su barre giornaliere, conto simulato
da 100 000 $, universo con **bias di sopravvivenza** (i mega-cap di oggi).
Conta il confronto relativo, non il rendimento assoluto: nulla qui dice che il
bot sia "profittevole".

## In breve

**1. Il bot senza regime è almeno buono quanto quello di oggi?  No.**  Sulle
finestre di validazione (S23, E19, E23), nel bot completo, il regime costante
MID dimensionato come il live (`pn_constant`) **fallisce tre dei quattro
criteri** fissati prima di guardare:

* Δ su "mercato × stesso beta" **−0,28** contro −0,02 del bot di oggi
  (`e_per_symbol`);
* bootstrap appaiato allo stesso beta: ΔSharpe **−0,25 [−0,52; +0,02]**,
  P(Δ > 0) 7 %: stima negativa e limite inferiore sotto −0,30;
* stress nel disegno universo: **2008 −17,9 % contro −6,7 %** (+11,2 punti),
  Covid −11,2 % contro −10,0 % (+1,2 punti);
* passa solo il quarto (stop-out 192 contro 203 all'anno) e il max drawdown
  medio delle finestre (−7,6 % in entrambi).

In selezione lo stesso confronto dava +0,17 [−0,24; +0,51] (P 72 %): il segno
si rovescia passando alla validazione.  La lettura coerente con entrambi è
quella di `allocation_edge.md`: **nessuna delle due configurazioni ha un
vantaggio misurabile sull'altra nelle finestre normali** (in solo allocazione
la validazione dà +0,03 [−0,22; +0,29]), ma l'HMM limita il danno in un
ribasso lungo come il 2008, dove passa a HIGH e taglia l'esposizione mentre il
regime costante resta al tetto MID (§3).

**2. Volatility targeting: non affrontata**, come da metodo: la Fase 2 serviva
solo se la Fase 1 passava.

**Il bot resta com'è.**  Nessuna modifica al codice: `main.py` continua a
rifiutare ogni `hmm.regime_source` diverso da `hmm`, il default non cambia, i
valori di rischio live non cambiano.

## 1. Criteri, fissati prima di guardare

Dal prompt (`docs/prompts/no_regime.md`), variante già scelta e non toccata:
`pn_constant` (sempre MID, `per_symbol`, il resto come `e_per_symbol`).
Validazione = media di S23, E19, E23, bot completo (stop + interruttore).

| criterio | `pn_constant` | `e_per_symbol` | esito |
|---|---|---|---|
| Δ vs mercato × stesso beta ≥ quello di `e_per_symbol` | −0,28 | −0,02 | **no** |
| bootstrap appaiato: ΔSharpe ≥ 0 e limite inferiore 90 % > −0,30 | −0,25 [−0,52; +0,02] | — | **no** (entrambe le condizioni) |
| max DD medio e stress non peggiori di oltre 1 punto | DD −7,6 / 2008 −17,9 / Covid −11,2 / dot-com −17,4 / gap −10,6 % | −7,6 / −6,7 / −10,0 / −18,0 / −10,0 % | **no** (2008 +11,2, Covid +1,2 punti) |
| stop-out per anno ≤ 1,2 × `e_per_symbol` | 192 | 203 | sì |

Servivano tutti e quattro.  Non ho provato LOW, HIGH o altri parametri sulla
validazione.

## 2. Risultati

### 2.1 Validazione, per finestra (bot completo)

| variante | fin. | rend. | Sharpe | mkt×β | Δ | α %/anno | beta | espos. | maxDD | stop/anno | stop in utile | interr. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `e_per_symbol` | S23 | +22 % | 0,32 | 0,61 | −0,29 | −1,1 | 0,24 | 0,32 | −10,0 % | 233 | 35 % | 1 |
| `e_per_symbol` | E19 | +16 % | −0,11 | −0,54 | +0,43 | +1,5 | 0,17 | 0,32 | −6,9 % | 190 | 34 % | 0 |
| `e_per_symbol` | E23 | +10 % | −0,28 | −0,09 | −0,20 | −1,0 | 0,25 | 0,39 | −6,0 % | 188 | 35 % | 0 |
| `e_per_symbol` | **media** | +16 % | **−0,03** | −0,01 | **−0,02** | −0,2 | 0,22 | 0,34 | −7,6 % | 203 | 35 % | 0,3 |
| `pn_constant` | S23 | +16 % | 0,09 | 0,64 | −0,54 | −3,2 | 0,25 | 0,30 | −10,0 % | 228 | 34 % | 1 |
| `pn_constant` | E19 | +13 % | −0,26 | −0,51 | +0,26 | +0,7 | 0,18 | 0,30 | −7,6 % | 188 | 34 % | 0 |
| `pn_constant` | E23 | +6 % | −0,58 | −0,03 | −0,54 | −2,4 | 0,26 | 0,35 | −5,2 % | 158 | 35 % | 0 |
| `pn_constant` | **media** | +11 % | **−0,25** | 0,03 | **−0,28** | −1,6 | 0,23 | 0,31 | −7,6 % | 192 | 34 % | 0,3 |

`e_per_symbol` riproduce al centesimo la validazione di `stop_churn.md` §5
(−0,03, −7,6 %, 203 stop/anno, beta 0,22, solo allocazione 0,34): stesso
strumento, stessi dati.  `pn_constant` è sotto in tutte e tre le finestre, con
lo stesso beta e un'esposizione un po' più bassa (0,31 contro 0,34): sui
titoli 2023-26 rende +16 % contro +22 %.

### 2.2 Solo allocazione (riportato, non usato per decidere)

| variante | Sharpe | α %/anno | beta | espos. | mkt×β | Δ | maxDD |
|---|---|---|---|---|---|---|---|
| `e_per_symbol` | 0,34 | +0,3 | 0,32 | 0,45 | 0,33 | +0,01 | −9,7 % |
| `pn_constant` | 0,40 | +0,2 | 0,34 | 0,42 | 0,38 | +0,02 | −9,8 % |

Senza stop e interruttore le due configurazioni sono indistinguibili, come in
selezione: anche qui il regime non aggiunge né toglie timing.  La differenza
del bot completo nasce dall'interazione del regime con stop e rientri: l'HMM
passa il 40 % del tempo in LOW nelle finestre di validazione (24-30 % in
HIGH), il regime costante mai, e nei tre regimi la strategia mette lo stop in
punti diversi.  Non ho scomposto questa interazione: non cambierebbe la
decisione.

### 2.3 Bootstrap appaiato (blocchi di 20 giorni, `e_per_symbol` allo stesso beta di `pn_constant`)

| A − B | finestre | modo | ΔSharpe [90 %] | P(Δ>0) | Δα %/anno [90 %] | P(Δ>0) |
|---|---|---|---|---|---|---|
| `pn_constant` − `e_per_symbol` | S23, E19, E23 | completo | **−0,25 [−0,52; +0,02]** | 7 % | −1,4 [−3,1; +0,4] | 10 % |
| `pn_constant` − `e_per_symbol` | S23, E19, E23 | solo alloc. | +0,03 [−0,22; +0,29] | 57 % | −0,1 [−2,4; +2,0] | 46 % |
| `pn_constant` − `e_per_symbol` | S18, S19 (selezione) | completo | +0,17 [−0,24; +0,51] | 72 % | +1,5 [−2,2; +4,5] | 72 % |

La riga di selezione viene dai run di `allocation_edge.md` (`results_eval/ae_select`):
è il vantaggio "dentro il rumore" del suo §4, che in validazione non si
ripresenta.

### 2.4 Stress (disegno universo: i 10 titoli, ciascuno con lo stesso crollo dalla stessa barra, 2021-10 → 2026-10)

| variante | senza crollo | 2008 | Covid | dot-com | gap notturno |
|---|---|---|---|---|---|
| `e_per_symbol` | −11,7 % | −6,7 % | −10,0 % | −18,0 % | −10,0 % |
| `pn_constant` | −10,4 % | **−17,9 %** | **−11,2 %** | −17,4 % | −10,6 % |
| differenza (punti) | −1,3 | **+11,2** | **+1,2** | −0,6 | +0,6 |

## 3. Perché il 2008 è così diverso (controllo di un difetto)

Undici punti su un solo scenario sono il tipo di numero che nello studio
precedente nascondeva un difetto, quindi ho rifatto i due run a mano
(`StressTester` come `tools/evaluate.py`, crollo iniettato il 2024-04-25) e
guardato il percorso.

Il crollo 2008 iniettato è un ribasso lungo: per entrambe le varianti il
massimo drawdown va dal picco del 2024-07-10 al minimo del 2025-04-08.  Mese
per mese in quel tratto:

| mese | `e_per_symbol`: quota HIGH / LOW / MID | espos. | NAV | `pn_constant` (sempre MID): espos. | NAV |
|---|---|---|---|---|---|
| 2024-08 | 1,00 / 0 / 0 | 0,15 | 113 479 | 0,27 | 107 561 |
| 2024-09 | 1,00 / 0 / 0 | 0,12 | 112 523 | 0,22 | 106 219 |
| 2024-10 | 0,43 / 0,57 / 0 | 0,27 | 110 338 | 0,25 | 103 815 |
| 2024-12 | 0,57 / 0,43 / 0 | 0,29 | 112 134 | 0,22 | 103 381 |
| 2025-01 | 0,80 / 0 / 0,20 | 0,11 | 110 406 | 0,02 (HALT_ALL) | 102 594 |
| 2025-02 | 1,00 / 0 / 0 | 0,07 | 109 114 | 0,13 | 100 177 |
| 2025-03 | 1,00 / 0 / 0 | 0,08 | 109 282 | 0,16 | 97 596 |
| 2025-04 | 1,00 / 0 / 0 | 0,10 | 109 857 | 0,20 | 97 279 |

Nessun difetto: l'HMM passa a HIGH durante la discesa e il tetto di
esposizione HIGH tiene il book tra il 7 e il 15 %; il regime costante resta
al tetto MID (20-27 %), gli stop lo fanno uscire e i rientri lo riportano
dentro, finché a gennaio 2025 scatta l'interruttore (HALT_ALL, 21 barre
fuori) e alla ripartenza il ribasso continua.  È il caso per cui il regime
esiste, e l'unico dei quattro scenari in cui conta molto; nelle finestre
storiche 2016-2026 un ribasso così lungo non c'è (il 2022 è il più vicino),
il che spiega perché le misure di `allocation_edge.md` non lo vedevano.

## 4. Cosa cambierebbe nel live

**Niente.**  La Fase 1 non passa, quindi non ho aggiunto il supporto live di
`regime_source: constant`: `main.py` continua a rifiutarlo (test esistente in
`tests/test_regime_nulls.py`), il default resta `hmm`, l'HMM resta
addestrato, caricato e riaddestrato come oggi.  Nessun file di codice o di
configurazione è cambiato in questo studio; l'unica aggiunta è questo report
(e il prompt).

## 5. Assunzioni e limiti

* **Tre finestre di validazione, 6 anni in tutto, due universi di 10 nomi.**
  L'intervallo del bootstrap è largo ±0,27; la differenza misurata (−0,25) è
  vicina al bordo e il segno è l'opposto di quello in selezione.  Il risultato
  onesto non è "l'HMM è meglio" ma "**togliere l'HMM non è dimostrato
  innocuo**": è il criterio scelto in anticipo, ed è quello che fallisce.
* **Lo stress è un solo percorso per scenario**, iniettato a metà del periodo
  sugli stessi 10 titoli; il 2008 del bot di oggi (−6,7 %) è più mite della
  sua finestra senza crollo (−11,7 %), come già notato in `stop_churn.md` §9.
  Va letto come ordine di grandezza, ma un'esposizione che non scende in un
  ribasso lungo è un rischio reale, e un regime costante per costruzione non
  la fa scendere: solo gli stop e l'interruttore la tagliano.
* **Le finestre di validazione sono ora guardate.**  Qualunque variante futura
  "senza HMM" (LOW, HIGH, volatility targeting) scelta dopo questo studio non
  avrà più una validazione vergine: non ci sono dati più vecchi del 2016 nella
  cache.
* **Liquidità a 0, Sharpe al netto del 4,5 %**: per questo i confronti sono
  allo stesso beta e α è riportato a parte.
* **Il back-test non vede l'intraday**, l'ordine reale degli ordini, i
  riavvii: vedi `stop_churn.md` §8-§9.  Nulla di nuovo da verificare in paper
  trading, perché il bot non cambia.

## Riprodurre

```bash
python tools/evaluate.py config/variants/e_per_symbol.yaml config/variants/pn_constant.yaml --windows validate --stress universe --out results_eval/nr_validate
python tools/evaluate.py --report results_eval/nr_validate
python tools/evaluate.py --report results_eval/nr_validate --windows validate --mode full --compare pn_constant:e_per_symbol
python tools/evaluate.py --report results_eval/nr_validate --windows validate --mode alloc --compare pn_constant:e_per_symbol
python -m pytest tests -q
```

La riga di selezione del §2.3 richiede i run di `allocation_edge.md`
(`--out results_eval/ae_select`) e
`python tools/evaluate.py --report results_eval/ae_select --windows select --mode full --compare pn_constant:e_per_symbol`.
