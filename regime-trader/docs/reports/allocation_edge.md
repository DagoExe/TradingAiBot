# Il modello di allocazione ha un vantaggio di timing?

Ottobre 2026, base `9f9c285`.  Back-test su barre giornaliere, conto simulato
da 100 000 $, universo con **bias di sopravvivenza** (i mega-cap di oggi).
Conta il confronto relativo, non il rendimento assoluto: nulla qui dice che il
bot sia "profittevole".

## In breve

**1. C'è un vantaggio di timing? No.**  Sulle finestre di selezione (10 titoli,
2018-2023), in tutte e due le modalità di dimensionamento:

* il modello sta al **9° percentile** (`pooled`) e al **3° percentile**
  (`per_symbol`) della distribuzione nulla a regime rimescolato: 200 percorsi
  con gli stessi regimi, nella stessa quantità e con le stesse durate, messi in
  ordine casuale, fanno **meglio** del modello nel 91 % e nel 97 % dei casi;
* non batte un regime costante allo stesso beta (`pooled` ΔSharpe −0,06
  [−0,27; +0,22]; `per_symbol` −0,18 [−0,38; +0,13]);
* fa peggio di una regola banale di volatility targeting (`pooled` −0,25
  [−0,63; +0,06], P 8 %; `per_symbol` −0,56 [−1,06; −0,30], P 0 %).

Lo Sharpe 0,43 del modo `pooled` è **esposizione al mercato**, non timing: lo
stesso dimensionamento con un regime fisso fa 0,49 (sempre MID) e 0,63
(sempre LOW).  Il regime predice la volatilità dei giorni successivi (lo fa
qualunque misura di volatilità recente, e la volatilità realizzata a 20 giorni
lo fa meglio), ma **non predice il rendimento**, e la sua mappa a tre livelli
non separa MID da HIGH.

**2 e 3 non servono**, come da metodo: non c'è un vantaggio da perdere nel live
né da recuperare.  Non ho lanciato l'attribuzione regola per regola né le
finestre di validazione.

**Il live non cambia.**  Le aggiunte sono strumenti di misura solo back-test
(`hmm.regime_source: constant | shuffled`, nuove colonne e opzioni di
`tools/evaluate.py`) e una correzione del back-tester (§5) che non tocca i
numeri pubblicati finora.

## 1. Metodo

Tutto in "solo allocazione" (stop e interruttore spenti), sulle finestre di
selezione di `tools/evaluate.py`: S18 (2018-02 → 2019-08) e S19 (2019-09 →
2023-09), 10 titoli.  Riferimenti: `baseline` (`sizing: pooled`) e
`e_per_symbol` (`sizing: per_symbol`, cioè il bot di oggi dimensionato come il
live).

**Benchmark nulli** (stesso simulatore, stessi simboli, stessi segnali e stesso
dimensionamento; cambia solo da dove viene il regime):

* `constant` — un solo regime su ogni barra (`hmm.constant_tier`: `mid`,
  varianti `n_constant` / `pn_constant`; `low`, varianti `*_constant_low`),
  probabilità 1, mai in transizione.  Confrontato **allo stesso beta** del
  modello: con la liquidità a 0, k × i rendimenti è esattamente il book con k
  volte l'esposizione.
* `shuffled` — l'HMM è stimato come per `hmm` e il suo percorso fuori campione
  è calcolato barra per barra come nella simulazione; poi i **run** del
  percorso (tratti consecutivi nello stesso livello LOW/MID/HIGH) sono messi in
  ordine casuale, fold per fold, con seme `(shuffle_seed, fold)`.  Ogni barra
  porta con sé il suo record intero (stato, probabilità, transizione,
  flicker): quota di tempo per livello, durate dei regimi e modalità di
  incertezza restano quelle del modello; si perde solo *quando* accade cosa.
  200 semi (0…199).  Ogni percorso è riportato al beta del modello prima del
  confronto.  Il percentile è la quota di percorsi nulli sotto il modello
  (calcolato sulla media delle due finestre, seme per seme).
* **regole esterne** sull'universo equipesato, decise sulla chiusura e
  applicate dalla barra successiva, slippage 0,05 % sul turnover: SMA200 su
  SPY (80 % dentro / 0 fuori) e volatility targeting (10 % / vol realizzata 20
  giorni dell'universo, tetto 80 %).  Confrontate allo stesso beta.

**Metriche**: Sharpe (rf 4,5 %), **α** = rendimento medio annuo sopra
β × mercato (equipesato, entrambi con liquidità a 0: non dipende dal tasso),
esposizione media (lordo / NAV alla chiusura).  **Bootstrap appaiato** a
blocchi di 20 giorni (gli stessi giorni per A, B e mercato, beta ristimato in
ogni campione, media delle due finestre), intervallo al 90 % e P(Δ > 0).

**Test diretto del segnale**: rendimento e volatilità dei 5, 10, 20 giorni
*successivi* (t+1 … t+h) di SPY e dell'universo, per livello di regime,
intervalli bootstrap a blocchi; accanto, la stessa divisione fatta con la
volatilità realizzata a 20 giorni contro i suoi terzili degli ultimi 252
giorni (causale).

**Look-ahead**: le regole esterne e la divisione per volatilità usano solo
barre fino a quella di decisione (test che alterano il futuro e verificano che
il passato non cambi).  Il percorso rimescolato invece mette su una barra un
run deciso da prezzi successivi: è il senso di un nullo (l'etichetta non ha
nulla a che fare con la barra) e il motivo per cui il live rifiuta queste
sorgenti.  Con la permutazione disattivata il percorso rimescolato riproduce il
back-test `hmm` al centesimo, in entrambe le modalità (test).

## 2. Risultati (selezione, solo allocazione)

### 2.1 Modello, regime costante, regole esterne

Medie di S18 e S19.

| variante | sizing | Sharpe | α %/anno | beta | esposizione | mkt×β Sh | maxDD |
|---|---|---|---|---|---|---|---|
| `baseline` (modello) | pooled | 0,43 | +0,1 | 0,47 | 0,53 | 0,50 | −18,5 % |
| `n_constant` (sempre MID) | pooled | 0,49 | +0,3 | 0,47 | 0,49 | 0,50 | −20,6 % |
| `n_constant_low` (sempre LOW) | pooled | 0,63 | +0,4 | 0,78 | 0,80 | 0,63 | −32,4 % |
| `e_per_symbol` (modello) | per_symbol | 0,02 | −4,0 | 0,35 | 0,37 | 0,39 | −18,1 % |
| `pn_constant` (sempre MID) | per_symbol | 0,25 | −2,1 | 0,40 | 0,39 | 0,44 | −19,9 % |
| `pn_constant_low` (sempre LOW) | per_symbol | 0,24 | −4,0 | 0,51 | 0,49 | 0,52 | −24,6 % |
| `ref_sma200` | equipesato | 0,54 | +4,1 | 0,41 | 0,62 | 0,46 | −21,1 % |
| `ref_vol_target` | equipesato | 0,57 | +2,3 | 0,35 | 0,44 | 0,38 | −13,4 % |

Senza regime il modo `pooled` resta dov'era (α ≈ 0: sta sulla linea
"mercato × beta"); il regime non aggiunge nulla.  In `per_symbol` togliere il
regime *migliora* lo Sharpe (0,02 → 0,25), allo stesso beta.

### 2.2 Distribuzione nulla a regime rimescolato (200 percorsi)

α e Sharpe dei percorsi nulli riportati al beta del modello; "pct" = quota di
percorsi nulli sotto il modello.

| modello | finestra | esposizione modello / nullo | α modello | α nullo p5 / p50 / p95 | pct α | Sharpe modello | Sharpe nullo p5 / p50 / p95 | pct Sh |
|---|---|---|---|---|---|---|---|---|
| `baseline` | S18 | 0,51 / 0,52 | −4,9 | −7,8 / −1,9 / +4,5 | 20 | −0,20 | −0,41 / 0,01 / 0,44 | 20 |
| `baseline` | S19 | 0,54 / 0,55 | +5,0 | +4,3 / +8,0 / +11,2 | 11 | 1,05 | 1,01 / 1,23 / 1,42 | 11 |
| `baseline` | **media** | 0,53 / 0,53 | +0,1 | −0,7 / +2,8 / +6,7 | **9** | 0,43 | 0,37 / 0,61 / 0,85 | **9** |
| `e_per_symbol` | S18 | 0,39 / 0,39 | −9,5 | −8,7 / −4,6 / −1,0 | 2 | −0,71 | −0,64 / −0,31 / −0,01 | 2 |
| `e_per_symbol` | S19 | 0,34 / 0,34 | +1,5 | +0,7 / +2,1 / +3,4 | 26 | 0,76 | 0,67 / 0,80 / 0,92 | 28 |
| `e_per_symbol` | **media** | 0,37 / 0,37 | −4,0 | −3,4 / −1,3 / +0,7 | **3** | 0,02 | 0,07 / 0,25 / 0,42 | **4** |

Criterio del prompt: ≥ 90° percentile.  Il modello è sotto la **mediana** in
ogni finestra e modalità.  L'ordine vero dei regimi è peggio di un ordine a
caso.  Un'ipotesi coerente con §2.4, non misurata direttamente: il regime
cambia *dopo* i movimenti (taglia l'esposizione dopo i ribassi, quando la
volatilità è già salita, e la rialza dopo i rimbalzi), e su questo campione
questo costa.

### 2.3 Confronti appaiati (bootstrap a blocchi di 20 giorni, B allo stesso beta di A)

| A | B | ΔSharpe [90 %] | P(Δ>0) | Δα %/anno [90 %] | P(Δ>0) |
|---|---|---|---|---|---|
| `baseline` | `n_constant` | −0,06 [−0,27; +0,22] | 45 % | −0,1 [−2,9; +4,2] | 62 % |
| `baseline` | `n_constant_low` | −0,07 [−0,28; +0,22] | 44 % | −0,1 [−3,0; +4,4] | 62 % |
| `baseline` | `ref_sma200` | −0,14 [−0,60; +0,31] | 30 % | −5,4 [−15,9; +3,9] | 15 % |
| `baseline` | `ref_vol_target` | −0,25 [−0,63; +0,06] | 8 % | −3,7 [−9,7; +0,9] | 8 % |
| `e_per_symbol` | `pn_constant` | −0,18 [−0,38; +0,13] | 22 % | −2,1 [−4,7; +1,4] | 21 % |
| `e_per_symbol` | `pn_constant_low` | −0,09 [−0,31; +0,20] | 35 % | −1,2 [−3,6; +2,2] | 33 % |
| `e_per_symbol` | `ref_sma200` | −0,47 [−1,07; −0,04] | 4 % | −7,5 [−16,6; −0,9] | 4 % |
| `e_per_symbol` | `ref_vol_target` | −0,56 [−1,06; −0,30] | 0 % | −6,4 [−12,5; −3,3] | 0 % |

Nessun confronto è a favore del modello.  Gli unici intervalli che escludono lo
zero sono contro di lui (regole esterne vs dimensionamento live: lì pesa anche
il book del live, più piccolo e meno diversificato dell'equipesato).

### 2.4 Il segnale: cosa predice il regime

Selezione (S18+S19 insieme, 1386 barre), SPY, intervalli al 90 %:

| | LOW | MID | HIGH | HIGH − LOW | ρ(livello, valore) |
|---|---|---|---|---|---|
| vol 5 g successivi, regime | 12,3 % | 18,9 % | 18,5 % | +6,2 [+3,4; +8,9] | +0,28 [+0,17; +0,38] |
| vol 5 g successivi, vol 20 g | 11,5 % | 14,1 % | 22,9 % | +11,3 [+7,0; +16,3] | +0,42 [+0,31; +0,51] |
| rendimento 20 g successivi, regime | +0,42 % | +2,23 % | −0,07 % | −0,49 [−2,43; +1,07] | −0,01 [−0,16; +0,12] |
| rendimento 20 g successivi, vol 20 g | +1,20 % | +1,45 % | +0,24 % | −0,96 [−3,01; +0,79] | −0,02 [−0,19; +0,13] |

Stesso quadro a 10 giorni e sull'universo equipesato (universo, 20 giorni:
HIGH − LOW vol +8,3 [+3,7; +12,3] con il regime, +14,5 [+10,2; +20,2] con la
vol a 20 giorni; rendimento −1,55 [−4,49; +1,54]).

* Il regime **predice la volatilità**, ma meno della semplice volatilità a 20
  giorni (ρ 0,28 contro 0,42-0,46), e **MID e HIGH hanno la stessa volatilità
  futura** (18,9 contro 18,5 %): la terza fascia non distingue nulla.
* **Nessun livello predice il rendimento**: tutte le differenze includono lo
  zero, le correlazioni sono ≈ 0.
* Un regime che predice solo la volatilità può valere qualcosa (meno
  esposizione quando il rischio è alto: è ciò che fa il volatility targeting,
  §2.3), ma qui la predizione è più debole di quella gratuita e arriva tardi.

### 2.5 Quanto il regime muove davvero l'esposizione

Esposizione media per livello del giorno prima (solo allocazione, S18 / S19):

| | LOW | MID | HIGH |
|---|---|---|---|
| `pooled` | 0,79 / 0,80 | 0,47 / 0,47 | 0,24 / 0,23 |
| `per_symbol` | 0,51 / 0,41 | 0,42 / 0,35 | 0,23 / 0,21 |

Nel modo `pooled` il regime decide l'esposizione quasi da solo (sono i tetti
80 / 48 / 24 %).  Nel modo `per_symbol` il budget di rischio diviso per gli
slot, la correlazione e il settore tengono LOW e MID quasi allo stesso livello:
il regime pesa meno — ma, visto §2.2, non c'era un vantaggio da diluire.

## 3. Risposte

1. **Vantaggio di timing: no.**  Il regime non sceglie l'esposizione meglio di
   un'esposizione costante allo stesso livello (§2.1, §2.3), e fa peggio della
   maggior parte dei regimi a caso con la stessa persistenza (9° e 3°
   percentile, §2.2).  Il 0,43 / 0,60 del modo `pooled` è esposizione a un
   universo salito molto: con il regime fisso il numero resta o sale.
2. **Dove si perde nel live**: non applicabile.  La differenza tra `pooled`
   (0,43) e `per_symbol` (0,02) misurata nello studio precedente è una
   differenza di **book** (composizione, budget di rischio, correlazione), non
   di timing: anche senza regime i due modi restano lontani (0,49 contro 0,25).
3. **Si può tenere con un altro dimensionamento**: non applicabile — non c'è
   nulla da tenere.

Criterio di successo: il primo punto (α > 0 contro la costante e ≥ 90°
percentile del nullo) fallisce già in selezione; i successivi (validazione,
bot completo, stress) non sono stati misurati perché non c'è una
configurazione candidata.

## 4. Osservazione, non una raccomandazione

Nel bot completo (stop e interruttore accesi) il regime costante MID
dimensionato come il live (`pn_constant`) fa in selezione Sharpe 0,29 con
Δ +0,14 su "mercato × beta", contro 0,09 / −0,02 del bot di oggi.  È una
sola coppia di finestre, dentro il rumore stimato (±0,3), e non è stata
validata: **non** la propongo come cambio.  Dice però che togliere l'HMM non
costerebbe nulla di misurabile e semplificherebbe il bot; se si vuole
provare questa strada, va scelta prima e poi validata su S23, E19, E23 con
lo stesso protocollo (`tools/evaluate.py config/variants/pn_constant.yaml
--windows validate --stress universe`).

## 5. Cosa cambia nel codice

**Nel comportamento live: niente.**  `main.py` rifiuta ogni sorgente di regime
che non sia `hmm` (già così; test aggiunto per `constant` e `shuffled`).

Parametri nuovi (`config/settings.yaml`, README, sezione *Configuration
Guide*), tutti back-test:

| chiave | valori | a cosa serve |
|---|---|---|
| `hmm.regime_source` | … / `constant` / `shuffled` | sorgenti nulle |
| `hmm.shuffle_seed` | 0 | seme dell'ordine dei run (`shuffled`) |
| `hmm.constant_tier` | `mid` (`low` / `high`) | il livello di ogni barra (`constant`) |

`tools/evaluate.py`: colonne α ed esposizione media; `--null N` (percentili
contro N percorsi rimescolati, un fit dell'HMM per gruppo di semi), `--refs`
(SMA200, volatility targeting), `--compare A:B` (bootstrap appaiato allo
stesso beta), `--forward` (test del segnale).  Il back-tester registra
l'esposizione e il livello di strategia di ogni barra
(`BacktestResult.metadata["exposure"]`, `["regimes"]`).

**Correzione nel back-tester.**  In `per_symbol` il `RiskManager` usato per
dimensionare era riusato tra due `run()` sullo stesso oggetto: il controllo
anti-duplicato (stesso simbolo entro 60 s) ricordava gli ordini del primo run,
e al secondo — le cui date ricominciano prima — rifiutava quasi ogni
ingresso (esposizione 0,02).  Ora ogni `run()` ne crea uno nuovo.  I numeri
pubblicati finora non ne erano toccati (`tools/evaluate.py` e gli stress
creano un back-tester per run); lo era il primo giro di questo studio, rifatto.

Test: `tests/test_regime_nulls.py` (permutazione dei run, sorgente costante,
regole esterne causali, percorso rimescolato = run `hmm` senza permutazione,
nessun nuovo fit tra i semi, secondo run identico al primo, rifiuto nel live) e
`tests/test_evaluate_stats.py` (confronto allo stesso beta, bootstrap, finestre
forward, divisione per volatilità causale).  Suite: 717 passati, 6 saltati
(prima 684 + 6).

## 6. Assunzioni e limiti

* **Due finestre, 5,5 anni, un universo di 10 titoli scelti a posteriori.**
  Un intervallo di Sharpe largo ±0,3-0,4.  La conclusione regge perché è
  coerente in tutte le misure (nullo, costante, regole esterne, segnale,
  entrambe le modalità), non perché un singolo numero sia significativo.  La
  validazione non è stata guardata: un vantaggio che non c'è in selezione non
  si valida.
* **Il nullo rimescolato conserva la quantità di tempo in ogni livello**, che
  il modello decide guardando tutto il fold: non è un'alternativa
  realizzabile, misura solo il valore dell'ordine.  Due run uguali che finiscono
  vicini si fondono (durata media un po' più lunga del modello).  Nel bot
  completo l'HMM salta le barre ferme per l'interruttore, il percorso
  precomputato no: per questo il nullo è stato usato solo in solo allocazione.
* **Il confronto allo stesso beta riscala i rendimenti** (esatto con liquidità
  a 0, ma oltre i tetti di esposizione per k > 1: un book che il live non
  potrebbe tenere).  Serve a separare il timing dal livello, non a proporre
  una leva.
* **Liquidità a 0, Sharpe al netto del 4,5 %**: per questo α è riportato a
  parte e i confronti sono allo stesso beta.
* **Le regole esterne** girano sull'equipesato con esecuzione chiusura su
  chiusura, non nel simulatore con il dimensionamento live: sono un
  riferimento, non un'alternativa pronta.
* **Il back-test non vede l'intraday** né l'ordine reale degli ordini; vedi
  `docs/reports/stop_churn.md` §9.

Da verificare in paper trading: nulla di nuovo (il bot non cambia).  Restano
le verifiche di `stop_churn.md` §9.  Se mai si provasse il bot senza HMM
(§4), lo si sceglie e valida prima in back-test.

## Riprodurre

```bash
python tools/evaluate.py config/variants/baseline.yaml config/variants/e_per_symbol.yaml config/variants/n_constant.yaml config/variants/n_constant_low.yaml config/variants/pn_constant.yaml config/variants/pn_constant_low.yaml --windows select --refs --null 200 --out results_eval/ae_select
python tools/evaluate.py --report results_eval/ae_select
python tools/evaluate.py --report results_eval/ae_select --windows select --compare baseline:n_constant e_per_symbol:pn_constant baseline:ref_vol_target e_per_symbol:ref_vol_target
python tools/evaluate.py --report results_eval/ae_select --windows select --forward
python -m pytest tests -q
```

(Il primo giro qui sopra è stato lanciato prima della correzione del §5: la
distribuzione nulla `per_symbol` del report viene da un secondo giro,
`--null 200` su `e_per_symbol`, dopo la correzione.  Rilanciato oggi, il
comando sopra dà entrambe in un colpo.)
