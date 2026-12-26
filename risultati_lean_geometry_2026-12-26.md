# Lean Geometry — Risultati sperimentali al 26 dicembre 2026

Progetto Computer Vision, laboratorio ALCOR, Sapienza Università di Roma. Stato verificato su Tower Titan, repository `Computer_Vision_Project` al commit `1cfd70e`.

## 1. Protocollo e stato della campagna

L’obiettivo è valutare il contributo del pre-training self-supervised LeJEPA Classic e Dense rispetto all’inizializzazione Random degli encoder leggeri. Il pre-training usa congiuntamente NYU raw e KITTI raw, con batch bilanciati, train split separati dalla validation e dal test, seed 0. I fine-tuning sono specifici per dataset.

Il protocollo prevede 6 pre-training, 18 fine-tuning con encoder unfrozen e 18 con encoder frozen. La campagna corrente si concentra sui training unfrozen. I risultati riportati derivano da un singolo seed e consentono confronti preliminari entro ciascun modello.

| Modello | Pre-training Classic | Pre-training Dense | Unfrozen eseguiti | Frozen completati |
|---|---:|---:|---:|---:|
| FlexDepth-Nano | 50/50 | 50/50 | 6/6 (pilot) | 0/6 |
| BoRe-Depth | 50/50 | 50/50 | 6/6 (prima dell’audit del 19/12) | 0/6 |
| ZipDepth-Base | 50/50 | 50/50 | 6/6 | 0/6 |

I risultati delle run FlexDepth sono quelli dell’ultimo checkpoint, dopo 30 + 20 epoche. Le run NYU precedono l’introduzione della validation depth. Per BoRe-Depth si usa lo stage 1 da 100 epoche e il checkpoint con AbsRel minimo in validation. La verifica del 26 dicembre ha confermato l’allineamento dei dati NYU e ha aggiornato la scelta del checkpoint Classic dall’epoca 99 alla 79 (§5). I sei fine-tuning ZipDepth hanno completato 25 epoche ciascuno. I quattro modelli Classic e Dense sono stati valutati il 26 dicembre su GPU TITAN V con autocast FP16, usando il checkpoint finale model.pt.

## 2. Risultati sintetici sul test set

NYU Depth V2 comprende 654 immagini di test; KITTI Eigen benchmark comprende 652 immagini con ground truth migliorata. Le metriche seguono i crop e i limiti di profondità del protocollo (10 m per NYU, 80 m per KITTI). Si riportano AbsRel e δ1, rispettivamente da minimizzare e massimizzare. L’allineamento principale è median scaling per FlexDepth e BoRe-Depth, scale-and-shift su inverse depth per ZipDepth.

| Modello | Dataset | Allineamento | Riferimento | Random | Classic | Dense |
|---|---|---|---:|---:|---:|---:|
| FlexDepth-Nano | NYU Depth V2 | median | 0.1860 / 0.7189 | 0.2215 / 0.6580 | **0.1984** / **0.6790** | 0.2141 / 0.6419 |
| FlexDepth-Nano | KITTI Eigen benchmark | median | 0.0811 / 0.9238 | 0.1264 / 0.8422 | **0.1102** / **0.8728** | 0.1193 / 0.8611 |
| BoRe-Depth | NYU Depth V2 | median | 0.1019 / 0.8823 | **0.1633** / **0.7806** | 0.16375 / 0.77825 | 0.1682 / 0.7739 |
| BoRe-Depth | KITTI Eigen benchmark | median | 0.0788 / 0.9307 | 0.1136 / 0.8650 | **0.0919** / **0.9067** | 0.1023 / 0.8859 |
| ZipDepth-Base | NYU Depth V2 | scale_shift | 0.0981 / 0.9047 | 0.1565 / 0.7655 | 0.1411 / 0.8024 | **0.1300** / **0.8295** |
| ZipDepth-Base | KITTI Eigen benchmark | scale_shift | 0.0882 / 0.9151 | 0.1095 / 0.8733 | 0.1024 / 0.8880 | **0.1016** / **0.8899** |

Valori nelle celle espressi come AbsRel / δ1. Il grassetto evidenzia il risultato migliore tra Random, Classic e Dense per ciascuna metrica, a parità di modello, dataset e allineamento. Nelle tabelle percentuali Random corrisponde a 0%. Il riferimento ZipDepth usa qui la stessa risoluzione di input del fine-tuning, secondo la valutazione del 20 dicembre. FlexDepth NYU usa il checkpoint di riferimento riaddestrato con la ricetta originale.

### Variazione percentuale rispetto a Random

Calcolo con la formula `100 × (valore − Random) / Random`. Per FlexDepth e BoRe-Depth si usa median scaling. Per ZipDepth si usa scale-and-shift. Per BoRe-Depth NYU Classic 79 le variazioni sono approssimate, usando le cinque cifre decimali del test e i valori completi di Random. Le altre variazioni usano i valori a precisione completa.

| Modello | Dataset | Inizializzazione | AbsRel ↓ | SqRel ↓ | RMSE ↓ | RMSE log ↓ | δ1 ↑ | δ2 ↑ | δ3 ↑ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| FlexDepth-Nano | NYU | Classic | **-10.42%** | **-23.98%** | **-10.44%** | **-10.73%** | **+3.19%** | **+4.34%** | **+2.31%** |
| FlexDepth-Nano | NYU | Dense | -3.34% | -15.36% | -6.42% | -4.48% | -2.45% | +2.42% | +1.82% |
| FlexDepth-Nano | KITTI | Classic | **-12.85%** | **-19.74%** | **-10.60%** | **-12.73%** | **+3.63%** | **+1.47%** | **+0.57%** |
| FlexDepth-Nano | KITTI | Dense | -5.59% | -10.62% | -9.02% | -7.87% | +2.24% | +0.91% | +0.28% |
| BoRe-Depth | NYU | Classic | +0.26% | **-1.58%** | **-0.89%** | **-0.02%** | -0.30% | **+0.14%** | **+0.10%** |
| BoRe-Depth | NYU | Dense | +2.96% | +5.32% | +0.46% | +2.92% | -0.85% | -0.99% | -0.30% |
| BoRe-Depth | KITTI | Classic | **-19.12%** | **-23.03%** | **-14.14%** | **-17.24%** | **+4.83%** | **+1.56%** | **+0.43%** |
| BoRe-Depth | KITTI | Dense | -9.92% | -12.09% | -5.60% | -8.27% | +2.43% | +0.70% | +0.17% |
| ZipDepth-Base | NYU | Classic | -9.85% | -15.99% | -8.78% | -9.12% | +4.82% | +1.36% | +0.30% |
| ZipDepth-Base | NYU | Dense | **-16.95%** | **-23.70%** | **-14.23%** | **-15.37%** | **+8.37%** | **+1.92%** | **+0.34%** |
| ZipDepth-Base | KITTI | Classic | -6.45% | **-10.28%** | **-5.24%** | -6.67% | +1.68% | **+0.72%** | **+0.24%** |
| ZipDepth-Base | KITTI | Dense | **-7.25%** | -9.60% | -4.64% | **-6.78%** | **+1.90%** | +0.62% | +0.23% |

#### ZipDepth con gli altri allineamenti salvati

| Allineamento | Dataset | Inizializzazione | AbsRel ↓ | SqRel ↓ | RMSE ↓ | RMSE log ↓ | δ1 ↑ | δ2 ↑ | δ3 ↑ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| median | NYU | Classic | **-13.07%** | **-25.23%** | **-12.37%** | **-8.81%** | **+8.31%** | **+6.30%** | **+4.22%** |
| median | NYU | Dense | -7.41% | -9.83% | -1.90% | -6.63% | +6.80% | +5.51% | +3.29% |
| median | KITTI | Classic | -6.82% | -7.62% | -4.85% | -6.42% | +2.17% | +0.78% | +0.20% |
| median | KITTI | Dense | **-10.96%** | **-20.29%** | **-8.33%** | **-9.00%** | **+2.65%** | **+0.94%** | **+0.42%** |
| none | NYU | Classic | +0.75% | +1.51% | +0.95% | +3.21% | -53.56% | -51.64% | -53.20% |
| none | NYU | Dense | **-1.11%** | **-2.84%** | **-1.72%** | **-7.51%** | -29.65% | -16.23% | -16.66% |
| none | KITTI | Classic | -0.01% | -0.02% | -0.01% | -0.57% | **+155.55%** | **+87.92%** | **+129.78%** |
| none | KITTI | Dense | **-0.19%** | **-0.38%** | **-0.18%** | **-5.82%** | -45.04% | -53.28% | -59.22% |

## 3. Pre-training LeJEPA

I tempi sono ottenuti sommando la colonna `seconds` delle epoche realmente registrate. Il tempo complessivo a parete può includere pause, validazione e riavvii. Le loss finali dipendono dalla ricetta Classic o Dense e vanno interpretate nel contesto della rispettiva funzione obiettivo.

| Modello | Ricetta | Epoche | Step finali | Batch | Tempo epoche | Loss iniziale | Loss finale |
|---|---|---:|---:|---:|---:|---:|---:|
| FlexDepth-Nano | Classic | 50/50 | 42,800 | 64 | 21.12 h | 0.71761 | 0.19887 |
| FlexDepth-Nano | Dense | 50/50 | 42,800 | 64 | 20.79 h | 1.20645 | 0.01834 |
| BoRe-Depth | Classic | 50/50 | 42,800 | 64 | 29.70 h | 0.65945 | 0.12395 |
| BoRe-Depth | Dense | 50/50 | 42,800 | 64 | 35.82 h | 0.98373 | 0.01905 |
| ZipDepth-Base | Classic | 50/50 | 42,800 | 64 | 10.70 h | 0.66362 | 0.17246 |
| ZipDepth-Base | Dense | 50/50 | 42,800 | 64 | 9.24 h | 1.27922 | 0.01795 |

## 4. Metriche complete dei fine-tuning e dei riferimenti

Per ogni checkpoint sono riportate le quattro metriche di errore (↓) e δ1, δ2, δ3 (↑), di norma a quattro decimali. Per BoRe-Depth NYU Classic 79 sono riportate le cinque cifre disponibili nel riepilogo del lab. La valutazione ZipDepth alla risoluzione del fine-tuning proviene dal log del 20 dicembre, con l’arrotondamento originale a quattro decimali.

### Median scaling

| Modello | Dataset | Inizializzazione / checkpoint | AbsRel ↓ | SqRel ↓ | RMSE ↓ | RMSE log ↓ | δ1 ↑ | δ2 ↑ | δ3 ↑ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| FlexDepth-Nano | NYU Depth V2 | Reference NYU riaddestrato | 0.1860 | 0.1650 | 0.6690 | 0.2374 | 0.7189 | 0.9111 | 0.9735 |
| FlexDepth-Nano | NYU Depth V2 | Random | 0.2215 | 0.2322 | 0.7674 | 0.2718 | 0.6580 | 0.8803 | 0.9567 |
| FlexDepth-Nano | NYU Depth V2 | LeJEPA Classic | **0.1984** | **0.1765** | **0.6873** | **0.2427** | **0.6790** | **0.9186** | **0.9788** |
| FlexDepth-Nano | NYU Depth V2 | LeJEPA Dense | 0.2141 | 0.1965 | 0.7181 | 0.2597 | 0.6419 | 0.9016 | 0.9741 |
| FlexDepth-Nano | KITTI Eigen benchmark | Pesi pubblici | 0.0811 | 0.4516 | 3.6958 | 0.1265 | 0.9238 | 0.9849 | 0.9959 |
| FlexDepth-Nano | KITTI Eigen benchmark | Random | 0.1264 | 0.8974 | 5.0413 | 0.1908 | 0.8422 | 0.9528 | 0.9840 |
| FlexDepth-Nano | KITTI Eigen benchmark | LeJEPA Classic | **0.1102** | **0.7202** | **4.5071** | **0.1665** | **0.8728** | **0.9668** | **0.9897** |
| FlexDepth-Nano | KITTI Eigen benchmark | LeJEPA Dense | 0.1193 | 0.8021 | 4.5868 | 0.1757 | 0.8611 | 0.9615 | 0.9868 |
| BoRe-Depth | NYU Depth V2 | Pesi pubblici | 0.1019 | 0.0729 | 0.4308 | 0.1424 | 0.8823 | 0.9708 | 0.9918 |
| BoRe-Depth | NYU Depth V2 | Random | **0.1633** | 0.1332 | 0.5851 | 0.2039 | **0.7806** | 0.9389 | 0.9832 |
| BoRe-Depth | NYU Depth V2 | LeJEPA Classic (79) | 0.16375 | **0.13105** | **0.57987** | **0.20390** | 0.77825 | **0.94021** | **0.98420** |
| BoRe-Depth | NYU Depth V2 | LeJEPA Dense | 0.1682 | 0.1402 | 0.5877 | 0.2099 | 0.7739 | 0.9296 | 0.9803 |
| BoRe-Depth | KITTI Eigen benchmark | Pesi pubblici | 0.0788 | 0.3949 | 3.5231 | 0.1187 | 0.9307 | 0.9874 | 0.9973 |
| BoRe-Depth | KITTI Eigen benchmark | Random | 0.1136 | 0.7099 | 4.5654 | 0.1712 | 0.8650 | 0.9636 | 0.9895 |
| BoRe-Depth | KITTI Eigen benchmark | LeJEPA Classic | **0.0919** | **0.5464** | **3.9199** | **0.1417** | **0.9067** | **0.9786** | **0.9938** |
| BoRe-Depth | KITTI Eigen benchmark | LeJEPA Dense | 0.1023 | 0.6240 | 4.3098 | 0.1570 | 0.8859 | 0.9703 | 0.9912 |
| ZipDepth-Base | NYU Depth V2 | Pesi pubblici (ris. originale) | 0.1538 | 0.1334 | 0.6010 | 0.1989 | 0.7782 | 0.9379 | 0.9827 |
| ZipDepth-Base | NYU Depth V2 | Pesi pubblici (ris. fine-tuning) | 0.1682 | 0.1520 | 0.6421 | 0.2149 | 0.7474 | 0.9289 | 0.9786 |
| ZipDepth-Base | NYU Depth V2 | Random | 0.4207 | 1.1935 | 1.8208 | 0.4481 | 0.4160 | 0.6796 | 0.8407 |
| ZipDepth-Base | NYU Depth V2 | LeJEPA Classic | **0.3657** | **0.8923** | **1.5956** | **0.4086** | **0.4506** | **0.7224** | **0.8761** |
| ZipDepth-Base | NYU Depth V2 | LeJEPA Dense | 0.3896 | 1.0762 | 1.7861 | 0.4184 | 0.4443 | 0.7170 | 0.8683 |
| ZipDepth-Base | KITTI Eigen benchmark | Pesi pubblici (ris. originale) | 0.1229 | 0.6514 | 4.5986 | 0.1675 | 0.8430 | 0.9737 | 0.9957 |
| ZipDepth-Base | KITTI Eigen benchmark | Pesi pubblici (ris. fine-tuning) | 0.1323 | 0.9989 | 6.3446 | 0.2064 | 0.8183 | 0.9415 | 0.9808 |
| ZipDepth-Base | KITTI Eigen benchmark | Random | 0.1317 | 1.1429 | 5.4117 | 0.1834 | 0.8506 | 0.9594 | 0.9871 |
| ZipDepth-Base | KITTI Eigen benchmark | LeJEPA Classic | 0.1227 | 1.0558 | 5.1490 | 0.1716 | 0.8690 | 0.9669 | 0.9891 |
| ZipDepth-Base | KITTI Eigen benchmark | LeJEPA Dense | **0.1173** | **0.9110** | **4.9611** | **0.1669** | **0.8731** | **0.9684** | **0.9912** |

### Scale-and-shift su inverse depth

Per BoRe-Depth NYU Classic sono disponibili i valori dell’epoca 99, selezionata con il crop precedente. La riga è riportata come riferimento storico. Per l’epoca 79 il lab ha comunicato le metriche con median scaling.

| Modello | Dataset | Inizializzazione / checkpoint | AbsRel ↓ | SqRel ↓ | RMSE ↓ | RMSE log ↓ | δ1 ↑ | δ2 ↑ | δ3 ↑ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| FlexDepth-Nano | NYU Depth V2 | Reference NYU riaddestrato | 0.1522 | 0.1256 | 0.6000 | 0.2009 | 0.7779 | 0.9480 | 0.9866 |
| FlexDepth-Nano | NYU Depth V2 | Random | 0.1827 | 0.1666 | 0.6905 | 0.2312 | 0.6930 | 0.9222 | 0.9810 |
| FlexDepth-Nano | NYU Depth V2 | LeJEPA Classic | **0.1645** | **0.1365** | **0.6257** | **0.2097** | **0.7396** | **0.9427** | **0.9876** |
| FlexDepth-Nano | NYU Depth V2 | LeJEPA Dense | 0.1771 | 0.1519 | 0.6503 | 0.2226 | 0.7090 | 0.9317 | 0.9848 |
| FlexDepth-Nano | KITTI Eigen benchmark | Pesi pubblici | 0.0745 | 0.4241 | 3.6163 | 0.1202 | 0.9325 | 0.9863 | 0.9962 |
| FlexDepth-Nano | KITTI Eigen benchmark | Random | 0.1147 | 0.8248 | 4.9131 | 0.1787 | 0.8586 | 0.9599 | 0.9869 |
| FlexDepth-Nano | KITTI Eigen benchmark | LeJEPA Classic | **0.1013** | **0.6602** | **4.4258** | **0.1582** | **0.8860** | **0.9709** | **0.9913** |
| FlexDepth-Nano | KITTI Eigen benchmark | LeJEPA Dense | 0.1072 | 0.6858 | 4.5185 | 0.1656 | 0.8724 | 0.9666 | 0.9898 |
| BoRe-Depth | NYU Depth V2 | Pesi pubblici | 0.0818 | 0.0505 | 0.3604 | 0.1148 | 0.9267 | 0.9846 | 0.9958 |
| BoRe-Depth | NYU Depth V2 | Random | 0.1370 | 0.1075 | 0.5397 | 0.1761 | 0.8107 | 0.9613 | 0.9920 |
| BoRe-Depth | NYU Depth V2 | LeJEPA Classic (99, storico) | 0.1354 | 0.1035 | 0.5284 | 0.1742 | 0.8152 | 0.9640 | 0.9922 |
| BoRe-Depth | NYU Depth V2 | LeJEPA Dense | 0.1410 | 0.1110 | 0.5518 | 0.1805 | 0.7986 | 0.9604 | 0.9920 |
| BoRe-Depth | KITTI Eigen benchmark | Pesi pubblici | 0.0721 | 0.3980 | 3.5103 | 0.1128 | 0.9400 | 0.9883 | 0.9971 |
| BoRe-Depth | KITTI Eigen benchmark | Random | 0.1048 | 0.7011 | 4.4395 | 0.1616 | 0.8820 | 0.9686 | 0.9906 |
| BoRe-Depth | KITTI Eigen benchmark | LeJEPA Classic | **0.0858** | **0.5399** | **3.8199** | **0.1347** | **0.9180** | **0.9805** | **0.9938** |
| BoRe-Depth | KITTI Eigen benchmark | LeJEPA Dense | 0.0949 | 0.5946 | 4.1185 | 0.1479 | 0.9001 | 0.9741 | 0.9920 |
| ZipDepth-Base | NYU Depth V2 | Pesi pubblici (ris. originale) | 0.0907 | 0.0556 | 0.3848 | 0.1240 | 0.9186 | 0.9836 | 0.9958 |
| ZipDepth-Base | NYU Depth V2 | Pesi pubblici (ris. fine-tuning) | 0.0981 | 0.0633 | 0.4128 | 0.1330 | 0.9047 | 0.9815 | 0.9950 |
| ZipDepth-Base | NYU Depth V2 | Random | 0.1565 | 0.1289 | 0.5919 | 0.2007 | 0.7655 | 0.9447 | 0.9878 |
| ZipDepth-Base | NYU Depth V2 | LeJEPA Classic | 0.1411 | 0.1083 | 0.5400 | 0.1824 | 0.8024 | 0.9575 | 0.9908 |
| ZipDepth-Base | NYU Depth V2 | LeJEPA Dense | **0.1300** | **0.0984** | **0.5077** | **0.1698** | **0.8295** | **0.9628** | **0.9911** |
| ZipDepth-Base | KITTI Eigen benchmark | Pesi pubblici (ris. originale) | 0.1131 | 0.6422 | 4.1492 | 0.1523 | 0.8824 | 0.9813 | 0.9956 |
| ZipDepth-Base | KITTI Eigen benchmark | Pesi pubblici (ris. fine-tuning) | 0.0882 | 0.5121 | 3.9448 | 0.1326 | 0.9151 | 0.9835 | 0.9965 |
| ZipDepth-Base | KITTI Eigen benchmark | Random | 0.1095 | 0.7332 | 4.6460 | 0.1637 | 0.8733 | 0.9691 | 0.9916 |
| ZipDepth-Base | KITTI Eigen benchmark | LeJEPA Classic | 0.1024 | **0.6579** | **4.4027** | 0.1528 | 0.8880 | **0.9761** | **0.9939** |
| ZipDepth-Base | KITTI Eigen benchmark | LeJEPA Dense | **0.1016** | 0.6628 | 4.4302 | **0.1526** | **0.8899** | 0.9752 | 0.9938 |

## 5. BoRe-Depth: best validation e ultimo checkpoint

Il protocollo seleziona per BoRe-Depth l’epoca con AbsRel più basso nella validation. L’ultimo checkpoint è riportato per verificare la sensibilità alla selezione.

| Dataset | Inizializzazione | Epoch best (1-based) | AbsRel best | δ1 best | AbsRel epoch 100 | δ1 epoch 100 |
|---|---|---:|---:|---:|---:|---:|
| NYU Depth V2 | Random | 87 | 0.1633 | 0.7806 | 0.1655 | 0.7778 |
| NYU Depth V2 | LeJEPA Classic | 79 | 0.16375 | 0.77825 | 0.1682 | 0.7691 |
| NYU Depth V2 | LeJEPA Dense | 96 | 0.1682 | 0.7739 | 0.1714 | 0.7648 |
| KITTI Eigen benchmark | Random | 39 | 0.1136 | 0.8650 | 0.1009 | 0.8930 |
| KITTI Eigen benchmark | LeJEPA Classic | 96 | 0.0919 | 0.9067 | 0.0935 | 0.8988 |
| KITTI Eigen benchmark | LeJEPA Dense | 76 | 0.1023 | 0.8859 | 0.1024 | 0.8906 |

### Verifica BoRe-Depth su NYU del 26 dicembre

Tutte le 24.863 coppie RGB–pseudo-depth DAv2 misurano 608 × 448. Il controllo dei bordi su sette frame ha confermato l’allineamento dei contorni. La lista di validazione rigenerata coincide con l’originale e tutte le 1.025 coppie superano la soglia di 1.000 pixel validi. È stato quindi possibile riusare i pesi già addestrati.

Il lab ha rivalutato i 300 checkpoint con il crop di Eigen aggiornato e verificato le due migliori epoche per ogni inizializzazione con il trainer originale, un’immagine alla volta.

| Inizializzazione | Epoca con il crop precedente | Epoca con il nuovo crop | AbsRel in validazione |
|---|---:|---:|---:|
| Random | 87 | 87 | 0.165817 |
| Classic | 99 | 79 | 0.157720 |
| Dense | 96 | 96 | 0.168098 |

Con il nuovo crop, Classic 99 ottiene 0.157818 in validazione. Classic 79 riduce l’AbsRel di 0.000098 e diventa il checkpoint principale. Sul test con median scaling, Random ottiene l’AbsRel più basso tra le tre inizializzazioni. L’errore di Classic 79 supera quello di Random dello 0,26%.

Il confronto storico mostra l’effetto della selezione. Classic 99 ottiene valori migliori sul test per tutte e sette le metriche. Il criterio di scelta resta l’AbsRel in validazione.

| Metrica | Classic 79 | Classic 99 | Variazione 79 rispetto a 99 |
|---|---:|---:|---:|
| AbsRel ↓ | 0.16375 | 0.16177 | +1.22% |
| SqRel ↓ | 0.13105 | 0.12873 | +1.80% |
| RMSE ↓ | 0.57987 | 0.57437 | +0.96% |
| RMSE log ↓ | 0.20390 | 0.20150 | +1.19% |
| δ1 ↑ | 0.77825 | 0.78217 | −0.50% |
| δ2 ↑ | 0.94021 | 0.94170 | −0.16% |
| δ3 ↑ | 0.98420 | 0.98431 | −0.01% |

## 6. Risultati ZipDepth sul test set

Con encoder unfrozen, Dense ha l’AbsRel più basso tra le tre inizializzazioni su NYU (0,1300) e KITTI (0,1016). Il vantaggio rispetto a Classic è di 0,0111 su NYU e di 0,0009 su KITTI, calcolato prima dell’arrotondamento. Le sei run usano un solo seed.

Il [paper di ZipDepth, §4.1](https://arxiv.org/html/2607.08771v1#S4.SS1) descrive il passaggio da uno stadio di training al successivo senza specificare il criterio di selezione del checkpoint per il test. Il [trainer ufficiale](https://github.com/fabiotosi92/ZipDepth/blob/91f3fd21e131641f51e8d35736d1958350180e3a/zipdepth/training/trainer.py#L155-L175) salva un checkpoint per epoca e un modello finale. Per i nostri fine-tuning ZipDepth, `select_best: false` seleziona l’epoca 25.

## 7. Fonti dei risultati

Percorsi relativi a `/mnt/hhd3/masciarelli/`, salvo diversa indicazione.

- Protocollo: `Computer_Vision_Project/docs/protocol.md` e `Computer_Vision_Project/CLAUDE.md`.
- Riferimenti: `Computer_Vision_Project/results/step2_public/`; per FlexDepth KITTI è utilizzato il JSON aggiornato `runs/re32_public/flexdepth_kitti.json`.
- FlexDepth: `Computer_Vision_Project/results/round_1214_flexdepth/finetune/` e relativo `README.md`.
- BoRe-Depth: `runs/gpubest_ftu_bore_*`, `runs/gpulast_ftu_bore_*` e `runs/ftu_bore_*/best_epoch.txt`.
- Verifica BoRe-Depth NYU del 26 dicembre e test Classic 79 dal riepilogo del lab. Percorsi sul lab `runs/bore_nyu_audit_1912/verifica.md` e `runs/gpuval1912_ftu_bore_nyu_classic_e079/test_metrics_nyu_labeled_test.json`. L’archivio iniziale contiene il test Classic 99.
- ZipDepth: `runs/eval_ftu_zip_<dataset>_<random|classic|dense>/test_metrics_<split>.json`. I checkpoint sono in `runs/ftu_zip_<dataset>_<inizializzazione>/model.pt`. I riferimenti alla risoluzione del fine-tuning provengono da `runs/eval_pub_zip_*/stdout.log` del 20 dicembre.
- Pre-training: `runs/pretrain_*_joint_*/metrics.csv` e `encoder.pt`.
- Supervisore della campagna ZipDepth del 25 dicembre in `/home/masciarelli/alcor_training_2026-12/README.md`.
