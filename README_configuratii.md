# Scenarii SMACv2 pentru antrenare și testare

Pachetul are 34 de fișiere YAML, în 8 foldere. Fiecare folder este un meci diferit (ce rase luptă și câte unități sunt). În fiecare meci, **aliații** sunt agenții pe care îi antrenăm, iar **inamicii** sunt conduși de AI-ul din StarCraft II.

## 1. Ideea pe scurt

- Fișierul `train_mix` este pentru **antrenare**.
- Fișierele `test` sunt doar pentru **evaluare**. Ele arată dacă agenții se descurcă în situații pe care nu le-au văzut la antrenare.
- Un fișier `train` = o antrenare. Modelul obținut se evaluează pe testele din **același folder**.

La fiecare episod se aleg la întâmplare două lucruri: **pozițiile** de start și **compoziția** echipelor (ce unități primește fiecare). Testele schimbă unul dintre ele sau pe amândouă:

| Fișier | Poziții | Compoziție |
|---|---|---|
| `train_mix` | de bază | de bază |
| `test_mix_1_new_positions` | **noi** | ca la train |
| `test_mix_2_new_composition` | ca la train | **nouă** |
| `test_mix_3_new_both` | **noi** | **nouă** |

Pentru comparație, evaluați modelul și pe fișierul lui de train. Diferența dintre scorul de la train și cel de la test arată cât pierd agenții când situația e nouă.

**Verificare:** Marus a rulat fiecare configurație în StarCraft II (cu `random_agents.py`) și toate merg, fără erori.

## 2. De ce am structurat așa directoarele

- **Un folder = un meci.** Fiecare meci are rase, număr de unități și compoziții diferite, deci datele pe care le primesc agenții (observație, stare globală, acțiuni) au dimensiuni diferite de la un folder la altul. Un model antrenat pe un meci nu poate fi folosit direct pe altul, așa că am ținut într-un singur loc tot ce ține de același meci.
- **În fiecare folder: un train și testele lui.** `train_mix` și testele aferente descriu același meci (aceleași rase, același număr de unități), iar testele schimbă un singur lucru față de train: pozițiile, compoziția sau ambele. Astfel diferența de scor se poate pune pe seama schimbării respective.
- **Testele se folosesc doar pe modelul antrenat pe `train_mix`-ul din același folder.** Un test are sens doar față de train-ul lui, pentru că „nou" înseamnă nou față de ce a văzut agentul la antrenare. Un test dintr-un alt folder ar însemna alt meci, cu alte dimensiuni la intrare, deci modelul nici nu ar porni sau rezultatul nu ar mai fi comparabil. Nu amestecați testele între foldere.
- **Dificultatea este „7" în toate fișierele YAML.** Am lăsat-o la fel peste tot ca rezultatele să fie comparabile, dar rămâne la latitudinea voastră: o puteți schimba dacă vreți, cu condiția să folosiți aceeași valoare la train și la testele lui, și la fel pentru toți cei care compară rezultate.

## 3. Tipurile de poziții

| Nume în YAML | Ce înseamnă |
|---|---|
| `reflect_position` | Aliații apar la întâmplare într-o jumătate de hartă, inamicii în oglindă în cealaltă. |
| `surrounded` | Aliații sunt în centru, inamicii vin din 1-4 grupuri, pe diagonale. |
| `allies_surround_enemies` | Invers: inamicii sunt în centru, aliații în cerc în jurul lor. |
| `enemies_ambush_allies` | Aliații sunt grupați lângă o margine, inamicii îi așteaptă în față, în două grupuri laterale. |
| `allies_split_formation` | Aliații sunt împărțiți la întâmplare în grupuri mici, inamicii stau într-un singur grup în partea opusă. |
| `chaos_distribution` | Toate unitățile apar oriunde pe hartă, amestecate. |

Când un fișier are mai multe tipuri de poziții, toate au aceeași șansă.

**Atenție:** împărțirea train/test nu este aceeași peste tot.

| Foldere | Poziții la train | Poziții noi la test |
|---|---|---|
| cele 3 `*_baseline` (5v5) | reflect, surrounded, allies_surround_enemies, chaos | enemies_ambush_allies, allies_split_formation |
| toate celelalte | reflect, surrounded, enemies_ambush_allies, allies_split_formation | allies_surround_enemies, chaos |

## 4. Folderele, pe rând

Procentele sunt șansa fiecărui tip la alegerea unei unități. De exemplu, „marine 45%” nu înseamnă exact 45% din echipă în fiecare episod.

### 3.1 `terran_baseline`: 5 Terran vs 5 Terran

Unități: marine, marauder, medivac.

- **`sc2_gen_terran`**: fișierul original SMACv2, folosit ca reper. Marine 45%, marauder 45%, medivac 10%. Ambele echipe primesc aceleași unități. Poziții: reflect sau surrounded.
- **`train_mix`**: fiecare echipă primește separat unul din 3 stiluri, deci sunt 9 combinații, cu șanse egale:
  - echilibrat: marine 45, marauder 45, medivac 10
  - mai mult marine: 80 / 10 / 10
  - mai mult marauder: 10 / 80 / 10
- **`test_mix_1`**: echipe ca la train, poziții noi.
- **`test_mix_2`**: poziții ca la train, multe medivac: 30 / 30 / 40, la ambele echipe.
- **`test_mix_3`**: poziții noi și multe medivac.

### 3.2 `zerg_baseline`: 5 Zerg vs 5 Zerg

Unități: zergling, hydralisk, baneling. Aceeași structură ca la Terran.

- **`sc2_gen_zerg`**: originalul. Zergling 45%, hydralisk 45%, baneling 10%, aceleași unități la ambele echipe. Poziții: reflect sau surrounded.
- **`train_mix`**: 9 combinații din 3 stiluri (zergling / hydralisk / baneling): 45/45/10, 80/10/10, 10/80/10.
- **`test_mix_1`**: echipe ca la train, poziții noi.
- **`test_mix_2`**: poziții ca la train, multe baneling: 30/30/40.
- **`test_mix_3`**: poziții noi și multe baneling.

### 3.3 `protoss_baseline`: 5 Protoss vs 5 Protoss

Unități: stalker, zealot, colossus. Aceeași structură.

- **`sc2_gen_protoss`**: originalul. Stalker 45%, zealot 45%, colossus 10%, aceleași unități la ambele echipe. Poziții: reflect sau surrounded.
- **`train_mix`**: 9 combinații din 3 stiluri (stalker / zealot / colossus): 45/45/10, 80/10/10, 10/80/10.
- **`test_mix_1`**: echipe ca la train, poziții noi.
- **`test_mix_2`**: poziții ca la train, mulți colossus: 30/30/40.
- **`test_mix_3`**: poziții noi și mulți colossus.

### 3.4 `terran_zerg_6v6`: 6 Terran (aliați) vs 6 Zerg (inamici)

- **`train_mix`**: 9 combinații, 3 stiluri pentru fiecare echipă:
  - Terran (marine / marauder / medivac): 40/40/20, 70/20/10, 20/70/10
  - Zerg (zergling / hydralisk / baneling): 40/40/20, 70/20/10, 20/70/10
- **`test_mix_1`**: echipe ca la train, poziții noi.
- **`test_mix_2`**: poziții ca la train. Terran are 40% medivac, Zerg are 40% baneling (restul 30/30).
- **`test_mix_3`**: poziții noi și compoziția de la testul 2.

### 3.5 `terran_protoss_6v6`: 6 Terran (aliați) vs 6 Protoss (inamici)

- **`train_mix`**: 9 combinații, 3 stiluri pentru fiecare echipă:
  - Terran (marine / marauder / medivac): 40/40/20, 70/20/10, 20/70/10
  - Protoss (stalker / zealot / colossus): 40/40/20, 70/20/10, 20/70/10
- **`test_mix_1`**: echipe ca la train, poziții noi.
- **`test_mix_2`**: poziții ca la train. Terran are 40% medivac, Protoss are 40% colossus (restul 30/30).
- **`test_mix_3`**: poziții noi și compoziția de la testul 2.

### 3.6 `protoss_zerg_6v7`: 6 Protoss (aliați) vs 7 Zerg (inamici)

Meci cu număr inegal: aliații sunt mai puțini. Aici sunt doar 2 teste.

- **`train_mix_random`**: Protoss: stalker 45%, zealot 45%, colossus 10%. Zerg: hydralisk 70%, zergling 20%, baneling 10%.
- **`test_mix_1_new_positions_random`**: echipe ca la train, poziții noi.
- **`test_4_pure_teams`**: poziții ca la train, dar fiecare echipă are **un singur tip** de unitate. Sunt 6 combinații egale: numai stalker, numai zealot sau numai colossus, contra numai zergling sau numai hydralisk.

### 3.7 `protoss_zerg+terran`: 7 Terran+Zerg (aliați) vs 6 Protoss (inamici)

Aliații au unități din două rase în aceeași echipă.

- **`train_mix`**:
  - Aliați: hydralisk 40%, marauder 30%, marine 15%, medivac 5%, zergling 5%, baneling 5%
  - Inamici: stalker 47.5%, zealot 47.5%, colossus 5%
- **`test_mix_1`**: echipe ca la train, poziții noi.
- **`test_mix_2`**: poziții ca la train, aliați noi. În jumătate din episoade sunt mai ales Terran (85%), în cealaltă jumătate mai ales Zerg (85%). Inamicii rămân ca la train.
- **`test_mix_3`**: poziții noi și aliații de la testul 2. Inamicii rămân ca la train.

### 3.8 `protoss+zerg_protoss+terran`: 6 Protoss+Terran (aliați) vs 6 Protoss+Zerg (inamici)

Ambele echipe au unități din două rase.

- **`train_mix`**: 6 tipuri cu șanse egale în fiecare echipă, dar **cel mult un colossus pe echipă**.
  - Aliați: stalker, zealot, colossus, marine, marauder, medivac
  - Inamici: stalker, zealot, colossus, zergling, hydralisk, baneling
- **`test_mix_1`**: echipe ca la train, poziții noi.
- **`test_mix_2`**: poziții ca la train, **fără colossus** la ambele echipe (celelalte 5 tipuri au câte 20%).
- **`test_mix_3`**: poziții noi și fără colossus.

La train, cam 1 din 9 meciuri nu are oricum niciun colossus, deci compoziția din testul 2 este doar parțial nouă.

## 5. Instalare

Aveți nevoie de StarCraft II, de harta `32x32_flat.SC2Map` în folderul `Maps\SMAC_Maps` al jocului (se află în `SMAC_Maps.zip` de la SMACv2) și de repo-ul smacv2, instalat din folderul care conține `setup.py`:

```
pip install -e .
pip install pyyaml
```

Apoi copiați fișierele din pachet peste cele din repo. Dacă ați modificat deja aceste fișiere, faceți întâi o copie.

| Din pachet | În repo |
|---|---|
| `cod_modificat\starcraft2.py` | `smacv2\env\starcraft2\starcraft2.py` |
| `cod_modificat\distributions.py` | `smacv2\env\starcraft2\distributions.py` |
| `cod_modificat\smac_maps.py` | `smacv2\env\starcraft2\maps\smac_maps.py` |
| `cod_modificat\random_agents.py` | `smacv2\examples\random_agents.py` |
| folderele din `configs\` | `smacv2\examples\configs\` |

Ce s-a schimbat în cod:

- `distributions.py`: pozițiile și compozițiile noi.
- `starcraft2.py`: suport pentru meciuri între rase diferite și pentru echipe din două rase.
- `smac_maps.py`: intrările pentru meciurile noi (`10gen_terran_zerg`, `10gen_mixed_tz_vs_p` etc.).
- `random_agents.py`: primește fișierul YAML ca argument. Cel original nu poate face asta.

## 6. Verificare rapidă

Din folderul care conține `setup.py`:

```
python smacv2\examples\random_agents.py "smacv2\examples\configs\terran_baseline\sc2_gen_terran_train_mix.yaml" --episodes 10 --render
```

Agenții se mișcă la întâmplare, deci e normal să piardă. Comanda verifică doar că scenariul pornește; nu antrenează nimic.
