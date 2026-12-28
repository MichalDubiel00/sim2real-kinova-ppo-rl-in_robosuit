# P85GL — plan prac poza laboratorium

Punktem odniesienia jest [przejazd 0010 opisany w §6.110](docs/project_documentation_pl.md#L8894). Priorytetem jest poprawa precyzji i skrócenie czasu całej sekwencji.

## Stan na 22.12.2026

- [x] Przeanalizować przejazd 0010 i przygotować [wykresy oraz tabelę prób](docs/img/p85gl_0010/).
- [x] Zebrać trzy pary pomiarów nadgarstka i końcowy pomiar referencyjny. Zapis lokalny w `~/Downloads/flip_auto_20261222_171907_867616/` obejmuje siedem postojów i sześć przejazdów.

## Zadania w kolejności realizacji

- [ ] **Odtwarzanie i pomiary czasu.** Zachować `0010` jako punkt odniesienia. Dodać do logu wspólny identyfikator sekwencji i próby, czasy początku i końca powrotu, Measure, ładowania PPO, pierwszej komendy, potwierdzenia oraz wycofania. Sprawdzić sumę czasów względem baga. Oddzielić czas operatora od czasu programu.
- [ ] **Kalibracja i tracking.** Na nieruchomych parach pozycji porównać reprojekcję wspólnych przycisków, TCP z Kortex i FK. Na danych z ruchu osobno ocenić opóźnienie. Porównać warianty na odłożonych parach, mierząc błąd w pikselach i rozrzut korekty XYZ. Sprawdzić, czy zachowują zmianę po B2. Nie kompensować na stałe +30 mm.
- [ ] **Jeden proces.** Ładować PPO i ObsCore raz. Zachować nowy Measure po każdej próbie. Resetować stan filtrów, historii stawów, trackera i sterowania między próbami. Na atrapie porównać pierwszą obserwację i akcję z uruchomieniem od zera, sprawdzić przerwanie i brak automatycznego wznowienia po błędzie.
- [ ] **Ponowienie przy braku postępu.** Najpierw odtworzyć B3.1 offline i policzyć moment proponowanego przerwania. Raportować fałszywe przerwania na B0–B4, zwłaszcza B3.2. Na odłożonych sesjach zweryfikować progi przed włączeniem automatu. Zachować nadrzędność ogranicznika siły i decyzji operatora.
- [ ] **Wspólna pozycja pomiarowa i startowa.** Dopiero po weryfikacji kinematyki porównać `rl_look_flip_v2` z obecną pozycją w symulacji na 100 tych samych ziarnach. Sprawdzić widoczność 5/5, margines obrazu, kolizje na powrocie i skuteczność obecnego checkpointu.
- [ ] **Jakość kontaktu.** Najpierw dodać ocenę kontaktu palców, błędu poprzecznego, osi podejścia i ruchu bocznego. Dopiero potem porównać dotrenowanie z P85GL. Robocze cele to 5/5 poniżej 120 s, następnie 90 s, bez pogorszenia jakości kontaktu. To cele projektowe, bez przypisywania ich regulaminowi zawodów.

## Pierwszy etap implementacji — 22.12.2026

### 1. Pomiar czasu pętli

- [x] GUI Loop zapisuje `logs/hw/<data>/loop_<czas>_<id>.jsonl`. Numer próby rośnie również przy Retry. CSV polityki ma przyrostek `_loop_<czas>_<id>_aNN_bT.csv`, aby ponowienie nie nadpisywało poprzedniej próby. Status ROS zawiera `sequence_id` i `attempt_id`.
- [x] GUI rejestruje przejazdy, Measure, uruchomienie i zamknięcie mostu, polecenia operatora oraz przerwania. Most dodaje budowę rdzenia, ładowanie PPO, pierwsze wywołanie wyjścia polityki, odbiór decyzji i wycofanie. Zegar monotoniczny jest wspólny dla procesów na laptopie. `wall_ns` służy do porównania z czasem zewnętrznym po sprawdzeniu rozbieżności zegarów.
- [ ] Porównać nowy log z jednoczesnym bagiem. `first_output` oznacza powrót z node.output, również przy dry run. `policy_to_key_s` łączy akcje polityki i obserwację operatora. `key_to_poll_s` mierzy czas od wysłania decyzji do odczytu przez most. Bez niezależnej chwili zatrzaśnięcia nie da się wydzielić samego czasu reakcji człowieka. `other_s` obejmuje m.in. stabilizację po dojeździe. Okno próby w tym raporcie obejmuje przygotowanie i wycofanie, inaczej niż okno sterowania z §6.110.

### 2. Porównanie pozycji nadgarstka

- [x] [Wyniki trzech par](docs/img/p85gl_0010/flip.csv). Dopasowanie tablicy z pierwszej pozycji A, projekcja do B oraz kontrola powrotu do A na wspólnych przyciskach B0, B3, B4. Dla B0 średnia zmiana obrazu to (+16,33, −82,74) px, a prognoza FK to (−1,92, −43,74) px. Po powrocie największe odchylenie położenia wspólnych przycisków wynosi 0,32 px lub mniej. To test powtarzalności, bez niezależnej prawdy odniesienia TCP. Sześć przejazdów zajmowało po 7,64–7,66 s.
- [ ] W `holds.csv` wszystkie wpisy mają `tcp_received=False`. Nie zmieniać korekcji stawów na podstawie tych zdjęć. Osobno zbadać opóźnienie na ruchomych klatkach i sprawdzić FK względem niezależnego pomiaru TCP.

### 4. Detektor stagnacji wyłącznie offline

- [x] [Odtworzenie 1172 statusów](docs/img/p85gl_0010/stagnation.csv) z eksportu przejazdu 0010. Kandydat wymaga braku poprawy najlepszego dystansu o 10 mm i cykli oddalenia oraz powrotu o co najmniej 45 mm. Okno 15 s z 3 lub 5 cyklami daje fałszywy alarm na B4. Okno 20 s i 3 cykle wskazuje tylko B3.1 po 26,16 s. Puste pole oznacza brak alarmu. Cztery potwierdzone próby były krótsze od 20 s.
- [ ] Zweryfikować progi na odłożonych sesjach przed rozważeniem integracji. Brak zmian sterowania i automatycznego Retry.

### Odtwarzanie z katalogu projektu

```bash
source /opt/ros/humble/setup.bash
/usr/bin/python3 ros2_bridge/tools/test_loop_analysis.py
python3 ros2_bridge/tools/summarize_loop.py "$TIMELINE" > /tmp/loop_times.csv
python3 ros2_bridge/tools/replay_stagnation.py ~/Downloads/P85GL_0010_wyniki.zip
~/miniconda3/envs/robosuite/bin/python ros2_bridge/tools/compare_flip.py ~/Downloads/flip_auto_20261222_171907_867616
```

`TIMELINE` wskazuje nowy plik JSONL z GUI. Historyczny bag 0010 nie zawiera tych zdarzeń.

## Eksperyment rl_start_flip, 22.12.2026

- [x] Wyznaczyć trzy pozycje i dodać opcjonalną pętlę P85GL w GUI. Wysokość oznacza odległość od podłogi do podstawy Kinovy. Operator wpisuje ją raz, profil jest wybierany z tolerancją 5 mm i obowiązuje do końca pętli. Brak pomiaru wysokości Spota na żywo. Po zmianie wysokości trzeba rozpocząć nową pętlę. Wartość 0 zachowuje dotychczasową trasę.
- [x] Porównać wstępnie P85GL na ośmiu wspólnych ziarnach 11000–11007 dla każdej wysokości. [Dane](../../logs/experiments/flip_start/validation.csv) zawierają 48 epizodów, wszystkie pary mają zgodne geometrie początkowe. Model bez dotrenowania, bez opóźnienia akcji, progi symulacji 28,5/50/80 N. Symulacja resetuje pozycję między przyciskami, nie wykonuje detekcji ani rzeczywistej trasy Kortex. Próbki wykorzystano do wyboru wariantu dla 20 cm.

| Baza | Akcja | J1…J6 [°] | Kadr i dystans, trening → nowa pozycja | Sukces 5/5, trening → nowa pozycja | Przerwania siłowe nowej pozycji |
|---|---|---|---|---|---|
| 20 cm | rl_start_flip_20 | 0, −41.07, −144, 180, −5, 270 | 63.35% → 85.04% | 5/8 → 8/8 | 0 |
| 40 cm | rl_start_flip_40 | 0, −14.43, −133.66, 180, −5, 270 | 0% → 97.51% | 8/8 → 6/8 | 2 |
| 62 cm | rl_start_flip_62 | 0, 15.6, −124.33, 180, −12.74, 270 | 0% → 99.43% | 3/8 → 4/8 | 4 |

Kadr i dystans to projekcja 10 000 losowych układów na wysokość. Kryterium obejmuje pięć tarcz z zapasem 2 px przy projekcji nominalnej i przesuniętej o (+18, −38) px oraz odległość do 55 cm. To osobny test od sukcesu polityki. [Próba detektora](../../logs/experiments/flip_start/views.csv) obejmuje 30 syntetycznych zdjęć, w tym 12 układów odtworzonych z pomiarów przy niskiej bazie, każdy w dwóch wariantach. Wszystkie dały 5 dopasowań. Minimalny zapas 2,41 px. Przy zadanym przesunięciu błąd położenia dochodził do 37,3 mm. Przeniesienie błędu starej pozycji na nowe jest hipotetyczne. Z 12 oryginalnych estymat z rl_look dwie były poza zakresem odległości dla 20 cm.

- [x] Powtórzyć test na 100 nowych ziarnach na wysokość. Wyniki poniżej.
- [ ] Osobno ocenić kontakt nadgarstka i trafienie końcówką. Wstępny test interpolacji stawów po modelowanym wycofaniu na dwóch ziarnach na profil nie wykazał kolizji. Nie obejmował kontaktów podczas wycofania ani trajektorii kontrolera.
- [ ] Po poprawie wyników symulacji sprawdzić w labie profil 20 cm. Zweryfikować dojście, limity, widok wszystkich tarcz, pozycję TCP względem niezależnego pomiaru, powroty po wycofaniu i zapisaną akcję Kortex. Profile 40 i 62 cm wymagają dalszych prób w symulacji. GUI nie tworzy akcji na robocie.
- [ ] Po weryfikacji ustawić ramię w zapisanej pozycji i uruchomić Loop. Pierwszy pomiar odbywa się w miejscu. Po każdej próbie przed następną następuje wycofanie 10 cm, jeden powrót do profilu i nowy Measure (20 zaakceptowanych klatek z 5/5). Zmierzyć rzeczywistą zmianę czasu. Przy 6 próbach znika 11 przejść po ok. 7,64 s, ale zmieniają się też trasy powrotne i czas pracy polityki.

Uruchomienie poza labem z katalogu repozytorium w środowisku robosuite

```bash
export PYTHONPATH=.:ros2_bridge OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python ros2_bridge/tools/search_flip.py
python ros2_bridge/tools/check_flip_views.py ~/Downloads/flip_auto_20261222_171907_867616/*rl_look_raw* logs/hw/*22/*16*raw* > /tmp/flip_views.csv
python training/eval_flip_starts.py ../../logs/experiments/flip_start/poses.json --first 12000 --n 100 --check-paths > logs/experiments/flip_start/validation_100.jsonl
```

W profilu eksperymentalnym powrót jest blokowany po błędzie mostu lub gdy FK po wycofaniu wskazuje mniej niż 80% zadanego dystansu wzdłuż normalnej tablicy. To wstępny próg do sprawdzenia na sprzęcie, sam pomiar przemieszczenia nie potwierdza wolnej trasy.

## Dotrenowanie P85GL po analizie 0010

- [x] Sprawdzić warunek sukcesu. P85GL wymaga ugięcia 5,9 mm i kontaktu przynajmniej jednej geometrii palca z tarczą w chwili aktywacji. Ma karę za kolizje i ciągłą nagrodę za ustawienie osi. Brak wymogu dominującego nacisku końcówki palców. Film B4.1 pozostawia miejsce kontaktu niepewne.
- [ ] **Pomiar bazowy bez zmiany nagrody.** W podkrokach MuJoCo od pierwszego kontaktu do aktywacji zebrać siły kontaktowe w układzie tablicy, rozdzielając końcówki palców, pozostałą część chwytaka i ramię. Sprawdzić mapowanie geometrii. Jeśli model nie odróżnia części palca, raportować kontakt palca i punkt styku. Dla każdej próby zapisać udział palców w impulsie wzdłuż osi przycisku, jednoczesne oparcie o obudowę, błąd środka w płaszczyźnie tarczy, kąt, drogę boczną pod obciążeniem, szczyt siły i liczbę ponownych podejść. Uwzględnić nieudane próby.
- [ ] **B1 i B4.** B1.1 wykorzystać jako odniesienie płynności. Porównać P85GL z dotrenowaniem premiującym centralny nacisk palcami oraz ograniczającym ślizganie i obciążenie nadgarstka. Wagi dobierać z rozkładów pomiaru bazowego. Sam limit ocierania nie poprawił wcześniejszych wyników (§6.108). Nie zwiększać limitu siły.
- [ ] **B3.** W osobnym eksperymencie mierzyć czas bez poprawy dystansu lub ugięcia i liczbę odejść od celu. Sprawdzić koszt powtarzanych nieskutecznych podejść, zwłaszcza dla dolnych przycisków. Oddzielić efekt treningu od wcześniejszego Retry w moście. B3.1 trwała 84,1 s, po ponowieniu pomiaru pozycja B0 różniła się o około 3 mm.
- [ ] **B2 i zmiany pozycji.** Zachować pomiar po każdej próbie. Porównać trening z dotychczasowym przesunięciem do 15 mm na reset i wariantem losującym większe przesunięcia na podstawie zweryfikowanych sesji. Po B2 dwa pomiary sugerowały zmianę Y o około 4 cm. Oddzielić ruch robota od błędu estymacji, nie uczyć stałej kompensacji Z.
- [ ] **Start i ocena.** Porównać kolejno obecny checkpoint, dotrenowanie wyłącznie na startach dobranych do wysokości, następnie warianty z pojedynczymi zmianami nagrody. Zachować identyczny budżet kroków, warunki pętli i odłożone ziarna dla porównywanych wariantów. Raportować 5/5, 5/5 z czystym kontaktem, wyniki B0–B4, medianę i 90. percentyl czasu, Retry, przerwania siłowe i kontakty ze Spotem. Wybrać wariant po ocenie jakości i skuteczności na każdej wysokości. Rzeczywisty czas sekwencji potwierdzić w labie.

## Pełna walidacja na PC — 600 epizodów

[Podsumowanie](../../logs/experiments/flip_start/summary_100.csv) i [wyniki epizodów](../../logs/experiments/flip_start/validation_100.csv). P85GL, 12 procesów, ziarna 12000–12099, 300 par o zgodnej początkowej geometrii. Wartości w kolejności start treningowy → proponowany profil.

| Baza | Sukces 5/5 na 100 | Epizody z force_trip | Kontakt ze Spotem | Mediana kroków udanych sekwencji | Powroty z naruszeniem limitu stawu |
|---|---|---|---|---|---|
| 20 cm | 96 → 86 | 3 → 14 | 0 → 0 | 263,5 → 300,5 | 5/407 → 1/388 |
| 40 cm | 87 → 81 | 13 → 19 | 0 → 0 | 248 → 231 | 0/374 → 0/372 |
| 62 cm | 70 → 78 | 31 → 23 | 0 → 2 | 300,5 → 256,5 | 3/335 → 1/355 |

Wyniki zastępują pilotaż przy wyborze profilu. Force_trip i sukces mogą wystąpić w tym samym epizodzie. Uproszczone powroty po wycofaniu sprawdzano niezależnie od sukcesu. Przy 20 cm nowy start poprawił 3 pary i pogorszył 13. Przy 40 cm odpowiednio 10 i 16, przy 62 cm 19 i 11. Testy McNemara w CSV są dwustronne, bez korekty na trzy porównania. Dane nie mierzą jakości nacisku ani czasu przejazdu w labie.

- [ ] Pozostawić standardową pętlę jako domyślną. Dla 20 cm przed dotrenowaniem porównać wariant pośredni bliższy pozycji treningowej i z większą rezerwą J3. Dla 40 cm zbadać przekroczenia siły. Dla 62 cm odtworzyć oba kontakty ze Spotem i sprawdzić limity powrotu. Następnie ocenić jakość kontaktu i dotrenowanie według planu powyżej na nowych ziarnach.

## Przygotowane treningi A–D

Punkt startowy to `models/arm_p85gl.zip` po 186 635 328 krokach. Osobna kopia robocza na PC w `/home/michal/flip_abcd.wE4Xer`. Trening bazuje na istniejącym trenerze i nowej klasie środowiska `training/flip_env.py`. Konfiguracja etapów jest w `training/configs/flip_abcd.yaml`. Każdy etap dziedziczy poprzednie zmiany i wczytuje finalny model poprzednika. Docelowe budżety zaokrąglają się w górę do pełnej partii PPO (16 384 kroki). Liczba epizodów zależy od długości sekwencji i przerwań.

| Etap | Dodatkowe kroki | LR | Nowe zadanie |
|---|---:|---:|---|
| A | 6 mln | 0,00003 | Równomierny wybór jednej z 3 wysokości z odchyleniem do 5 mm. W 80% epizodów odpowiedni profil, w 20% oryginalny start. |
| B | 16 mln | 0,00002 | Przy aktywacji koszt małego udziału palców w impulsie osiowym, odległości środka nacisku od osi tarczy i kąta. Podczas podejścia koszt oparcia pozostałych części chwytaka lub ramienia i ruchu bocznego pod obciążeniem. |
| C | 12 mln | 0,000015 | Koszt odejścia o ponad 45 mm od najlepszego dystansu i ponad 40 kroków bez poprawy o 5 mm. Reset przy każdej próbie. |
| D | 16 mln | 0,00001 | W 25% epizodów przesunięcie przy powrocie do 40 mm z zachowaniem limitu skumulowanego 50 mm oraz błąd percepcji do 35 mm na współrzędną. |

Wszystkie etapy zachowują bramkę kontaktu palca i używają ustawień siły z walidacji 28,5/50/80 N. Wagi i progi są propozycją do oceny. D to test odporności. Nie estymuje fizycznego rozkładu błędów kamery. Miara ruchu bocznego opiera się na przemieszczeniu punktu chwytaka względem tarczy przy nacisku osiowym ≥5 N. Palce są określone przez grupy geometrii robosuite. Kontakt końcówką palca nie jest wydzielony. Chwilowe wsparcie pozostałych geometrii ≥5 N jest liczone osobno. Kąt i maksymalną siłę osiową należy odróżniać od filtrowanej siły zabezpieczenia. Brak ręcznie ustalonego progu „czystego sukcesu”.

### Uruchamianie w katalogu treningu na PC

```bash
bash training/run_flip.sh smoke
bash training/validate_flip.sh base
bash training/run_flip.sh A
bash training/validate_flip.sh A
bash training/run_flip.sh status
```

Analogicznie dla B, C i D. Dodatkowy wariant oceny to `DELAY=1 bash training/validate_flip.sh D stress`, porównywany z bazą przy tych samych ustawieniach. Domyślna walidacja to ziarna 13000–13099, sześć zestawów pozycji i 8 procesów. Na porównanie końcowe odłożyć kolejne ziarna przez FIRST. Utrzymać tę samą maszynę, bo ten sam seed na PC i laptopie dawał różne przebiegi.

Polecenie `bash training/run_flip.sh all` kolejno wykona cały trening bez oceny między etapami. Do eksperymentów preferowane są osobne uruchomienia z oceną po każdym etapie. Ponowne wywołanie wznawia pracę z najnowszego czytelnego checkpointu przed celem. Docelowe modele są w `logs/flip_abcd/train/<etap>/ppo_board_final.zip`, logi prób w `episodes_*.jsonl` (rangi od 99 to ewaluacja), raporty JSONL i CSV w `logs/flip_abcd/results`. Smoke zapisuje osobne modele, po 64 kroki na etap z horyzontem 32. To test przepływu danych i zapisu. Nie ocenia skuteczności polityki. Do oddzielnej serii ustawić FLIP_ROOT. Domyślne NENV=8.

- [x] Krótkie testy treningu A–D i przekazania checkpointów na laptopie i PC. Trzy lokalne testy regresji harmonogramu i nagród. Dla ziarna 12000 włączenie metryk nie zmieniło liczby kroków i wyniku sześciu przebiegów na tej samej maszynie.
- [ ] Ocena jakości bazowego P85GL na 100 ziarnach na profil. Zbadać skalę kosztów przed długim B, szczególnie promień nacisku bliski granicy tarczy.
- [ ] Właściwe dotrenowanie A, walidacja, decyzja o B, następnie C i D. Odrzucić regresje kontaktów ze Spotem i przekroczeń siły. Testy sprzętowe dopiero po niezależnej weryfikacji.

## Atrapa pełnej pętli, 23.12.2026

- [x] [Porównanie sześciu przebiegów, logi i wykresy](../../logs/experiments/dummy_loop/README.md). Oryginalny P85GL, baza 20 cm, nieruchoma tablica, syntetyczny obraz i dynamika kontaktu MuJoCo. Sterowanie z procesu Loop, kolejność i potwierdzanie przez skrypt na podstawie skoku tarczy. Jeden ObsCore i jedno PPO na sekwencję. Świeże Measure i nowy stan sterowania przy każdym starcie. Tryb eksperymentalny w GUI domyślnie wyłączony.
- [x] W Measure i trackerze współdzielonego procesu przesunąć punkty już zatrzaśniętych przycisków o skok z modelu wzdłuż ich osi. Na tych samych obrazach z atrapy błąd B4 zmalał z 11,67 do 0,51 mm. Sprawdzić tę hipotezę na realnej tablicy, zwłaszcza gdy operator omyłkowo potwierdzi przycisk.
- [x] Wycofanie sprawdzać po wyzerowaniu komendy i otrzymaniu świeżego odczytu stawów. Próg 80 mm dla zadanych 100 mm pozostał bez zmian. Wykryto niepełne wycofania po B3 i B4 oraz szczyt 156,7 N w jednym z wcześniejszych przebiegów. Nie zwiększać limitu siły.
- [x] Po korekcie oba przebiegi pojedynczej pozycji zakończyły się 5/5 bez ponowień, z potwierdzeniem wszystkich wycofań. Czas 100,12 i 146,39 s. Klasyczna trasa po korekcie zatrzymana po B0 (79,95 mm, brak potwierdzenia zatrzymania). Nie ma podstaw do oceny pełnej oszczędności czasu wobec klasycznej trasy.
- [ ] Zbadać rozrzut czasu B0/B3/B4 i kontakt poza palcami w B2. Reguła stagnacji 20 s/3 cykle zgłosiła przedwczesny alarm B0 po 24,26 s. Pozostawić ją offline. Przed sprzętem sprawdzić niezależnie FK, skok zatrzaśnięcia, zachowanie wycofania oraz rzeczywiste trasy Kortex.
