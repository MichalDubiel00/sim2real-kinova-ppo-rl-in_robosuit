# P85GL jako kontrola i próba zaliczania kontaktu palcami

**Aktualizacja z 19:00 CET.** Po osobnej kontroli sztywnego narzędzia uruchomiono [trening F od E2](FLIP_F_start_20261228.md). Wyniki poniżej poprzedzają ten bieg.

28 grudnia 2026. Wyłącznie symulacja i lokalna atrapa ROS 2. P85GL pozostaje punktem odniesienia dla laboratorium. Brak podstaw do wyboru E1 lub E2 na sprzęt. [Skrót etapu E](FLIP_E_skrot_20261228.md) uwzględnia już tę kontrolę. [Późniejsze pomiary chwytaka](FLIP_grip_20261228.md) zmieniają plan F.

## Główny wynik z 2250 epizodów

Wszystkie modele zachowują wysoką skuteczność zadaniową. Przy kolejności losowej wyniki mieszczą się między 87,7% a 89,7%, przy stałej między 88,7% a 96,0%. Podobne odsetki nie dowodzą równoważności statystycznej.

Jakość kontaktu mierzymy wśród prób ze świeżym zatrzaśnięciem i zaliczeniem przez środowisko. Próg roboczy to promień ≤10 mm oraz ponad 50% impulsu osiowego od końcówki i opuszki łącznie. Oba wskaźniki obejmują kontakt do chwili pierwszego zatrzaśnięcia. W każdym podkroku środowisko najpierw sumuje momenty nacisku, więc dwa symetryczne kontakty mogą dać wycentrowany wypadkowy nacisk. Promień nie jest odległością punktu FK chwytaka od przycisku. Kąt pozostaje metryką pomocniczą.

| Model | Losowo 5/5 | Stałe 5/5 | Środek i palce losowo | Środek i palce stałe | W tym B3 stałe |
|---|---:|---:|---:|---:|---:|
| C | 269/300 | 137/150 | 86/1400 | 41/726 | 0/144 |
| D | 265/300 | 141/150 | 76/1372 | 43/725 | 0/142 |
| E0 | 263/300 | 133/150 | 82/1375 | 39/719 | 1/141 |
| E1 | 266/300 | 140/150 | 82/1381 | 49/724 | 2/143 |
| E2 | 268/300 | 144/150 | 119/1405 | 51/738 | 0/146 |

W całym zbiorze 668/10 565 wciśnięć spełnia oba warunki, w tym 8/2087 na B3. Żaden epizod nie spełnia ich na wszystkich pięciu przyciskach. Przy stałej kolejności E2 na B3 ma 2/146 trafień do 10 mm i 9/146 kontaktów z przewagą końcówki i opuszki. Te dwie grupy są rozłączne. Na pozostałych przyciskach są lokalne zyski, zwłaszcza w E2 przy kolejności losowej. [Wyniki przy 10, 15 i 20 mm](img/flip_ef/contacts.csv).

## Przebieg uczenia w TensorBoard

![Skuteczność i nagroda E0, E1 i E2 na tle ocen okresowych](img/flip_ef/tb_e.png)

Turkusowe krzywe przedstawiają zapisy z treningu i średnią kroczącą z 20 wpisów. Każdy punkt pomarańczowy obejmuje 20 epizodów oceny co 200 tys. kroków. E0 i E1 startują od C. E2 kontynuuje E1. Oś pozioma liczy kroki od początku danego etapu.

| Etap | Dodane kroki | Zapisy treningowe | Średnia z ocen okresowych | Ostatni zapis skuteczności treningowej | Ostatnia średnia nagroda treningowa |
|---|---:|---:|---:|---:|---:|
| E0 | 4 014 080 | 245 | 91,75% (20 ocen) | 92% | 0,722 |
| E1 | 4 014 080 | 245 | 92,25% (20 ocen) | 98% | 0,708 |
| E2 | 6 012 928 | 367 | 92,33% (30 ocen) | 94% | 0,563 |
| F10 | 16 384 | 1 | brak ocen | 0% | −0,037 |

Skuteczność w ocenach okresowych pozostała zbliżona. Nagrody zmieniały się wraz z karami za kontakt i kąt. O wyborze modelu powinny decydować także pomiary kontaktu na wspólnych scenach. F10 ma jeden zapis sprzed oceny nowego checkpointu, więc nie da się z niego wyznaczyć trendu.

[Przebieg A–D](img/flip_ef/tb_abcd.pdf) · [Przebieg E0–E2](img/flip_ef/tb_e.pdf) · [Skalary TensorBoard](img/flip_ef/tensorboard.csv)

## Kontakt w podziale na przyciski

![Odsetki wciśnięć z przewagą końcówki i opuszki oraz dodatkowym warunkiem odchyłki do 10 mm](img/flip_ef/contact_fixed.png)

Na B3 nawet przy samej przewadze końcówki i opuszki najlepszy wynik w stałej kolejności wyniósł 18/141 (E0). Po dodaniu kryterium centrowania najwyższy wynik to 2/143 (E1). Panele mają różne skale kolorów. [PDF](img/flip_ef/contact_fixed.pdf) · [Dane](img/flip_ef/contacts.csv)

## P85GL z tym samym mostem co C–E

Checkpoint `models/arm_p85gl.zip`, SHA-256 `19de9d0bc889729fa6cd157207580de3dbb74458c44e57f3e90f8411cc26680b`. Na PC uruchomiono ten sam skrypt co dla E, z listą modeli ograniczoną do P85GL. Użyto profili rl_start_flip, ścieżki single, ponowienia, pomiaru przed każdą próbą i fizycznego zatrzasku. Ograniczanie nacisku zaczyna się przy 28,5 N, górny próg wynosi 50 N, a odcięcie 80 N. Do potwierdzenia potrzeba świeżych danych, zatrzymania poniżej 0,04 rad/s i co najmniej 80 mm z zadanych 100 mm. Odczyty siły dotyczą symulatora.

| Wysokość | B0 z wycofaniem | Zatrzaski w dwóch biegach | Potwierdzone wycofania | Przerwanie kolejno | Szczyty N |
|---|---:|---:|---:|---|---|
| 20 cm | 2/2 | 5 i 2 | 4 i 1 | B4 ruch po stopie, B1 siła | 78,39 i 133,72 |
| 40 cm | 2/2 | 2 i 2 | 1 i 1 | B1 siła przy wycofaniu w obu | 161,73 i 144,33 |
| 62 cm | 1/2 | 1 i 1 | 1 i 0 | B1 siła, B0 siła | 121,23 i 132,62 |

P85GL uzyskał 0/2 pełnych sekwencji na każdej wysokości. Na 62 cm raz przeszedł B0, podczas gdy C, D, E0, E1 i E2 miały po 0/2. Na 40 cm B0 przeszedł dwa razy, E1 raz, E2 ani razu. Ta próba ujawnia problem wspólny dla kilku polityk. Nie rozstrzyga udziału trajektorii, modelu napędu i mostu. Wynik sprzętowy z 22 grudnia pochodzi z innych warunków.

W [30 przebiegach C–E](../logs/experiments/flip_p85gl_20261228/previous.csv) siedem z ośmiu wycofań bez potwierdzenia i bez alarmu siły nie spełniło kryterium zatrzymania. Jeden przypadek zakończył się spokojnie po 73,44 mm. Dwa wycofania D przekroczyły 100 mm, ale ramię nadal się poruszało. E2 na 40 cm zmienił odczyt z +4,89 na −46,60 mm. Zarejestrowany etap przerwania nie przesądza o przyczynie. Plik plant.csv ma próbki co 24 ms, a czas zdarzeń mostu pochodzi z zegara monotonicznego. Nie utożsamiamy momentu maksimum siły z chwilą zgłoszenia błędu.

## Wariant mostu do testów

[Eksperymentalna poprawka](../experiments/flip_20261228/02_retreat.patch) ma dwie części. Tylko przy jednoczesnym `mock`, `persistent` i `operator_topic` obsługa poprawnej decyzji wysyła od razu zero i pomija kolejną komendę ruchu. We wszystkich trybach kopii testowej odczyt kolejki operatora następuje przed wysłaniem ruchu. Zero kasuje pod blokadą bufor `_cmd`, aby obsługa siły nie mogła ponowić komendy z ostatnich 200 ms. Wycofanie korzysta z zegara monotonicznego, skraca ostatnie oczekiwanie do pozostałego czasu, przerywa przy błędzie lub braku danych o stawach bądź ich wieku ponad 300 ms i wysyła zero w `finally`. Progi siły pozostały bez zmian.

Wyłączenie całkowania przez `--locked-pd` dotyczy tylko regulatora atrapy. Bag 0010 nie dostarcza dowodu ponowienia anulowanej komendy przez most. Brak uzasadnienia do przeniesienia poprawki na ramię przed labem.

| Wysokość | Wycofania przed zmianą | Po zmianie | Ostatni cel po zmianie |
|---|---|---|---|
| 20 cm | 4 i 1 | 4 i 1 | B4 i B1 |
| 40 cm | 1 i 1 | 3 i 3 | B3 i B3 |
| 62 cm | 1 i 0 | 3 i 1 | B3 i B1 |

Wynik końcowy obu serii to 0/6. Liczba wycofań wzrosła z 8 do 15 przy odpowiednio 13 i 21 zatrzaskach. Liczba osiągniętych przycisków też się zmieniła. To obserwacja z dwóch małych serii. Cztery przerwania po zmianie wynikały z siły, dwa z braku zatrzymania. [Przed zmianą](../logs/experiments/flip_p85gl_20261228/baseline.csv) i [po zmianie](../logs/experiments/flip_p85gl_20261228/bridge.csv).

## Regulator atrapy

W odrębnym teście bez PPO i bez komunikacji ROS wykorzystano sześć pozycji stawów z logów D, E2 i E0. Dla każdej pozycji porównano dwa czasy syntetycznego docisku przy identycznym stanie początkowym i dwóch nastawach regulatora. To próba obciążeniowa symulowanego napędu, nie odtworzenie całych trajektorii ani procedura laboratoryjna.

Po dłuższym docisku ruch w ciągu 0,65 s od zadania zera wynosił od 4,26 do 78,93 mm. Z wyłączonym członem całkującym, przy zachowaniu blokady palców w solverze, wynosił od 0,17 do 0,27 mm. Dla pozycji E0 na 62 cm odczyt wycofania zmienił się z −12,83 na +97,19 mm. Efekt dotyczy modelu napędu. Nie dowodzi zgodności z fizycznym ramieniem. [24 próby w parach](../logs/experiments/flip_p85gl_20261228/laptop/probe.csv).

W [pełnej pętli z poprawką mostu i opcją `--locked-pd`](../logs/experiments/flip_p85gl_20261228/pd.csv) wykonano po jednej próbie P85GL na wysokość. Wszystkie 10 rozpoczętych wycofań zostało potwierdzonych, od 90,30 do 107,52 mm. Wszystkie trzy biegi przerwał limit siły. Na 20 cm nastąpiło to na B4 przed zatrzaskiem, na 40 cm po zatrzaśnięciu B3, na 62 cm przed zatrzaśnięciem B3. Szczyty symulatora wyniosły odpowiednio 105,25, 130,12 i 194,39 N. Wyłączenie całkowania wpływa też na sam kontakt. Ten wariant pozostaje opcją diagnostyczną. Następną analizę warto skoncentrować na podejściu do B3 i B4 oraz opóźnieniu od kontaktu do reakcji na siłę.

## Pilot F10

Na laptopie uruchomiono jeden zbiór 16 384 kroków PPO od C, przy czterech środowiskach i początkowym współczynniku uczenia 0,000015. Pierwsze fizyczne zatrzaśnięcie z naciskiem poza progiem kończy epizod bez premii za wciśnięcie. Późniejsze dotknięcie zatrzaśniętego przycisku nie może poprawić wyniku. Wyłączono składniki nagrody za kąt i nie ma ograniczenia kąta. Pozostały wcześniejsze koszty C, w tym za podparcie i ekscentryczny nacisk.

W 334 zakończonych epizodach zapisano 350 prób. Spośród 343 świeżych zatrzaśnięć bramka zaakceptowała 15 i odrzuciła 328. Zaakceptowane B0–B4 to kolejno 7, 2, 4, 0 i 2. Pozostałe 7 prób nie miało świeżego zatrzaśnięcia. Sprawdzono każdą zapisaną decyzję względem zadanego warunku i integralność checkpointu. Logi epizodów nie obejmują końcówek niezakończonych epizodów. Po zebraniu danych optymalizator zakończył aktualizację wcześniej z powodu KL. [Checkpoint F10](../logs/experiments/flip_p85gl_20261228/laptop/pilot/train/F10/ppo_board_final.zip) i [log PPO](../logs/experiments/flip_p85gl_20261228/laptop/pilot.log) dokumentują próbę techniczną. Nie wykonano walidacji skuteczności nowego checkpointu.

**Aktualizacja po pomiarach.** Wstrzymano propozycję wspólnej bramki 20 → 15 → 10 mm z wymogiem palców od początku. Najpierw trzeba zweryfikować scenę i ponownie oszacować częstość akceptacji. [Rozkład progów z 2250 epizodów i plan oceny F](FLIP_grip_20261228.md).

## Odtworzenie i ograniczenia

Wykresy można odtworzyć z dołączonych CSV w katalogu głównym repozytorium poleceniem `python training/plots/plot_flip_tensorboard.py`. Opcja `--events` odświeża eksport z plików `events.out.tfevents.*` i lokalnego zestawienia kontaktów. Logi A–D pochodzą z `logs/experiments/flip_abcd_20261226/pc/train` w commicie `416fef9`, logi E z `logs/experiments/flip_e_20261228/tensorboard`, a F10 z `logs/experiments/flip_p85gl_20261228/laptop/pilot/train`. Z A wykorzystano ukończone uruchomienie. [Skrypt generujący rysunki](../training/plots/plot_flip_tensorboard.py).

[Skrypt przygotowujący](../experiments/flip_20261228/prepare.sh) tworzy nowy katalog tymczasowy z lokalnego commitu `416fef9`, dodaje kod etapu E z PC, poprawkę mostu i bramkę F. Weryfikuje sumy modeli. Bieżące pliki mostu w `main` pozostają bez zmian. Katalog zwrócony przez skrypt jest roboczy. Do ponownego trenowania trzeba podać osobny katalog wynikowy. W środowisku robosuite z katalogu głównego repozytorium można wykonać poniższe polecenia.

```bash
repo="$PWD"
work=$(bash experiments/flip_20261228/prepare.sh)
cd "$work"
python -m training.test_flip_f
python -m training.flip_f F10 --envs 4 --root "$work/logs/flip_f"
python training/audit_flip_contact.py "$repo/logs/experiments/flip_e_20261228/results" "$work/contacts.csv"
```

Na PC sprawdzenie E odtworzyło 205 kroków w scenie testowej i prawidłowo wykluczyło stare zatrzaśnięcie w scenie 13083. Na laptopie ta sama kontrola zatrzymuje się na 312 krokach, także na kodzie sprzed dodania F. Wyniki porównawcze 2250 epizodów oraz trzy serie P85GL pochodzą z PC. Rozbieżność między maszynami pozostaje niewyjaśniona.

Na laptopie dodatkowe dwie próby diagnostyczne E2 na 40 cm z rejestracją stanu regulatora zakończyły się odpowiednio limitem siły na B4 ze szczytem 236,06 N oraz brakiem zatrzymania na B0. Dwie wcześniejsze próby E2 bez całkowania, przed zmianą mostu, przerwano z powodu siły i zbyt krótkiego wycofania. Te próby wykonano osobno od zestawienia P85GL. [Dane z laptopa](../logs/experiments/flip_p85gl_20261228/laptop/) i [testy na PC](../logs/experiments/flip_p85gl_20261228/pc_tests/).

Kopie testowe na PC znajdują się w `~/source/flip-retreat-check-20261228`, `~/source/flip-pd-check-20261228` i `~/source/flip-f-pilot-20261228`. Oryginalny test P85GL znajduje się w `~/source/flip-abcd-20261226/logs/flip_p85gl_20261228`. Żaden z wariantów nie został wdrożony na sprzęt.
