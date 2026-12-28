# FLIP F · zamknięty chwytak w treningu sim2real

**Start 28.12.2026 o 19:00:30 CET na PC.** Polityka startowa to [E2](../models/arm_p85gl_flip_E2.zip) po 230 691 904 krokach PPO. Budżet F wynosi dodatkowe 6 mln kroków. W chwili rozpoczęcia biegu nie ma jeszcze wyniku F. Poniższe wyniki dotyczą kontroli wykonanej przed uczeniem.

## Co zmienił bag 0010

Telemetria potwierdziła jeden odczyt napędu przez cały przejazd, 0,7895196676254272 rad. Zależne kanały stawów nie mierzą niezależnie ugięcia palców. [Analiza baga i próby z blokadą](FLIP_grip_20261228.md) ujawniły, że wymuszanie sześciu kątów po każdym kroku narusza zakresy cięgien. W takim teście solver nadal oblicza reakcje wewnętrzne, które mogą zaburzyć ruch całego ramienia.

W F przyjęto uproszczenie właściwe dla zadania bez otwierania chwytaka. [Kod narzędzia](../training/flip_tool.py) obraca lokalne układy sześciu członów według symetrycznej mimiki przy zmierzonym kącie. Model kompiluje je jako sztywno połączone z nadgarstkiem, zachowując położenie brył i bezwładności w układach członów. Cięgna usunięto z tego wariantu. Części narzędzia nie generują między sobą reakcji kontaktowych. Kontakt z otoczeniem pozostaje aktywny. Nie korygujemy położeń po krokach solvera.

Środki brył końcówek leżą ±4,528 mm od osi, a ich położenie wzdłuż osi wynosi −0,699 mm względem punktu chwytu. Przy tym kącie oryginalne bryły opuszek pozostawiały szczelinę 2,055 mm. Wewnętrzną powierzchnię każdej opuszki rozszerzono o 1,028 mm do osi, zakładając styk po zamknięciu. **Styk opuszek, mimika i sztywność całego narzędzia są założeniami modelu.** Bag mierzy pozycję napędu. Potwierdzenie pod obciążeniem wymaga niezależnego pomiaru końcówek.

Dla zgodności z robosuite zachowano sześć odizolowanych kanałów bez geometrii kontaktowej i z zerowym wzmocnieniem napędów. Nie oddziałują mechanicznie na ramię. Wejście PPO ma nadal 120 liczb, wyjście siedem. Obserwacja chwytaka pozostaje stałym blokiem używanym przez E2 i most. Siódma akcja nie otwiera narzędzia. Konfiguracje A–E i most sprzętowy zachowują dotychczasowe działanie.

## Wybór parametrów kontaktu przed treningiem

Na PC sprawdzono 96 epizodów. P85GL oraz E2 otrzymały te same 24 sceny w każdym z dwóch wariantów. Było to po osiem ziaren 19000–19007 na wysokość 20, 40 i 62 cm, kolejność B0–B4, zerowe opóźnienie akcji, horyzont 2000 kroków. Zmieniono drugi parametr `solref` z 0,25 na 1,0 w bryłach palców z jawnym ustawieniem tego parametru. Pierwszy parametr pozostał równy 0,01 s. Zmiana wpływa na odpowiedź kontaktu w MuJoCo, w tym efektywną sztywność. Nie wyznacza fizycznego współczynnika tłumienia 2F-85.

| Model | Tłumienie | Pełne 5/5 | Przerwania siłowe | Mediana szczytu [N] | Maksimum [N] | Precyzyjne / świeże | Precyzyjne B3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| P85GL | 0,25 | 11/24 | 12 | 79,00 | 287,60 | 3/78 | 0/11 |
| P85GL | 1,00 | 17/24 | 6 | 55,66 | 142,43 | 5/101 | 1/18 |
| E2 | 0,25 | 22/24 | 2 | 31,85 | 103,69 | 9/114 | 0/22 |
| E2 | 1,00 | 24/24 | 0 | 32,62 | 72,55 | 6/120 | 0/24 |

![Pary szczytów siły przy dwóch ustawieniach kontaktu](img/flip_ef/f_contact.png)

*Rysunek do rozdziału sim2real.* Każdy odcinek łączy tę samą scenę przy dwóch ustawieniach. Panele mają różne skale. Linia przerywana oznacza 80 N. [PDF](img/flip_ef/f_contact.pdf) · [Dane par](img/flip_ef/f_contact_pairs.csv) · [Podział na wysokości](img/flip_ef/f_contact.csv) · [Skrypt](../training/plots/plot_flip_f_controls.py)

Do treningu wybrano 1,0 ze względu na mniej przerwań siłowych i więcej ukończonych sekwencji dla obu modeli. Na P85GL nadal wystąpiło sześć przerwań, z czego trzy na 20 cm. Maksimum 142,43 N przekracza zakres z baga. Symulator sumuje siły kontaktu i filtruje je ze stałą czasową 20 ms. Bag dokumentuje normę surowego sygnału narzędzia. Ta próba kwalifikuje scenę do eksperymentu PPO. Równoważność ze sprzętem pozostaje otwarta.

**Skuteczność i precyzja rozchodzą się.** E2 przy 1,0 ukończył 24/24, lecz tylko 6/120 wciśnięć miało promień ≤10 mm oraz ponad połowę impulsu osiowego z końcówki i opuszki. Przy 0,25 było to 9/114. Na B3 nie było precyzyjnego wciśnięcia w obu wariantach. Próba była mała i służyła wyborowi parametrów. Nie zastępuje walidacji końcowej.

## Trening i kryteria oceny

W wybranej scenie E2 mieścił się w promieniu 20, 15 i 10 mm odpowiednio 45, 14 i 6 razy na 120. Pierwsze 37,5% mieści się w założonym przedziale 30–50%. Zastosowano płynną premię przy świeżym, zaliczonym zatrzaśnięciu. Pudło względem środka nie kończy epizodu. Pozostawiono zwykłe zaliczenie palcem, nagrodę za zadanie, koszty C za niepożądany kontakt i stagnację oraz progi siły 28,5 / 50 / 80 N. Wyłączono składniki nagrody za kąt.

| Dodane kroki PPO | Promień połowy premii | Maks. premia za środek | Waga udziału końcówki i opuszki |
|---|---:|---:|---:|
| 0–2 mln | 20 mm | 6 | 0 |
| 2–4 mln | 15 mm | 6 | 3 |
| 4–6 mln | 10 mm | 6 | 6 |

W jednostkach przed normalizacją premia wynosi `6 × clip(0,5 + (R − r) / 10, 0, 1) + w × udział`, gdzie R i r są w mm. Poniżej R − 5 mm przyznawana jest pełna premia za środek, powyżej R + 5 mm zanika. Nie ma dodatkowej bramki 10 mm. Przejścia zależą od liczby kroków od E2. [Konfiguracja](../training/configs/flip_f.yaml) · [Ocena okresowa i harmonogram](../training/flip_f.py)

- PPO ma osiem środowisk po 2048 kroków, współczynnik uczenia 0,00001 i checkpoint co 100 tys. kroków. Cel wynosi 236 691 904 kroków łącznie. Ostatnia pełna partia PPO może przekroczyć cel.
- Co 200 tys. kroków polityka przechodzi 60 prób B0–B4 bez dodatkowej premii, po 20 ziaren 20000–20019 na wysokość. Dwie kolejne oceny poniżej 45/60 zatrzymują bieg i zapisują `stopped.zip` oraz znacznik `STOPPED`.
- Po pełnym biegu skrypt oceni P85GL, E2 i F na tych samych 150 scenach na model, ziarna 17000–17049 dla każdej wysokości. Ocena obejmie skuteczność ≥128/150, udział precyzyjnych trafień ≥102/738, poprawę względem E2 w nowej scenie ogółem i na B3 oraz brak wzrostu liczby przerwań siłowych. Ziarna są historyczne, więc do niezależnego potwierdzenia potrzeba nowych scen. [Obliczanie wyniku](../training/report_flip_f.py)

## Stan i odtworzenie

Na PC katalog `~/source/flip-f-closed-20261228`, sesja `flip`, okna `stage-F` i `F-log`. Logi pozostają poza Git. Pliki `logs/flip_f/status.txt`, `train/F.log`, `train/F/control.jsonl` i `train/F/tb` opisują postęp. Skrypt nie uruchamia ROS ani ramienia. Krótki test techniczny 64 kroków zapisał model i wykonał ocenę. Sześć testów regresji przeszło na PC i laptopie.

Do podglądu na PC służą poniższe polecenia.

```bash
cd ~/source/flip-f-closed-20261228
cat logs/flip_f/status.txt
tail -n 40 logs/flip_f/train/F.log
tmux attach -t flip
```

Odtworzenie w osobnej kopii repozytorium z działającym środowiskiem robosuite i checkpointem E2 zapisanym w `models` wymaga poniższych poleceń. Skrypt startowy zakłada ścieżkę środowiska conda jak na PC. Ponowne wywołanie na tym samym katalogu wznawia trening z ostatniego pełnego checkpointu, jeśli bieg nie jest aktywny i nie ma znacznika zatrzymania.

```bash
mkdir -p logs/flip_f/results
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m training.eval_flip_f logs/flip_f/results/contact.jsonl --damping 0.25 1 --n 8 --workers 10
python -m training.report_flip_f logs/flip_f/results/contact.jsonl docs/img/flip_ef/f_contact.csv
python training/plots/plot_flip_f_controls.py --source logs/flip_f/results/contact.jsonl
bash training/flip_f_tmux.sh
```
