# Etap E i testy na atrapie

Start na PC 26.12.2026 o 22:10 CET. Kopia robocza znajduje się w `~/source/flip-abcd-20261226`. Użytkownik potwierdził możliwość prostopadłego wciśnięcia każdego przycisku za pomocą IK. Zadaniem etapu E jest uzyskanie takiego podejścia przez politykę. Prób z fizycznym ramieniem nie planujemy przed 4 stycznia 2027. Kolejka nie uruchamia sprzętu.

| Model | Rodzic | Dodatkowe kroki | Zmiana |
|---|---|---:|---|
| E0 | C | 4 mln | kontrola z nagrodą C |
| E1 | C | 4 mln | koszt udziału nacisku spoza końcówek i opuszek, dodatkowego podparcia o tablicę i zaliczenia starego zatrzasku |
| E2 | E1 | 6 mln | dodatkowy koszt kąta aż do 90°, odchylenia od środka tarczy oraz ustawienia w ostatnich 12 cm podejścia |

Wszystkie etapy zachowują 8 środowisk, partie po 16 384 kroki, rozkład startów C, 20% startów oryginalnych oraz progi symulacji 28,5/50/80 N. Wagi są hipotezą eksperymentalną. E0 i E1 są równoległymi wariantami w sensie pochodzenia modelu, uruchamianymi kolejno. E2 ma dodatkowy budżet, więc jego wyniku nie można przypisać wyłącznie zmianie nagrody.

## Monitorowanie

```bash
cd ~/source/flip-abcd-20261226
tmux list-windows -t flip
cat logs/flip_e/status.txt logs/flip_e/mock/status.txt
tail -n 10 logs/flip_e/chain.log
tmux capture-pane -pt flip:E-log
```

Okna `stage-E`, `E-log` oraz `E-mock` działają w sesji `flip`. Można rozłączyć SSH. Wyłączenie PC lub WSL przerywa obliczenia. W razie przerwania uruchomić z katalogu repozytorium `bash training/run_flip_e.sh` i osobno `bash training/run_flip_e_mock.sh`. Oba skrypty stosują blokady. Trener użyje najnowszego odczytywalnego checkpointu, a rozpoczęta walidacja danego wariantu zostanie ponowiona. Szybkie testy są w `logs/flip_e/smoke`. Do oceny używane są wyłącznie pliki `logs/flip_e/train/E*/ppo_board_final.zip`.

## Kryteria i wyniki

Program po treningu porówna C, D, E0, E1 i E2 na trzech wysokościach z odpowiednim rl_start_flip. Każdy model przejdzie po 100 epizodów z losową kolejnością na wysokość (16000–16099) i po 50 w kolejności B0–B4 (17000–17049), razem 2250 epizodów. Kontrolowana jest zgodność geometrii oraz kolejności przycisków względem C. Pliki CSV i JSONL znajdą się w `logs/flip_e/results`. W CSV liczby epizodów są powtórzone przy poszczególnych przyciskach. Do agregacji wybrać wiersz z button i height równymi all.

- `success` oznacza dotychczasowe 5/5. `valid_5` wymaga również świeżego zatrzaśnięcia z dodatnim impulsem, bez ponowień, przekroczeń siły, kontaktu ze Spotem i ostrzeżeń na uproszczonej drodze powrotnej.
- `clean_5` dodatkowo wymaga ponad 50% impulsu z końcówki i opuszki na każdym celu, bez podparcia poza palcami lub o inne elementy tablicy z siłą co najmniej 5 N. To wskaźnik kontaktu. Kąt oceniamy oddzielnie przez medianę oraz liczbę wciśnięć do 15°. Dla B1 sprawdzić, czy poprawa B3 i B4 nie kosztuje utraty precyzji.
- `tip_pad_share` jest zamrażany przy pierwszym fizycznym zatrzaśnięciu w danej próbie. E0 zachowuje mechanizm zaliczania C. E1 i E2 karzą zaliczenie starego zatrzasku. W ocenie dodatkowej taka próba nie jest zaliczana jako świeży nacisk.
- Czas w walidacji obejmuje kroki PPO. Pełny czas mierzy dopiero atrapa.

Po statusie DONE i kontroli SHA-256 kolejka wykona 30 sekwencji na atrapie z automatycznym potwierdzaniem. Każdy model ma po dwa przebiegi dla 20, 40 i 62 cm. W drugim powtórzeniu kolejność modeli jest odwrócona. Pełne logi, czasy i zdarzenia physical_latch są w `logs/flip_e/mock`, zbiorcze wyniki w `mock/summary.csv`. Status FINISHED oznacza wykonanie kolejki, wyniki poszczególnych prób są w kolumnach complete i rc. Dwa powtórzenia to test integracji. Kamera syntetyczna używa tej samej kalibracji co detektor, więc błąd kalibracji na sprzęcie pozostaje do sprawdzenia.

ROS 2 Humble dla atrapy na PC jest w prywatnym katalogu `~/flip_e_ros_humble_20261226`. Procesy korzystają z lokalnego Fast DDS, domeny 187 i losowych nazw tematów. Domyślna konfiguracja mostu na prawdziwym robocie pozostaje bez zmian. Do dalszej oceny w labie potrzebne będą osobne uruchomienie przez operatora i kontrola wycofania po każdym wciśnięciu.
