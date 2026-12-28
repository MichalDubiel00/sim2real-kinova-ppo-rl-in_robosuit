# Skrót do nowej rozmowy • Kinova na Spocie • 28.12.2026

Cel to pięć skutecznych wciśnięć blisko środka grzybka z przewagą końcówki i opuszki. Kąt jest metryką pomocniczą. Operator potwierdził wykonalność IK dla wszystkich pięciu celów. Po każdym wciśnięciu Spot może się przesunąć, więc pętla ponawia Measure. Nowe pozycje rl_start_flip_20/40/62 pozwalają mierzyć i startować z jednej pozycji. Do 4 stycznia 2027 tylko symulacja i atrapa. Nie zmieniać CLAUDE.md ani cudzych plików. Kod, logi i dokumentację trzymać oddzielnie.

## Aktualny stan F

28.12 o 19:00 CET uruchomiono F od E2 na PC w `~/source/flip-f-closed-20261228`, sesja `flip`, okna `stage-F` i `F-log`. Stan w `logs/flip_f/status.txt`. Nie uruchamiać drugiego biegu. Nowy sztywny model narzędzia wykorzystuje kąt z baga i styk opuszek jako założenie. Przed uczeniem E2 uzyskał 24/24, ale tylko 6/120 precyzyjnych wciśnięć. To wynik kontroli E2. [Trening F i wykres sił](FLIP_F_start_20261228.md) · [Model startowy w Git](../models/arm_p85gl_flip_E2.zip)

## Punkt odniesienia

- Bag 0010 i film z telefonu. Operator potwierdził 5/5, w tym 4/5 za pierwszym razem. Do ostatniego potwierdzenia minęło 375,3 s. Nieudana próba B3 zajęła 84,1 s. Kontakt na B4 był niepewny. Powroty i przerwy zajmują dużą część czasu.
- W moście wykryto przypadkowy obrót nominalnej tablicy. Kalibracja odwróconego nadgarstka i korekta Z około 30 mm wymagają niezależnego pomiaru. Przesunięcie robota i błąd percepcji to różne zjawiska.
- Po treningu A–D na odłożonych scenach z nowymi startami P85GL ukończył 236/300, C 263/300, D 277/300. Mediany aktywnego ruchu wyniosły 34,0 / 21,5 / 21,0 s. Te czasy pomijają rzeczywiste powroty i pomiary. W osobnej próbie 20 cm B0–B4 C uzyskał 48/50, D 46/50. Dla B3 końcówka i opuszka dominowały tylko w 1/50 wciśnięć C i 2/46 D. B1 służy do kontroli regresji. Same wyniki 5/5 nie dowodzą precyzji.

## Etap E

PC `ssh michal@100.96.241.70`, katalog `~/source/flip-abcd-20261226`, sesja tmux `flip`. Opublikowane A–D są na gałęzi `experiments/flip-abcd-20261226`, commit `416fef9`. Kod etapu E i sondy chwytaka jest w `main` od `7ea71a9` na PC, laptopie i serwerze. Checkpoint E2 na laptopie jest w `logs/experiments/flip_e_20261228/train/E2/ppo_board_final.zip` poza Git. E uruchomiono 26.12 o 22:10 CET. E0 od C to 4 mln kroków kontroli. E1 od C to 4 mln z karą za nacisk poza końcówką i opuszką. E2 od E1 to 6 mln z dodatkowym kosztem kąta i odległości od środka. Mierzyć pierwszy fizyczny zatrzask, wykluczać zaliczenie starego po ponowieniu.

Zakończona walidacja obejmuje 2250 epizodów C/D/E0/E1/E2 i 30 pełnych przebiegów ROS 2 na atrapie. Sprawdzać `logs/flip_e/status.txt`, `SHA256SUMS`, `results/*.csv` oraz `mock/status.txt` i `mock/summary.csv`. Rozdzielać 5/5, świeże wciśnięcia, jakość kontaktu, kąt, siłę, ponowienia i potwierdzone wycofania. Porównywać modele na zgodnych geometriach i kolejności celów. Nie uruchamiać ponownie pracującej kolejki.

## Wyniki sprawdzone 28 grudnia

Trening zakończony 27.12 o 18:49 CET, walidacja o 19:17, atrapa o 19:36. Sprawdzono sumy 18 plików, integralność trzech checkpointów E oraz zgodność początkowej geometrii i kolejności przycisków między modelami w każdej serii. E0 i E1 wykonały po 4 014 080 kroków, E2 kolejne 6 012 928 po E1.

**Korekta po teście P85GL.** Ostatnia kolumna służy wyłącznie do diagnozy pętli ROS 2. P85GL uzyskał na atrapie po 0/2 na każdej wysokości, a w przejeździe 0010 operator potwierdził 5/5 przycisków w sześciu próbach. Warunki i jednostki oceny są różne. Wcześniejszy wniosek o problemie modeli C–E na podstawie atrapy jest nieaktualny. Z tej tabeli nie można wybrać modelu na sprzęt. [Kontrola P85GL i wykresy TensorBoard](FLIP_F_kontrola_20261228.md).

| Model | Losowo 5/5 | B0–B4 5/5 | B0–B4 bez dodatkowych naruszeń¹ | B3 z przewagą końcówki i opuszki² | Atrapa 20 / 40 / 62 cm |
|---|---:|---:|---:|---:|---:|
| C | 269/300 | 137/150 | 136/150 | 3/144 | 0/2 · 0/2 · 0/2 |
| D | 265/300 | 141/150 | 140/150 | 4/142 | 0/2 · 0/2 · 0/2 |
| E0 | 263/300 | 133/150 | 128/150 | 18/141 | 2/2 · 0/2 · 0/2 |
| E1 | 266/300 | 140/150 | 138/150 | 15/143 | 2/2 · 1/2 · 0/2 |
| E2 | 268/300 | 144/150 | 143/150 | 9/146 | 1/2 · 0/2 · 0/2 |

¹ Wskaźnik valid_5 wymaga pięciu świeżych zatrzaśnięć bez ponowienia, przerwania siłowego, kontaktu ze Spotem i ostrzeżenia na modelowanym powrocie. ² Ponad połowa impulsu od końcówki i opuszki wśród świeżo zaliczonych wciśnięć B3 w stałej kolejności.

W E2 przy stałej kolejności mediana kąta B3 wyniosła 67,3°, a mediana promienia nacisku 21,1 mm przy promieniu 22 mm. Żadne z 146 zaliczonych B3 nie mieściło się w 15°. W całej walidacji 2250 epizodów nie uzyskano ani jednego 5/5 ze wszystkimi kątami do 15°. E2 poprawił udział końcówki na B1 względem C (115/149 wobec 92/149), ale obniżył go na B4 (50/144 wobec 73/137).

Atrapa zakończyła 6/30 pełnych sekwencji z potwierdzonymi wycofaniami. W siedmiu sekwencjach zatrzasnęło się pięć tarcz. W 8 przebiegach most zgłosił limit siły w trakcie sterowania, w 8 anulował powrót z powodu siły, a w 8 nie potwierdził wycofania. W 17 przebiegach szczyt siły w symulatorze osiągnął co najmniej 80 N. Przy 62 cm wszystkie 10 prób przerwano na B0. Maksymalny szczyt wyniósł 147,38 N. W E2 przy 40 cm po B0 jedno wycofanie zakończyło się odczytem −46,6 mm. Dwa powtórzenia na wariant nie wystarczają do wyboru modelu sprzętowego.

Maksymalna różnica między zapisanym wynikiem Measure i nominalnym środkiem tablicy atrapy wynosiła około 1,1 mm. Kamera syntetyczna używa tej samej kalibracji co detektor. Ten test nie weryfikuje prawdziwej kamery. W atrapie po wyłączeniu całkowania potwierdzono 10/10 rozpoczętych wycofań P85GL. Wszystkie trzy biegi przerwała siła. Zmiany mostu pozostały eksperymentalne.

**Przed F.** Bag 0010 potwierdza stałą pozycję napędu 0,78952 rad. Pozostałe kanały odwzorowują ten sam sygnał. Blokada sześciu stawów w oryginalnym modelu powoduje konflikt z cięgnami i kolizje własne. Odtworzenie E2 wykazało na B3 medianę błędu celowania 32,1 mm przy 9/146 wciśnięć z przewagą końcówki i opuszki. Po kontroli mechanizmu rozpoczęto F z płynną premią. Twardą bramkę F10 odłożono. [Pomiary, render B3 i kryteria F](FLIP_grip_20261228.md).

[Analiza 30 przebiegów](../logs/experiments/flip_e_20261228/mock_audit.csv) · [Dane walidacji](../logs/experiments/flip_e_20261228/results/) · [Modele E](../logs/experiments/flip_e_20261228/train/) · [Logi i osie czasu atrapy](../logs/experiments/flip_e_20261228/mock/). Te kopie są lokalne. Pełne dane są na PC w katalogu eksperymentu.
