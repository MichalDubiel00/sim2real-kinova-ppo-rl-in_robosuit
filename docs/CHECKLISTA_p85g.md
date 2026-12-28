# Checklista: biegi P85G ze śledzeniem kamerą (Spot leży)

Nowe w porównaniu z P85F:
- kamera w trakcie ruchu poprawia położenie tablicy (`--track`);
- wolna strefa: do 0,10 m/s w promieniu 5 cm od przycisku;
- ściana na wciśniętych przyciskach (`pressed wall`).

**Przygotowanie**
- [ ] E-stop w ręce, nikt nie stoi w zasięgu ramienia
- [ ] Sterownik Spota wyłączony (inaczej stawy ramienia milkną na 3 s)
- [ ] Spot zabezpieczony przed przesuwaniem do tyłu i na boki. W tej serii śledzenie ma *korygować* zsunięcia, ale Spota i tak trzeba zaprzeć
- [ ] Wszystkie 5 przycisków odblokowane
- [ ] max1: pomiar siły działa (bez niego most nie ruszy z ogranicznikiem)
      `export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python; python3 ~/kortex_wrench_pub.py --ip 192.168.50.9 --rate 40`
- [ ] Laptop: obraz skompresowany dochodzi
      `ros2 topic hz /kinova_color/compressed` ok. 15 Hz, a `ros2 topic hz /kinova_color_camera_info` cokolwiek

**Pomiar tablicy**
- [ ] GUI uruchomione od nowa, scene **`p85g`**
- [ ] Deckiem: ramię ok. 35–50 cm od tablicy, kamera widzi 5 przycisków, ramię stoi
- [ ] **Measure (caps)** → pole *placement* zielone **OK**. Czerwone: przestawić Spota według napisu i zmierzyć ponownie
- [ ] Od tej chwili nikt nie rusza Spota
- [ ] Wariant: zamiast Measure i dojazdu ręcznie, **Auto start** (z nuc/Home: rl_look → Measure → Home → rl_via → rl_start; wymaga akcji `rl_look` zapisanej w ramieniu). Spoza zapisanych póz: Measure z miejsca, ramię najwyżej 45° od Home. Przerywa przy nieudanym lub czerwonym pomiarze, błędzie goto albo braku wyniku po 60 s. Esc przerywa sekwencję, ale nie trwający goto: wtedy E-stop

**Dojazd i próba na sucho**
- [ ] Deckiem odsunąć ramię od tablicy, potem `Home → rl_via → rl_start`
- [ ] **Steam Deck zablokowany.** Przy wyłączonym moście `ros2 topic hz /twist_controller/commands` nie pokazuje żadnej częstotliwości
- [ ] W GUI: `target wall 0.02`, `pressed wall 0.04`, **`force limit 50`**, **`--track` zaznaczone**, `--no-send` zaznaczone, steps `40` → **Start bridge**
- [ ] W logu muszą być wszystkie linie:
      `[target wall] 20 mm`, `[pressed wall] ... 40 mm`, `[slow zone] <= 0.100 m/s within 50 mm`, `[track] camera tracking on`
- [ ] W kolumnie output `trk [x, y, z]mm nK lagT s`:
      - **lag poniżej 0,3 s**. Większy albo `nan`: obraz nie dochodzi, odznaczyć `--track` i dalej jechać bez śledzenia
      - przy `rl_start` zwykle `n0`, bo kamera nie widzi przycisków; liczby zostają wtedy `[0, 0, 0]`
      - `js age` poniżej 100 ms

**Bieg**
- [ ] max1: nagrywanie (nowa nazwa przy każdym biegu)
      `ros2 bag record -o ~/bags/$(date +%F_%H%M)_p85g /joint_states /twist_controller/commands /kinova_tool_wrench /kinova_joint_torques /rl_supervisor/status /rl_supervisor/cmd /kinova_color/compressed`
- [ ] Telefon nagrywa z boku: ramię, tablica i Spot w kadrze
- [ ] `--no-send` odznaczone, sequence `0,1,2`, steps `2400`, csv **z nową nazwą**: `logs/hw/<data>/g1.csv`, `g2.csv`, ...
- [ ] **Start bridge** → w logu `[force] limit on: 28-50 N slows the push, 80 N ends the run`. Nie ma tej linii albo są inne liczby: **STOP**

**W trakcie**
- **Spacja** tylko po zatrzaśnięciu. **N** po **40 s** bez skutku na danym przycisku (tyle samo co na atrapie)
- Przy celu ramię powinno wyraźnie zwolnić (wolna strefa); po zatrzaśnięciu nie powinno pchać dalej
- **STOP (Esc) lub E-stop**, gdy:
  - ramię pcha obudowę i Spot się rusza;
  - `trk` skacze o więcej niż 3 cm, kiedy nic się nie przesunęło;
  - lag rośnie powyżej 0,5 s.

**Po biegu**
- [ ] Odblokować przyciski i zrobić nowe **Measure**
- [ ] Zapisać: nazwę baga, nazwę csv, które przyciski się zatrzasnęły, czy Spot się ruszył
- [ ] Wynik serii podajemy jako liczbę wciśnięć na 15 (5 biegów × `0,1,2`), także słaby

**Pętla: Measure przed każdym przyciskiem (lab 11.12, główny tryb)**

W symulacji (P85G, n=100, horyzont 2000, env P85G, Spot leżący, ogranicznik 50 N) pętla z `rl_start` dała 94/100, a bieg ciągły 77/100. Zatrzymań siłą było 6 wobec 21, mediana szczytu siły 25 N wobec 51 N (docs 6.104).
- [ ] GUI: `force limit 50`, `--track` zaznaczone, pod przyciskiem Auto start wybrać pozę **`rl_start`**
- [ ] **NIE wyłączać `--track`** (lab 11.12: btn0 4/4 ze śledzeniem, 1/4 bez, docs 6.105)
- [ ] Przerwany bieg: zatrzaśnięte przyciski (sprawdzone ręką) wpisać w pole `latched`, potem Loop
- [ ] Tablica przykręcona na sztywno: przy narożnych przesuwała się o 4–6 cm
- [ ] Bag zatrzymać (Ctrl+C) przed kopiowaniem; bez `metadata.yaml`: `ros2 bag reindex <katalog>`
- [ ] Ramię w **`rl_look`**, sequence `0,1,2,3,4`, csv `logs/hw/2026-12-11/p1.csv` (GUI dopisze `_b0`, `_b1`, ...)
- [ ] Najpierw na sucho, z `--no-send`: **Loop** przechodzi rl_look → Measure → Home → rl_via → rl_start, a most startuje z `--sequence 0`
- [ ] Bieg: **Loop**. Na każdy przycisk: Measure → dojazd → most z jednym celem → **Spacja** po zatrzasku (lub **N**) → cofnięcie o 10 cm → rl_start → rl_via → Home → rl_look → następny
- [ ] Ruchy między przyciskami idą **bez pytań**. E-stop cały czas w ręce, Esc przerywa pętlę (trwającego goto nie przerywa: wtedy E-stop)
- [ ] Pierwszy powrót po cofnięciu to ruch w stawach prosto do rl_start. Przy pierwszym przycisku obserwować go z ręką na E-stopie
- [ ] Measure czerwone (placement NOT OK) albo nieudane → pętla staje. Poprawić Spota, ręcznie dojechać do rl_look i puścić Loop z pozostałymi przyciskami w sequence
- [ ] Zapis: które przyciski się zatrzasnęły, ile trwał cały bieg, czy Spot się ruszył

`rl_s` (poza pośrednia, krótsza droga) w symulacji wypadła słabo (pętla 49/100) i nie jest zapisana w ramieniu. Nie używać.

**Porównanie (jeśli starczy czasu):** 2–3 biegi P85G z odznaczonym `--track`, na tych samych zasadach, csv `g_notrack1.csv`, ... Pozwala oddzielić efekt śledzenia od efektu modelu.

Wolna strefa i ściana na wciśniętych przyciskach działają z konfiguracji sceny p85g i pola w GUI. Śledzenie sprawdzono offline i przez `ros2 bag play` na bagu z 4.12. Na ramieniu jeszcze nie jechało.
