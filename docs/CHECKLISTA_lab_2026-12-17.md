# Checklista: lab 17.12, P85G w pętli i start z odwróconym nadgarstkiem (Spot leży)

Model jak 11.12: **P85G** (`models/arm_p85g.zip`, 178.62M). Nowy model nie jest gotowy (docs 6.108).

Cele, w tej kolejności:
- **A.** P85G w pętli z `rl_start`, jak 11.12. Nagrać siłę i pozy, żeby zmierzyć **ocieranie** chwytaka o grzybki na sprzęcie.
- **B.** Zapisać w ramieniu pozycję **`rl_look_flip`** i sprawdzić ją bez polityki.
- **C.** P85G w pętli z `rl_look_flip` (scena `p85g_flip`): bez przejazdu do `rl_start`, krótsza pętla.

Odwrócony nadgarstek: `rl_look` = [0, 328.1, 216.7, **0**, **11.5**, **90**]°, `rl_look_flip` = [0, 328.1, 216.7, **180**, **348.5**, **270**]°.
Poza chwytaka i obraz kamery są te same (FK: różnica 0,7 mm), ale ramię jest w gałęzi nadgarstka, w której P85G był trenowany.
Symulacja (n=56, h=2000, d=0, baza 0,20 m, stop 80 N): P85G z `rl_look_flip` 50/56, z `rl_start` 89/100.
Atrapa (`mock_labpy`, baza 0,195 m, bieg ciągły bez pętli, 3 biegi): 9/15 wciśnięć, 2 biegi zakończone siłą 95–99 N.

**Przygotowanie**
- [ ] E-stop w ręce, nikt nie stoi w zasięgu ramienia
- [ ] Sterownik Spota wyłączony (inaczej stawy ramienia milkną na 3 s)
- [ ] Spot zaparty przed przesuwaniem; tablica przykręcona na sztywno (11.12 przesuwała się o 4–6 cm)
- [ ] Wszystkie 5 przycisków odblokowane
- [ ] max1: pomiar siły działa (bez niego most nie ruszy)
      `export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python; python3 ~/kortex_wrench_pub.py --ip 192.168.50.9 --rate 40`
- [ ] Laptop: `ros2 topic hz /kinova_color/compressed` ok. 15 Hz
- [ ] **Steam Deck zablokowany.** Przy wyłączonym moście `ros2 topic hz /twist_controller/commands` nic nie pokazuje

**A. P85G w pętli z `rl_start` (odniesienie i pomiar ocierania)**
- [ ] max1: bag (nowa nazwa przy każdym biegu; `/kinova_tool_wrench` i `/joint_states` są potrzebne do ocierania)
      `ros2 bag record -o ~/bags/$(date +%F_%H%M)_p85g /joint_states /twist_controller/commands /kinova_tool_wrench /kinova_joint_torques /rl_supervisor/status /rl_supervisor/cmd /kinova_color/compressed`
- [ ] Telefon nagrywa z boku: ramię, tablica i Spot w kadrze, **chwytak przy grzybkach widoczny**
- [ ] GUI od nowa, scene **`p85g`**, `target wall 0.02`, `pressed wall 0.04`, `force limit 50`, **`--track` zaznaczone**, `zero board yaw` odznaczone
- [ ] Pod Auto start: pozycja pętli **`rl_start`**
- [ ] Ramię w `rl_look`, sequence `0,1,2,3,4`, csv `logs/hw/2026-12-17/a1.csv`
- [ ] Najpierw na sucho (`--no-send`): Loop przechodzi rl_look → Measure → Home → rl_via → rl_start, most startuje z `--sequence 0`
- [ ] Bieg: **Loop**. **Spacja** po zatrzasku, **N** po 40 s bez skutku
- [ ] Zapisać przy każdym przycisku: zatrzask tak/nie, **czy chwytak sunął po grzybku lub obudowie (ile cm, jak długo)**, czy podważał

**B. Pozycja `rl_look_flip` (bez polityki)**
- [ ] Web App: z `rl_look` ruch w stawach do [0, 328.1, 216.7, 180, 348.5, 270]°. Zmieniają się tylko j4 (+180), j5 (11.5 → 348.5) i j6 (+180)
      - j4 i j6 mają być **bez ograniczeń** (Kortex: ciągłe). Gdy Web App odmawia albo wybiera drogę przez 0 zamiast +180: STOP, zapisać, co pokazał
      - pierwszy ruch powoli, z ręką na E-stopie: nadgarstek obraca się blisko tablicy i Spota
- [ ] Zapisać jako akcję o nazwie dokładnie **`rl_look_flip`** (GUI wywołuje akcje po nazwie)
- [ ] GUI: przycisk pozy `rl_look_flip` wraca do `rl_look` i z powrotem (dozwolone tylko te dwie drogi)
- [ ] W `rl_look_flip`: obraz z kamery taki sam jak w `rl_look`, z 5 grzybkami w kadrze. **Measure (caps)** w obu pozycjach, różnica położenia tablicy poniżej ok. 1 cm. Większa: zapisać obie liczby i **nie** robić C
- [ ] `ros2 topic echo /joint_states --once`: j4 ≈ 3.14, j6 ≈ 4.71 rad (albo −1.57; most sam to rozwija, w logu ma być `q ... 4.71`)

**C. P85G w pętli z `rl_look_flip`** (tylko gdy B przeszło)
- [ ] GUI: scene **`p85g_flip`**, pozycja pętli **`rl_look_flip`** (GUI odmówi innej pary), reszta jak w A, csv `logs/hw/2026-12-17/c1.csv`, nowy bag
- [ ] Na sucho (`--no-send`): Loop przechodzi rl_look → Measure → rl_look_flip → most. W logu:
      `[start pose check] q ... 3.14 ... 4.71`, `|q - start| max` poniżej 2°, `[track] camera tracking on`, `[force] limit on`
- [ ] Bieg: **Loop**. Po każdym przycisku: cofnięcie o 10 cm → rl_look_flip → rl_look → Measure → rl_look_flip → następny
- [ ] Pierwszy przycisk obserwować z ręką na E-stopie: w `rl_look_flip` ramię startuje wyżej i dalej od tablicy niż z `rl_start`
- [ ] Zapisać czas całej pętli (z A dla porównania) i to samo co w A (zatrzaski, ocieranie, podważanie)

**STOP (Esc) lub E-stop, gdy:**
- ramię pcha obudowę i Spot się rusza;
- chwytak dłużej niż ok. 5 s sunie po grzybkach bez zatrzasku (wtedy **N**, a gdy dalej pcha: Esc);
- `trk` skacze o więcej niż 3 cm, kiedy nic się nie przesunęło, albo lag rośnie powyżej 0,5 s.

**Po biegach**
- [ ] Bag zatrzymać (Ctrl+C) przed kopiowaniem; bez `metadata.yaml`: `ros2 bag reindex <katalog>`
- [ ] Zapisać: nazwy bagów i csv, zatrzaski na przycisk, czasy pętli A i C, wynik B (kąty, obraz, Measure w obu pozycjach)
- [ ] Wynik podawać jako liczbę wciśnięć na liczbę prób, także słaby
