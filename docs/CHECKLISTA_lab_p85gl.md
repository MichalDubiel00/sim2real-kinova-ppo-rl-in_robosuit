# Checklista: lab, P85GL w pętli z `rl_look_flip` (Spot leży)

Model: **P85GL** (`models/arm_p85gl.zip`, 186.64M, docs 6.109), scena **`p85gl`**. Próby z 22.12 sprzed poprawki geometrii wymagają powtórzenia.

Symulacja (h=2000, d=0, pętla, baza 0,20 m): 93/100 przy stopie siły 80 N; 91/100 z limitem mostu 50 N (zwalnia od 28,5 N, stop 80 N).
P85G w tych samych warunkach (stop 80 N): 91/100. Przy leżącym Spocie nie należy więc oczekiwać wyraźnej poprawy względem P85G.

**0. Laptop, przed labem**
- [ ] W środowisku robosuite uruchomić `python ros2_bridge/tools/test_board_geometry.py`. Po aktualizacji uruchomić GUI ponownie i wykonać nowy Measure z `rl_look`. Zachować pełny obrót tablicy i sprawdzić komunikat o ustawieniu Spota.
- [x] Pliki wgrane na laptop, scena i model się ładują (21.12)
- [x] Atrapa, 3 biegi ciągłe bez pętli (21.12): 5/5, 2/5, 2/5; dwa przerwane siłą 82–88 N przy przejściu btn1 → btn2. **Wynik P85GL obciążony błędem losowania geometrii. Powtórzyć po poprawce.**
- [ ] GUI się otwiera (21.12 sprawdzone bez ekranu): scena `p85gl`, pozycja pętli sama ustawia się na `rl_look_flip`, jest przycisk **Retry (R)**

**1. Przygotowanie w labie**
- [ ] E-stop w ręce, nikt nie stoi w zasięgu ramienia; sterownik Spota wyłączony; Steam Deck zablokowany
- [ ] Spot zaparty, tablica przykręcona na sztywno, 5 przycisków odblokowanych
- [ ] max1: `export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python; python3 ~/kortex_wrench_pub.py --ip 192.168.50.9 --rate 40`
- [ ] Laptop: `ros2 topic hz /kinova_color/compressed` ok. 15 Hz

**2. Weryfikacja pozycji `rl_look_flip`**

22.12 kamera w `rl_look_flip` ucinała górne przyciski (3/5). Pętla mierzy z `rl_look` przed każdą próbą, a polityka startuje z `rl_look_flip`. Przy nieruchomej podstawie porównać surowe obrazy, kąty stawów i TCP z Kortex dla obu pozycji. Nieudana detekcja w pozycji odwróconej pozostawia kalibrację niezweryfikowaną.
- [ ] Web App: z `rl_look` powoli do [0, 328.1, 216.7, **180**, **348.5**, **270**]°, zapisać jako akcję `rl_look_flip`
- [ ] Measure w `rl_look` i `rl_look_flip`: różnica położenia tablicy poniżej ok. 1 cm; większa → nie jechać dalej

**3. Bieg**
- [ ] max1, bag: `ros2 bag record -o ~/bags/$(date +%F_%H%M)_p85gl /joint_states /twist_controller/commands /kinova_tool_wrench /kinova_joint_torques /rl_supervisor/status /rl_supervisor/cmd /kinova_color/compressed`
- [ ] GUI: scena `p85gl`, `target wall 0.02`, `pressed wall 0.04`, `force limit 50`, `--track` zaznaczone, csv `logs/hw/<data>/gl1.csv`
- [ ] Na sucho (`--no-send`) z `rl_look`: rl_look → Measure → rl_look_flip → most; w logu `|q - start| max` poniżej 2°
- [ ] **Loop** z ręką na E-stopie. Po każdym przycisku: cofnięcie 10 cm → rl_look_flip → rl_look → Measure → rl_look_flip
- [ ] Pierwszy powrót obserwować szczególnie: w symulacji 665 powrotów bez kontaktu, na ramieniu niesprawdzony
- [ ] **Spacja** = zatrzask; **R** = ponów ten sam przycisk po nowym Measure (po ok. 50 s = 400 krokach, jak w treningu); **N** = pomiń
- [ ] Zapisać na przycisk: zatrzask tak/nie, liczba ponowień, czas, czy chwytak pcha obudowę

**STOP (Esc) lub E-stop:** ramię pcha obudowę i Spot się rusza; `trk` skacze ponad 3 cm bez ruchu tablicy; opóźnienie obrazu ponad 0,5 s.
Esc nie zatrzymuje trwającego przejazdu do zapisanej pozycji, wtedy tylko E-stop.

## 22.12 po przejeździe 0010 — dane do zebrania przed wyjściem

Priorytetem jest porównanie kamer w dwóch konfiguracjach nadgarstka. W `0010` brakuje niezależnego pomiaru TCP z Kortex oraz informacji CameraInfo w bagach. Dalsze zadania opisuje [plan prac poza laboratorium](../PLAN.md). Bez zmian offsetów, limitów ani nowej pozycji startowej.

- [ ] Przy unieruchomionej podstawie i niezmienionej tablicy wykonać serię bez docisku i bez polityki, wyłącznie po dopuszczonych na stanowisku przejazdach. A = `rl_look`, B = `rl_look_flip`. Minimum A–B–A, najlepiej A–B–A–B–A–B–A. Zapisać po 5 s po zatrzymaniu, czas i nazwę pozycji.
- [ ] Nagrać obraz `/kinova_color/compressed`, parametry `/kinova_color_camera_info` po potwierdzeniu dostępności, `/joint_states` i rzeczywistą pozę TCP z Kortex w bazie (pozycja, orientacja, jednostki, używane narzędzie i offset TCP). Gdy brak tematu TCP, zachować eksport lub zrzut Kortex dla każdego postoju z czasem. Zachować surowe klatki także przy 3/5. Nie używać poprzedniego wyniku Measure jako nowego pomiaru.
- [ ] Jeśli czas pozwala, zapisać film z nieruchomej kamery bocznej obejmujący podstawę i tablicę podczas tej samej serii. Zanotować stan zatrzasków i orientację Spota. Sprawdzić, czy A na końcu odpowiada A na początku.
- [ ] Po zamknięciu nagrania sprawdzić `ros2 bag info`, liczbę wiadomości i odczyt przykładowych klatek. Skopiować bag, NPZ i dane TCP. Sprawdzić datę na NUC oraz różnicę zegarów laptopa i telefonu. Dodatkowy pełny bieg 5/5 nie jest konieczny do pomiaru tej rozbieżności.
