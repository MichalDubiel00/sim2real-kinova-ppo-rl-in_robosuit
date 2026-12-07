# Checklista przed biegiem mostu (P85F, Spot leży)

**Przygotowanie**
- [ ] E-stop w ręce, nikt nie stoi w zasięgu ramienia
- [ ] Sterownik Spota wyłączony
- [ ] Spot zabezpieczony przed przesuwaniem do tyłu i na boki
- [ ] Wszystkie 5 przycisków odblokowane
- [ ] max1: pomiar siły działa
      `export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python; python3 ~/kortex_wrench_pub.py --ip 192.168.50.9 --rate 40`

**Pomiar tablicy**
- [ ] Laptop: GUI uruchomione od nowa, scene `p85f`
- [ ] Deckiem: ramię ok. 35–50 cm od tablicy, kamera widzi 5 przycisków, ramię stoi
- [ ] **Measure (caps)** → pole *placement* zielone **OK**. Czerwone: przestawić Spota według napisu i zmierzyć ponownie
- [ ] Od tej chwili nikt nie rusza Spota

**Dojazd i próba na sucho**
- [ ] Deckiem odsunąć ramię od tablicy, potem `Home → rl_via → rl_start` (ostatni odcinek mija środkowy przycisk o ok. 3,5 cm)
- [ ] **Steam Deck zablokowany** (po ostatnim ruchu Deckiem, przed startem mostu). Sprawdzenie przy wyłączonym moście:
      `ros2 topic hz /twist_controller/commands` nie może pokazywać żadnej częstotliwości
- [ ] `--no-send` zaznaczone, steps `40`, **Start bridge**: `js age` poniżej 100 ms, w logu `[target wall] 20 mm`

**Bieg**
- [ ] max1: nagrywanie (nowa nazwa przy każdym biegu)
      `ros2 bag record -o ~/bags/$(date +%F_%H%M)_p85f /joint_states /twist_controller/commands /kinova_tool_wrench /kinova_joint_torques /rl_supervisor/status /rl_supervisor/cmd /kinova_color/compressed`
- [ ] Telefon nagrywa z boku: ramię, tablica i Spot w kadrze
- [ ] `--no-send` odznaczone, sequence `0,1,2`, steps `2400`, target wall `0.02`, csv z nową nazwą
- [ ] **Start bridge** → w logu `[force] limit on`. Nie ma tej linii: **STOP**

**W trakcie:** Spacja tylko po zatrzaśnięciu, **N** po 20 s bez skutku. Spot się rusza, ramię pcha obudowę albo jedzie wolno i szarpie: **STOP (Esc)** lub E-stop.

**Po biegu:** przed następnym biegiem odblokować przyciski i zrobić nowe **Measure**.
