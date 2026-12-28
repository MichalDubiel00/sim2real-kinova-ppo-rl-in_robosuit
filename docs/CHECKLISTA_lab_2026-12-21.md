# Checklista: lab 21.12, nowy model ze startem `rl_look_flip` (Spot leży)

Scena **`p85gf2`** (config `arm_p85gf2.yaml`, model `models/arm_p85gf2.zip`). Szczegóły kroków: `CHECKLISTA_lab_2026-12-17.md` (części B i C).
Bez pliku nowego modelu: scena **`p85g_flip`** (P85G, ta sama pozycja startowa).

**0. Model i sieć**
- [ ] `models/arm_p85gf2.zip` skopiowany z PC, suma `sha256sum` taka sama jak na PC, wynik oceny końcowej znany
- [ ] Laptop w sieci **ALeRT-4G**, `ping 192.168.50.10` i `ping 192.168.50.9` odpowiadają

**1. Przygotowanie**
- [ ] E-stop w ręce, nikt nie stoi w zasięgu ramienia
- [ ] Sterownik Spota wyłączony; Spot zaparty; tablica przykręcona na sztywno; 5 przycisków odblokowanych
- [ ] max1: `export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python; python3 ~/kortex_wrench_pub.py --ip 192.168.50.9 --rate 40`
- [ ] Laptop: `ros2 topic hz /kinova_color/compressed` ok. 15 Hz
- [ ] Steam Deck zablokowany: przy wyłączonym moście `ros2 topic hz /twist_controller/commands` nic nie pokazuje

**2. Pozycja `rl_look_flip` w ramieniu** (gdy nie jest jeszcze zapisana)
- [ ] Laptop: `scp ros2_bridge/tools/kortex_poses.py max1:~/`, potem na max1 `export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python`
- [ ] max1, zapis bez ruchu: `python3 ~/kortex_poses.py save rl_look_flip 0 328.1 216.7 180 348.5 270`, sprawdzić `python3 ~/kortex_poses.py list`
- [ ] Pierwszy przejazd z `rl_look`, wolno, E-stop w ręce: `python3 ~/kortex_poses.py goto-angles 0 328.1 216.7 180 348.5 270 --speed 10` (ok. 18 s; kierunek obrotu j4/j6 dowolny: w symulacji nic bliżej niż 60 mm od nadgarstka i chwytaka)
- [ ] GUI: `rl_look` ↔ `rl_look_flip` w obie strony
- [ ] **Measure (caps)** w obu pozycjach: różnica położenia tablicy poniżej 1 cm. Większa: nie robić biegu

**3. Bieg**
- [ ] GUI od nowa: scene `p85gf2`, pozycja pętli `rl_look_flip`, `target wall 0.02`, `pressed wall 0.04`, `force limit 50`, `--track` zaznaczone, `zero board yaw` odznaczone
- [ ] max1, bag: `ros2 bag record -o ~/bags/$(date +%F_%H%M)_p85gf2 /joint_states /twist_controller/commands /kinova_tool_wrench /kinova_joint_torques /rl_supervisor/status /rl_supervisor/cmd /kinova_color/compressed`
- [ ] Ramię w `rl_look`, sequence `0,1,2,3,4`, csv `logs/hw/2026-12-21/f1.csv`
- [ ] Na sucho (`--no-send`), Loop. W logu: `arm_p85gf2.zip`, q4 ≈ 3.14, q6 ≈ 4.71 albo −1.57 (q1 może być 6.28: to surowy odczyt, most go rozwija), `|q - start| max` poniżej 2°, `[track] camera tracking on`, `[force] limit on`
- [ ] Najpierw tylko `0`, potem reszta. **Spacja** po zatrzasku, **N** po 40 s bez skutku, **Esc**/E-stop gdy pcha obudowę, Spot się rusza albo chwytak sunie po grzybku dłużej niż 5 s
- [ ] Zapisać: zatrzask tak/nie, ocieranie, podważanie, czas pętli
