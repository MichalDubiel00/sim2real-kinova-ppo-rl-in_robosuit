# Stawy ramienia milkną na 3 s, gdy działa sterownik Spota (2026-12-03)

**Przed każdym biegiem: sterownik Spota wyłączony** albo sprawdzone, że `/joint_states` nie zanika.

## Co się dzieje
- Przy włączonym sterowniku Spota ramię przestaje publikować stawy na ok. 3,0 s, 8 razy w nagraniach 86 s i 50 s.
- Nogi Spota publikują na tym samym temacie ok. 30 Hz, więc `ros2 topic hz` pokazuje spadek do ~30, a nie do zera.
- Model jechałby wtedy na ślepo (do 0,6 m przy 0,2 m/s). Most kończy bieg, gdy dane stawów są starsze niż 0,3 s.

## Co sprawdzono
| próba | zacięcia |
|---|---|
| Spot włączony, bez `kortex_wrench_pub` | są |
| Spot wyłączony, bez `kortex_wrench_pub` | brak (~13 s) |
| Spot wyłączony, z `kortex_wrench_pub` | brak (~13 s) |
| nagrania 14:00–15:17, bez stawów Spota na temacie | brak (najdłuższa przerwa 41 ms) |

Przyczyna niepotwierdzona. Hipoteza: przekroczony czas oczekiwania (3 s) na odpowiedź ramienia, np. przy obciążonej sieci.

## Jak sprawdzić przed biegiem
```bash
ros2 topic hz /joint_states --window 500     # 30 s; ma być stale ok. 1000, spadek do ~30-400 = zacięcie
```
Próba mostu z `--no-send`: kolumna `js age` poniżej 100 ms w każdym wierszu.

## Do zrobienia
- [ ] Przekazać labowi (wiadomość niżej).
- [ ] Rozwiązać przed zawodami: tam Spot i ramię muszą działać jednocześnie.

## Wiadomość dla labu
> Since the Spot driver (`spot_ros2`) is running, the Kinova joint states stop for about 3.0 s every few seconds
> (8 times in an 86 s recording and 8 times in a 50 s one, 2026-12-03, 16:12 and 16:21). With the Spot driver off we
> saw no gaps. The Spot leg joints are published on the same `/joint_states` topic at about 30 Hz. Could the arm driver
> be hitting a 3 s timeout, for example because of network load from the Spot cameras? We need both running together
> for the competition. We have rosbags showing the problem.

Nagrania: `logs/hw/2026-12-03/2026-12-03_spotcam`, `2026-12-03_odom` (poza gitem); analiza: `logs/hw/2026-12-03/calib/gaps.py`.
