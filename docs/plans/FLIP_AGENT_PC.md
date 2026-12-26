# Instrukcja dla agenta — P85GL A–D na PC

Wykonaj treningi i walidacje wyłącznie na PC w katalogu `/home/michal/flip_abcd.wE4Xer`. Pracuj kolejno, sprawdzaj wyniki po każdym etapie i raportuj postęp. Zachowaj model bazowy. Nie modyfikuj CLAUDE.md, repozytorium w ~/source ani plików innych modeli. Nie uruchamiaj ROS, mostu ani sprzętu.

## 0. Połączenie i kontrola stanu

Z laptopa połącz się przez `ssh pc`. Jeśli już jesteś na PC, pomiń SSH. Wszystkie dalsze bloki uruchamiaj w Bash na PC. Po ponownym połączeniu powtórz ustawienia środowiska.

```bash
cd /home/michal/flip_abcd.wE4Xer || exit 1
hostname
pwd
export PY="$HOME/miniconda3/envs/robosuite/bin/python"
export FLIP_ROOT=logs/flip_abcd NENV=8 WORKERS=8 N=100 FIRST=13000 DELAY=0
df -h .
free -h
bash training/run_flip.sh status
ps -eo pid,etime,args | grep -E '[t]raining.flip_train|[e]val_flip_starts.py|[r]un_flip.sh|[v]alidate_flip.sh'
ls -lh "$FLIP_ROOT"/results/ "$FLIP_ROOT"/train/ 2>/dev/null || true
```

Jeżeli trwa zadanie, przejmij monitorowanie. Nie uruchamiaj drugiej kopii. Sprawdź istniejące modele i raporty przed wznowieniem. Krótkie testy A–D oraz walidacje N=1 wykonano podczas przygotowania. Modele smoke mają tylko 64 kroki na etap. Wyniki z N=1 nie zastępują pełnej walidacji.

```bash
"$PY" -m training.test_flip_abcd && bash training/run_flip.sh smoke
```

Kontynuuj po powodzeniu. Przy niezmienionej konfiguracji smoke rozpozna ukończone etapy.

## 1. Długie zadania przez SSH

Poniższą funkcję zdefiniuj w bieżącym Bash na PC po każdym połączeniu. Każde wywołanie startuje jedno zadanie w tle. Poczekaj na plik .exit zawierający 0 i sprawdź artefakty przed kolejnym poleceniem. Nie wklejaj wszystkich etapów naraz. Nie używaj trybu all, bo pomija walidacje między etapami.

```bash
flip_pc_job() {
    local label="$1" job
    shift
    mkdir -p "$FLIP_ROOT/jobs" || return 1
    job=$(mktemp -d "$FLIP_ROOT/jobs/${label}.XXXXXX") || return 1
    nohup bash -c '
        job=$1
        shift
        "$@"
        rc=$?
        echo "$rc" > "$job/.exit.tmp"
        mv "$job/.exit.tmp" "$job/.exit"
        exit "$rc"
    ' bash "$job" "$@" >"$job/output.log" 2>&1 </dev/null &
    echo "$!" > "$job/pid"
    echo "$job"
}
```

Zanotuj wydrukowaną ścieżkę. Do monitorowania ostatniego zadania użyj poniższego bloku. Przy kilku wpisach sprawdź właściwy katalog, szczególnie po ponownym połączeniu. Zerwanie SSH nie wyłącza zadania nohup, ale wyłączenie PC lub WSL je przerwie.

```bash
job=$(ls -dt "$FLIP_ROOT"/jobs/*/ | head -1)
echo "$job"
tail -20 "$job/output.log"
if test -f "$job/.exit"; then cat "$job/.exit"; else ps -p "$(cat "$job/pid")" -o pid,etime,args; fi
bash training/run_flip.sh status
```

Po błędzie sprawdź log i usuń przyczynę. Jeśli proces zniknął bez .exit, zweryfikuj procesy potomne i pliki. Ponów tę samą komendę treningową z tym samym katalogiem i NENV. Trener wznawia z checkpointu, a ukończony etap pomija. Walidacja zaczyna się od początku i zastępuje raport o tej samej nazwie. Nie kasuj checkpointów i nie podmieniaj modelu finalnego modelem best_model.

## 2. Kolejność zadań

Każdy wiersz to oddzielne zadanie. Uruchom następny dopiero po zakończeniu poprzedniego. Po walidacji zastosuj kryteria z sekcji 3. Wszystkie porównania wykonuj na tym samym PC. Wariant normal używa opóźnienia 0, stress w tej serii ma opóźnienie 1 i zwiększone zakłócenia. Porównuj modele w tym samym wariancie.

| Krok | Polecenie na PC | Co sprawdzić |
|---|---|---|
| 1 | `flip_pc_job base-normal bash training/validate_flip.sh base normal` | Punkt odniesienia P85GL, 600 epizodów |
| 2 | `flip_pc_job A-train bash training/run_flip.sh A` | +6 mln kroków, nowe starty i 20% oryginalnych |
| 3 | `flip_pc_job A-normal bash training/validate_flip.sh A normal` | A względem base, szczególnie 20 cm i zapominanie startu treningowego |
| 4 | `flip_pc_job B-train bash training/run_flip.sh B` | +16 mln, jakość nacisku |
| 5 | `flip_pc_job B-normal bash training/validate_flip.sh B normal` | B względem A, zwłaszcza B4, oparcie chwytaka i ruch boczny |
| 6 | `flip_pc_job C-train bash training/run_flip.sh C` | +12 mln, ograniczenie oscylacji |
| 7 | `flip_pc_job C-normal bash training/validate_flip.sh C normal` | C względem B, zwłaszcza B3, odejścia i ponowienia |
| 8 | `flip_pc_job C-stress env DELAY=1 bash training/validate_flip.sh C stress` | Punkt odniesienia dla D |
| 9 | `flip_pc_job D-train bash training/run_flip.sh D` | +16 mln, losowanie silniejszych zakłóceń |
| 10 | `flip_pc_job D-normal bash training/validate_flip.sh D normal` | D względem C i base w standardowych warunkach |
| 11 | `flip_pc_job D-stress env DELAY=1 bash training/validate_flip.sh D stress` | D względem C przy zakłóceniach |
| 12 | `flip_pc_job base-stress env DELAY=1 bash training/validate_flip.sh base stress` | Odporność oryginalnego P85GL |

Budżet wynosi łącznie 50 mln dodatkowych kroków PPO z zaokrągleniem do partii po 16 384 kroki. Każdy etap pobiera ppo_board_final.zip poprzednika. A zaczyna z models/arm_p85gl.zip. Po treningu sprawdź model i liczbę kroków. Wstaw bieżącą literę w STAGE.

```bash
STAGE=A "$PY" - <<'PY'
import os, yaml
from pathlib import Path
from training.flip_train import steps
s = os.environ['STAGE']
p = Path(os.environ['FLIP_ROOT'])/'train'/s
target = yaml.safe_load((p/f'flip_{s}.yaml').read_text())['target_step']
actual = steps(p/'ppo_board_final.zip')
print(s, actual, target)
assert actual >= target
PY
```

## 3. Ocena i decyzje

Raporty są w `logs/flip_abcd/results/<model>_<tryb>_<pierwsze ziarno>_<N>_d<opóźnienie>.csv`. Obok leży JSONL z próbami. Przykład kontroli dla A:

```bash
out="$FLIP_ROOT/results/A_normal_13000_100_d0"
wc -l "$out.csv" "$out.jsonl"
head -1 "$out.csv"
grep ',all,' "$out.csv"
```

- Oczekuj 600 rekordów epizodów i 36 wierszy danych CSV plus nagłówek. Każda wysokość 0,20 / 0,40 / 0,62 m ma dwa starty po 100 ziaren. Skrypt raportujący kontroluje kompletność i zgodność geometrii par. Nie sumuj liczb epizodów z wierszy poszczególnych przycisków.
- Porównaj po wysokości i profilu sukces 5/5, force_trip, kontakty ze Spotem, naruszenia na modelowanym powrocie, retry i medianę kroków. Sprawdź także pierwotny start dla każdej wysokości. Przeanalizuj B0–B4 osobno. Dla B sprawdź udział palców, promień nacisku, kąt, drogę boczną i odsetek prób z podparciem. Dla C oceń odejścia na próbę i koszty nieudanych prób. Mediany nacisku dotyczą udanych wciśnięć. Kontakt palca nie dowodzi kontaktu wyłącznie końcówką.
- Jeżeli pojawi się regresja bezpieczeństwa, istotny spadek skuteczności lub podejrzenie błędu metryk, odtwórz problematyczne ziarna i opisz je przed dalszym treningiem. Przy nierozstrzygniętej regresji zatrzymaj łańcuch i przedstaw wyniki użytkownikowi. Nie zmieniaj limitów siły ani wag nagrody po cichu. Bez regresji kontynuuj kolejny etap. Nie zakładaj z góry, że D będzie najlepszy.
- Po każdym etapie zapisz krótkie podsumowanie w `logs/flip_abcd/REPORT.md` na PC. Podaj model rodzica, liczbę kroków, ścieżki wyników, tabelę porównawczą, anomalie i decyzję. Raportuj postęp użytkownikowi. Kroki symulacji nie mierzą czasu całej rzeczywistej sekwencji.

## 4. Ocena końcowa

Po wyborze najlepszego kandydata z A–D porównaj go z base na odłożonych ziarnach 14000–14099. Ustaw BEST na wybraną literę. Jak wcześniej, odczekaj zakończenie każdego zadania.

1. `BEST=B` — przykład przypisania, zmień zgodnie z wynikami.
2. `flip_pc_job final-base env FIRST=14000 bash training/validate_flip.sh base normal`
3. `flip_pc_job final-best env FIRST=14000 bash training/validate_flip.sh "$BEST" normal`
4. `flip_pc_job final-base-stress env FIRST=14000 DELAY=1 bash training/validate_flip.sh base stress`
5. `flip_pc_job final-best-stress env FIRST=14000 DELAY=1 bash training/validate_flip.sh "$BEST" stress`

Zostaw wszystkie modele, konfiguracje, CSV, JSONL i raport na PC. W podsumowaniu wskaż najlepszy checkpoint, ewentualne przewagi modelu bazowego i pozostałe ryzyka dla każdej wysokości. Nie wdrażaj modelu do mostu.
