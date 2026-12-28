# Dokumentacja projektu: Uczenie ze wzmocnieniem manipulatora Kinova Gen3 — zadanie ButtonBoard (omniboard) w pipeline sim2real

Stan na 28.12.2026. Dokument roboczy pod pracę inżynierską — zawiera opis środowiska,
decyzje projektowe z uzasadnieniami, przebieg eksperymentów oraz napotkane problemy
techniczne wraz z rozwiązaniami.

Skrót po angielsku pod pisanie pracy (wyniki z warunkami, wyniki negatywne, lekcje,
otwarte wątki): `docs/thesis_notes_en.md`. Przy istotnych zmianach aktualizować oba pliki.

Pliki wycofane z repozytorium 2026-10-19 (zostają w historii gita i lokalnie w `archive/`):
stary most Webotsa (`ros2_bridge/obs.py`, `policy_bridge.py`, `diag_ik_*.py`), moduł
`supervisor/` z `training/eval_supervisor.py` (wersja 7DOF, rozdz. 5.2), zadania poboczne
(ButtonPress, CylinderInspection, `eval/demo.py`), nieużywane siatki i XML-e, configi biegów
nigdy nieuruchomionych oraz zrzuty ekranu bez odwołań w tekście.

---

## 1. Cel projektu

Wytrenowanie w symulacji (robosuite/MuJoCo) polityki sterowania ramieniem Kinova Gen3
zamontowanym na robocie kroczącym Boston Dynamics Spot, realizującej zadanie z zawodów
RoboCup Rescue: **wciśnięcie 5 przycisków Emergency Stop rozmieszczonych na panelu
"omniboard"** (krzyż ze skośnymi ścianami), z założeniem późniejszego przeniesienia
polityki na prawdziwego robota (sim2real).

Kluczowe założenie architektury sim2real: polityka RL widzi **wyłącznie wielkości
odtwarzalne na prawdziwym sprzęcie** (rozdz. 5).

## 2. Stack technologiczny

| Komponent | Wersja | Rola |
|---|---|---|
| robosuite | 1.5.1 | framework środowisk manipulacyjnych nad MuJoCo |
| MuJoCo | 3.3.7 | silnik fizyki |
| stable-baselines3 | 2.3.2 | implementacja PPO |
| gymnasium | 0.29.1 | interfejs środowiska |
| PyTorch | 2.12 (CUDA) | sieci neuronowe |
| numpy | 1.26.4 | |
| Python | 3.10 (conda env `robosuite`) | |

Sprzęt treningowy: laptop Legion, i7-9750H (6 rdzeni / 12 wątków), RTX 2060, 15 GB RAM.

## 3. Struktura projektu

```
robosuite/
├── envs/
│   ├── button_board.py          # ButtonBoardEnv — środowisko zadania (główne)
│   ├── button_press.py          # ButtonPressEnv — 1 przycisk na stole (etap pośredni)
│   └── cylinder_inspection.py   # CylinderInspectionEnv (inne zadanie)
├── objects/
│   ├── button_object.py         # ButtonObject — przycisk E-Stop (MujocoXMLObject)
│   └── custom_objects.py        # OmniBoardObject, linearboardObject
├── my_assets/objects/
│   ├── xml/button.xml, omniboard.xml, ...
│   └── meshes/Omniboard.stl, "Emergency stop.stl", ...
├── training/
│   ├── train_board.py           # trening PPO (argparse + YAML, SubprocVecEnv)
│   ├── watch_board.py           # wizualizacja polityki (okno na żywo / --record mp4)
│   └── configs/ppo_board.yaml   # hiperparametry
├── logs/                        # checkpointy, eval, tensorboard, stdout
└── docs/project_documentation_pl.md
```

## 4. Środowisko symulacyjne `ButtonBoardEnv`

### 4.1. Scena

- Robot: **Kinova3 + gripper Robotiq 85**, baza podniesiona na wysokość
  `KINOVA_BASE_Z = 0.65 m` (korpus Spota ~0.5 m + mocowanie ~0.15 m). Robot stoi
  w origin, patrzy w +X.
- Ściana w `x = WALL_X = 0.50 m` (wizualna), na niej **omniboard**.
- Kontroler: composite **BASIC** robosuite → efektywnie OSC_POSE; akcja 7D:
  6 delt pozy końcówki (pozycja + orientacja) + 1 DOF chwytaka, zakres [-1, 1].
- Częstotliwość sterowania: 20 Hz, horyzont epizodu: 1000 kroków (50 s).

### 4.2. Omniboard — geometria (odtworzona z mesha i zdjęcia z RoboCup)

Mesh `Omniboard.stl`: krzyż **320×320×80 mm** (ramiona szerokie 80 mm), bryła
**zwęża się** od dużej ściany tylnej do małej frontowej; ramiona kończą się
**skosami 45°**. Montaż: duża ściana przylega do muru, mała frontowa skierowana
do robota.

Rozmieszczenie przycisków (klucz do zadania — na podstawie zdjęcia z RoboCup):
- **btn0**: mała ściana frontowa, oś wciskania prosto w mur (world +X),
- **btn1–btn4** (góra/prawo/dół/lewo): na **skośnych ścianach 45°** ramion — każdy
  wciskany z innego kierunku (stąd nazwa "omni"). Środki skosów: 120 mm od środka
  krzyża, 40 mm przed murem.

Implementacja: tabela `BUTTON_FACES = [(offset_środka_ściany, normalna_ściany), ...]`
(układ świata); kwaterniony przycisków liczone z normalnych
(`_face_quat`: konstrukcja bazy ortonormalnej z osią Z = normalna).

Kolizja boardu: **ten sam mesh** (MuJoCo używa otoczki wypukłej — płaszczyzny skosów
i frontu leżą na otoczce, więc przyciski stykają się z nimi dokładnie).

### 4.3. Model fizyczny przycisku (`button.xml`)

- Obudowa (statyczna): żółty box 66×66×40 mm.
- Grzybek (ruchomy): czerwony walec Ø44×24 mm na szyjce, na **przegubie
  pryzmatycznym** wzdłuż osi przycisku:
  - skok: 15 mm (`range="0 0.015"`),
  - sprężyna: k = 500 N/m, tłumienie 20, tarcie 1,
  - **próg aktywacji: 12 mm** wciśnięcia (`ACTIVATION_DEPTH = 0.012`),
  - siła pełnego wciśnięcia: F = k·x = 500·0.012 = **6 N** (realistyczna dla E-Stopa).
  > **SPROSTOWANIE (6.33, 2026-09-14):** określenie „realistyczna" nie miało źródła.
  > Karta katalogowa E-stopu: **25 N przy skoku 5 mm**. Skok 15 mm, 500 N/m i próg
  > 12 mm były arbitralnym wyborem projektowym.
- Maski kolizji: obudowa `contype=2/conaffinity=1`, grzybek `4/1` — **nie kolidują
  ze sobą** (grzybek konstrukcyjnie wsuwa się w obudowę), oba kolidują z robotem (1/1).

### 4.4. Przestrzeń obserwacji (wersja sim2real, od 2026-07-06)

Wszystkie obserwacje są **odtwarzalne na prawdziwym robocie** — tabela mapowania:

| Obserwacja | Wymiar | Źródło w symulacji | Źródło na sprzęcie |
|---|---|---|---|
| propriocepcja (kąty, prędkości, poza EEF, stan chwytaka) | ~40 | MuJoCo | enkodery + kinematyka Kinovy |
| `target_relative_pos` | 3 | prawda + szum percepcji | percepcja (poza boardu) − kinematyka |
| `target_distance` | 1 | norma powyższego | j.w. |
| `target_onehot` | 5 | maszyna stanów env | maszyna stanów nadzorcy |
| `target_press_axis` | 3 | normalna ściany + szum | z estymowanej pozy boardu |
| `eef_align_with_target` | 1 | kąt oś EEF ↔ oś celu | kinematyka + poza boardu |

**Usunięte świadomie**: `all_depressions` (wciśnięcia sprężyn wszystkich przycisków) —
przyciski na prawdziwym boardzie **nie są podłączone elektrycznie**, więc ta wielkość
jest nieobserwowalna. Detekcja wciśnięcia na sprzęcie: **siła na końcówce (estymowana
z momentów w stawach Kinovy) + głębokość dopchnięcia z kinematyki** (≥12 mm wzdłuż osi
od kontaktu) — dokładnie ten sam warunek co w symulacji, tylko mierzony po stronie robota.

### 4.5. Randomizacja domeny (domain randomization)

| Parametr | Wartość | Co symuluje |
|---|---|---|
| `board_pos_noise = 0.05` | ±5 cm YZ, per epizod | niepewność pozycji boardu / ustawienia Spota |
| `random_order = True` | losowa kolejność 5 przycisków | goal-conditioning — dowolna komenda operatora |
| `percep_pos_bias = 0.005` | ±5 mm, stały per epizod | błąd estymacji pozy boardu (np. AprilTag) |
| `percep_pos_noise = 0.002` | σ = 2 mm, per krok | szum pomiaru percepcji |
| `percep_axis_noise = 0.02` | perturbacja osi, per epizod | błąd orientacji estymowanej pozy |

Błąd percepcji ma strukturę **bias (per epizod) + szum (per krok)** — to wiernie oddaje
charakter błędu systemu wizyjnego (stała pomyłka estymacji pozy + drganie pomiaru).
Nagroda (rozdz. 4.6) liczona jest z **prawdziwego** stanu symulacji — nagroda istnieje
tylko w treningu, więc może być uprzywilejowana; szum dotyczy wyłącznie obserwacji polityki.

### 4.6. Funkcja nagrody — wersja 1 (z diagnozą wady)

```
r = exp(-8·d) + 0.5·exp(-3·θ) + 5·[wciśnięcie celu] + 20·[komplet] − 0.5·[kolizja z płytą]
r_norm = r / 46.5
```
gdzie d — odległość EEF od celu, θ — kąt osi EEF do osi wciskania celu.

**Zdiagnozowana wada (2026-07-07, po ~2.7M kroków treningu):** nagroda za *przebywanie*
blisko celu (~1.3 pkt/krok) w połączeniu z przeskokiem celu po wciśnięciu tworzy
**lokalne optimum "wiszenia"**: wciśnięcie daje +5 jednorazowo, ale przelot do następnego
przycisku (~0.2 m, ~40 kroków przy obniżonym approach) kosztuje ~35 pkt. Wciskanie jest
netto nieopłacalne → polityka uczy się dolatywać do pierwszego celu i wisieć przy nim
(obserwowane zachowanie: szybki dolot, potem chaotyczne ruchy z rzadkimi przypadkowymi
wciśnięciami; eval reward w plateau ~13–15 od 2.35M kroków).

**Poprawka — wersja 2 (wdrożona 2026-07-07):**

```
r = 10·(d_prev − d_curr)                     # potential-based shaping (postęp, nie obecność)
  + 0.05·exp(-8·d) + 0.05·exp(-3·θ)          # śladowy gradient gęsty
  + 25·[wciśnięcie celu] + 100·[komplet]     # bonusy dominujące
  − 0.5·[kolizja z płytą] − 0.01·‖a‖²        # kary
r_norm = r / 225 ;  epizod kończy się po sukcesie (bonus kompletu = nagroda terminalna)
```

Własności: wiszenie w miejscu daje ~0 (szaping płaci tylko za realny postęp; przeskok
celu po wciśnięciu nie generuje kary — potencjał resetowany przy zmianie celu),
wciskanie jest jednoznacznie opłacalne (+25 ≫ koszt przelotu ~0), terminacja po
sukcesie usuwa dochód z "dożywania" epizodu, kara akcji tłumi szarpanie (istotne też
dla sprzętu). Skala nagród nieporównywalna z v1: epizod losowej polityki ≈ 0÷−0.2,
pełny sukces ≈ +1.0.

### 4.7. Kryterium sukcesu i maszyna stanów

Zadanie sekwencyjne: env utrzymuje `_order` (permutacja przy `random_order=True`)
i `_current_idx`; cel bieżący eksponowany przez `target_onehot`. Wciśnięcie celu
(≥12 mm) przesuwa wskaźnik. Sukces = wszystkie 5 wciśnięte. Na sprzęcie identyczną
rolę pełni węzeł nadzorcy (rozdz. 5).

## 5. Koncepcja przeniesienia na sprzęt (sim2real)

```
[kamera] → percepcja: poza 6D omniboarda        (AprilTag — rekomendowane na start,
                                                 YOLO+depth — rozszerzenie)
        → pozycje i osie 5 przycisków z geometrii CAD (BUTTON_FACES)
        → [polityka PPO]: obs = propriocepcja + cel względny + oś + one-hot
        → delty OSC → kontroler Kinovy
[detekcja wciśnięcia]: siła z momentów stawów + głębokość z kinematyki (≥12 mm)
        → maszyna stanów nadzorcy przełącza cel (one-hot) na następny
```

Uzasadnienie wyboru percepcji:
- **AprilTag/ArUco**: jedna estymacja pozy 6D załatwia wszystkie przyciski (sztywna
  geometria), znane błędy (±mm/±1°) — dokładnie te, które symulujemy szumem percepcji;
  pipeline end-to-end osiągalny szybko.
- **YOLO + depth**: bez markerów (realistyczne zawodniczo), ale wymaga datasetu,
  kalibracji kamera–robot, i nadal dopasowania modelu boardu dla orientacji skosów.
  Sensowne jako rozdział porównawczy.
- End-to-end RL z obrazu: odrzucone (koszt treningu i kruchość transferu).

Przyciski niepodłączone elektrycznie → detekcja wciśnięcia wyłącznie po stronie robota
(siła+kinematyka). Dodatkowa weryfikacja wizyjna możliwa: prawdziwy E-Stop **zatrzaskuje
się** po wciśnięciu (grzybek zostaje ~10 mm niżej) — symulacja modeluje sprężynę powrotną,
co dla polityki jest bez różnicy (liczy się moment aktywacji).

### 5.1. Architektura nadzorcy (supervisor)

Zasada projektowa: **nadzorca na sprzęcie to dokładnie to, co w symulacji robi
`ButtonBoardEnv` poza fizyką**. Polityka jest tylko funkcją obs→akcja; maszynę
stanów celu, detekcję wciśnięć i budowanie obserwacji env „udaje" wewnętrznie —
na robocie realizuje je deterministyczny program. RL odpowiada wyłącznie za ruch,
nigdy za logikę zadania i bezpieczeństwo (nadzorca = audytowalna skorupa
bezpieczeństwa wokół wyuczonej polityki).

Jedna pętla o częstotliwości sterowania z symulacji (20 Hz, `control_freq`):

```
┌─ raz na start epizodu ──────────────────────────────────────┐
│ kamera → AprilTag → poza 6D boardu                          │
│ → pozycje spoczynkowe i osie 5 przycisków (tabela           │
│   BUTTON_FACES z env) → transformacja do bazy robota        │
└─────────────────────────────────────────────────────────────┘
┌─ co cykl (20 Hz) ───────────────────────────────────────────┐
│ 1. odczyt z Kinovy: stawy, poza EEF, estymata sily          │
│ 2. detektor wcisniecia aktualnego celu                      │
│ 3. maszyna stanow: wcisnieto? → nastepny cel / DONE         │
│ 4. budowa obs: identyczny wektor jak w sim                  │
│ 5. polityka.predict(obs) → 7-dim akcja                      │
│ 6. warstwa bezpieczenstwa → komenda kartezjanska (Kortex)   │
└─────────────────────────────────────────────────────────────┘
```

Klocki i ich odpowiedniki w środowisku symulacyjnym:

| Klocek na sprzęcie | Odpowiednik w `ButtonBoardEnv` |
|---|---|
| estymacja pozy boardu (AprilTag, raz/epizod) + geometria CAD | `_load_model` + `BUTTON_FACES`; błąd estymacji = `percep_pos_bias`, jitter re-estymacji = `percep_pos_noise` |
| detektor wciśnięcia (siła + kinematyka w TCP, debounce) | `ACTIVATION_DEPTH` + bramka `_finger_on_cap` (v2.2) |
| maszyna stanów: lista celów, indeks, DONE/TIMEOUT/FAULT | `_order`, `_current_idx`, `_pressed`, `_check_success` |
| budowa wektora obs (bit w bit jak w sim) | `_setup_observables` + `flatten_obs` |
| warstwa bezpieczeństwa (poza polityką) | brak — w sim zbędna, na sprzęcie obowiązkowa |

**Detektor wciśnięcia** — dwa warunki jednocześnie, utrzymane przez 3–5 kolejnych
cykli (debounce):
- *głębokość z kinematyki*: rzut (poza_EEF − pozycja_spoczynkowa_grzybka) na oś
  wciskania ≥ ~10–12 mm; pozycja spoczynkowa z pozy boardu + CAD, TCP skalibrowany
  na czubek **zamkniętych** palców (stąd wymuszenie zamkniętego grippera w v2.2),
- *siła wzdłuż osi*: Kortex API udostępnia estymatę zewnętrznego wrencha na
  narzędziu (`tool_external_wrench`, liczoną z momentów stawów — nie trzeba
  własnego J^T·τ); sprężyna 500 N/m × 12 mm ≈ 6 N → próg ~4–5 N.

To fizyczny odpowiednik bramki v2.2: wciśnięcie nadgarstkiem nie przejdzie przez
detektor (głębokość liczona w TCP się nie zgadza), więc symulacja musi odrzucać
dokładnie te same wciśnięcia — inaczej polityka trenuje na zachowaniach, których
nadzorca nigdy nie zaliczy.

**Budowa obserwacji** — najbardziej podatny na błędy element: wektor musi być
zgodny z symulacją co do porządku pól, układu współrzędnych (świat sim = baza
robota w (0, 0, 0.65), +X ku ścianie) i konwencji kwaternionów. Na sprzęcie NIE
dodaje się sztucznego szumu — realna percepcja szumi sama; szum w treningu był
po to, by polityka była na to odporna. Zadanie kalibracyjne przed wdrożeniem:
zmierzyć realny błąd AprilTag (np. dotknięcie przycisku ręcznie prowadzonym
robotem vs predykcja) i dopasować `percep_pos_bias`/`percep_pos_noise` w sim
do zmierzonych wartości (ew. krótki dotrening).

**Warstwa bezpieczeństwa** (poza polityką, nadrzędna): box przestrzeni roboczej
wokół boardu, limity prędkości/przyspieszeń po stronie kontrolera (filtr OSC
z symulacji nie przenosi się na sprzęt), próg siły → natychmiastowy stop,
fizyczny E-Stop operatora. Stany awaryjne maszyny: TIMEOUT (brak postępu →
powrót do pozycji domowej), FAULT (przekroczona siła → stop).

Zakres implementacji: jeden proces (Python + Kortex API lub node ROS2, zależnie
od stacku labu), szacunkowo 300–500 linii, z czego większość to detektor
i budowa obs. Testowalny bez robota: zamiast Kortexa podpina się symulację
(ten sam interfejs odczyt/komenda), co pozwala zweryfikować całą pętlę nadzorcy
przed pierwszym uruchomieniem na sprzęcie.

### 5.2. Implementacja nadzorcy i test akceptacyjny na SimIO (2026-07-19)

Nadzorca ZAIMPLEMENTOWANY jako moduł `supervisor/` (~550 linii):
`interfaces.py` (RobotIO — jedyna granica nadzorca↔sprzęt: odczyt stanu TCP/
siły + komenda kartezjańska), `sim_io.py` (ButtonBoardEnv w miejscu Kortexa,
siła zewnętrzna z kontaktów MuJoCo na palcach), `perception.py` (poza boardu
raz na epizod + CAD → pozycje/osie celów, szum jak w treningu),
`press_detector.py`, `state_machine.py` (sekwencja + RetryManager),
`obs_builder.py` (wektor obs w kolejności kluczy z treningu; część „object"
liczy nadzorca, proprio daje robot), `safety.py`, `loop.py` (pętla 20 Hz).
Test: `training/eval_supervisor.py` — polityka dostaje WYŁĄCZNIE obs
zbudowane przez nadzorcę; env służy za fizykę i za prawdę do oceny.

**Wyniki (100 sparowanych epizodów, v2.3 best @ 10M):**

| Konfiguracja | Sukcesy | Śr. czas sukcesu |
|---|---|---|
| Polityka bezpośrednio (referencja, rozdz. 6.3) | 85/100 | 22.9 s |
| Nadzorca, bez retry, horyzont 50 s | 84/100 | 24.4 s |
| Nadzorca + retry (timeout 20 s), horyzont 50 s | 86/100 | 25.0 s |
| **Nadzorca + retry, horyzont 75 s** | **92/100** | 27.3 s |

(final @ 12M analogicznie: 87 → 81 → **92/100** przy 75 s). Wnioski:
(1) **test akceptacyjny zaliczony** — pętla nadzorcy odtwarza wynik polityki
(84≈85) przy pełnej synchronizacji detektor↔fizyka (458=458 wciśnięć);
obs builder jest więc gotowy pod sprzęt. (2) **Retry działa i nic nie psuje**
(2 epizody uratowane, 0 straconych przy 50 s), a WSZYSTKIE pozostałe porażki
wykorzystywały pełny horyzont z aktywnym retry — są duszone czasem, nie
nieodwracalne; przy budżecie 75 s (na sprzęcie limitu nie ma) sukces rośnie
do **92 %** dla obu modeli. Retry: brak wciśnięcia przez 20 s → odjazd 12 cm
przed cel (P-regulator) → oddanie sterowania polityce.

**Odkrycia z fazy debugowania (istotne pod KortexIO):**
- **Siły wewnętrzne chwytaka**: zamknięte palce Robotiq dociskają się
  wzajemnie ~130 N — naiwna suma sił na palcach wyzwalała force-stop
  i zamrażała robota. Liczyć wyłącznie kontakty palec×otoczenie (dokładnie
  tak działa `tool_external_wrench` Kinovy).
- **Detekcja wciśnięcia z siły+kinematyki TCP jest NIEWYKONALNA dla stylu
  wciskania polityki v2.3** (zbadane na 8 epizodach śladów,
  `logs/board/detector_traces.npz`, 3 warianty reguł): polityka napiera na
  przycisk >20 N przez dziesiątki–setki kroków przed aktywacją (siła nie
  lokalizuje zdarzenia w czasie), dociska różnymi fragmentami palców z TCP
  do 10 cm od osi (głębokość absolutna: błąd ±37 mm), a skok grzybka nie
  przenosi się na ruch TCP (delta głębokości od kontaktu: pominięte
  23–33/36 wciśnięć). KONSEKWENCJA: na sprzęcie detekcją pierwszego wyboru
  staje się **zatrzask prawdziwego E-Stopa** (spadek siły po zatrzaśnięciu /
  weryfikacja wizyjna ~10 mm niżej — dawny „plan B"); w testach SimIO
  reprezentuje go `SimTruthDetector`. Docelowa poprawka treningowa:
  reward v2.4 z bramką centrowania TCP na osi przycisku („wykrywalny
  z konstrukcji" styl docisku).
- **Force-stop**: próg 25 N poprawny dla sprzętu (sprężyna ~6 N) masowo
  wyzwalał się w sim przy legalnych dociskach — siły kontaktowe MuJoCo
  (80–440 N) są nierealistyczne; progi siłowe trzeba stroić na sprzęcie,
  nie w symulacji.

## 6. Trening

### 6.1. Hiperparametry PPO (`ppo_board.yaml`)

| Parametr | Wartość |
|---|---|
| polityka | MlpPolicy, net_arch [256, 256], tanh |
| learning_rate | 3e-4 |
| n_steps | 2048 (per env) |
| batch_size | 64 |
| n_epochs | 10 |
| gamma / gae_lambda | 0.99 / 0.95 |
| clip_range | 0.2 |
| ent_coef | 0.005 |
| n_envs | 8 (SubprocVecEnv) |
| total_timesteps | 3M |
| horizon | 1000 |

### 6.2. Wydajność obliczeniowa (pomiary własne)

- Trening używa GPU (`Using cuda device`), ale **wąskim gardłem jest symulacja MuJoCo
  na CPU** (GPU ~1% przy MLP 256×256) — skalowanie przez liczbę równoległych środowisk.
- 4 envy: ~230–250 FPS chwilowo, ~130 FPS w długiej sesji.
- 8 envów: 346 FPS na starcie → **mediana 152 FPS** w wielogodzinnej sesji —
  **thermal throttling** laptopowego i7-9750H przy ciągłym obciążeniu wszystkich rdzeni.
- Praktyczny limit envów na 6C/12T: ~10 (MuJoCo = czyste obliczenia, hyperthreading
  daje ~20–30%; przy >10 workerach walka o rdzenie niweluje zysk). RAM: ~0.8 GB/proces.
- Realny czas 3M kroków na tej maszynie: **~5.5 h** (nie ~2 h z naiwnego przeliczenia
  szczytowego FPS — wniosek: szacować po ustabilizowanym FPS, nie po pierwszej iteracji).

### 6.3. Przebieg eksperymentów

| Run | Geometria | Obserwacje | Wynik | Wniosek |
|---|---|---|---|---|
| v1 (`logs/board_v1_flat_layout`) | **błędna**: 5 przycisków płasko na froncie | uprzywilejowane (all_depressions) | eval ~10.4–11.2 @ 2.5–3M | układ niezgodny z RoboCup — geometria odtworzona ze zdjęcia, restart |
| v2 (`logs/board_v2_privileged_obs`) | poprawna (krzyż + skosy 45°) | uprzywilejowane | eval 4.58 @ 100k (przerwany) | przejście na obs sim2real |
| v3 (`logs/board`, reward v1) | poprawna | **sim2real** (szum percepcji, bez all_depressions) | eval: 0.77@50k → 6.83@200k → **plateau 13–15 od 2.35M**; ~1/5 przycisków/epizod, ruchy chaotyczne | **wada rewardu — lokalne optimum wiszenia** (rozdz. 4.6); wymaga rewardu v2 |
| v4 (`logs/board`, reward v2) | poprawna | sim2real | **pierwsze pełne sukcesy**: 0% → ~50–70% @ 2.8–3M; best eval 0.739 @ 2.8M; krzywa nadal rośnie przy 3M | reward v2 usunął lokalne optimum; polityka niedotrenowana — kontynuować |

**Wyniki v4 — finalne (6M kroków = 3M od zera + 3M wznowienia):** krzywe uczenia
0–6M — `docs/img/v4_eval_curve.png` (odtworzone z eventów TensorBoard, run
`ppo_board_5`). Przebieg:
- 0–1.5M: nauka dolotu i celowania (reward rośnie od −0.16, zero sukcesów),
- ~1.55M: pierwsze pełne sukcesy (5/5 przycisków z terminacją),
- 3M: ~50–70% sukcesów, best eval 0.739 @ 2.8M; krzywa wciąż rośnie → wznowienie,
- 6M: **92% sukcesów średnio w ostatnich 10 ewaluacjach** (kilka ewaluacji 100%),
  best eval 0.961 @ 4.9M; średnia długość epizodu spadła z 1000 (horyzont) do ~450–550.

Test najlepszego modelu na 5 nagranych epizodach (`v4_final_6M.mp4`): **5/5 sukcesów**,
epizody 271–577 kroków (14–29 s), rewardy 0.93–0.98. Dla porównania model @ 2.8M
miał 3/5 i ~790 kroków/udany epizod — kontynuacja treningu dała i skuteczność,
i ~2× szybsze wykonanie.

Incydent: pierwsza próba wznowienia padła po ~98k kroków z `CUDA error: unspecified
launch failure` (niestabilność laptopowego GPU po ~8 h ciągłego obciążenia; nie błąd
kodu). Ponowne wznowienie z checkpointu 3M przeszło bez problemów — checkpointowanie
co 100k kroków okazało się kluczowym zabezpieczeniem.

Uwaga metodologiczna: wznowienie nadpisuje `evaluations.npz` (EvalCallback zaczyna
plik od nowa) — pełną historię ewaluacji trzymają eventy TensorBoard; przy wznowieniu
z `reset_num_timesteps=False` SB3 dopisuje do tego samego runu TB, więc krzywa jest
ciągła.

**Analiza porażek — 100 epizodów best_model @ 6M** (`logs/board/eval100.log`):
sukcesy 89/100, średni czas sukcesu 528 kroków (26 s). Porażki: 9× częściowy postęp
(2–4/5, zabrakło horyzontu — niegroźne), 1× utknięcie, 1× 0/5. **Kluczowe odkrycie:
96/100 epizodów miało kontakt ramienia z płytą** (śr. 17 kroków ≈ 0.85 s/epizod) —
kara kolizji −0.5 po normalizacji (0.002/krok) była pomijalna wobec bonusów i polityka
nauczyła się ją ignorować. W symulacji bez znaczenia, na sprzęcie niedopuszczalne
(szorowanie chwytakiem po panelu).

**Reward v2.1 (fine-tuning od checkpointu 6M, +2M kroków):**
- kara kolizji ×10: −5.0 (COLLISION_COST),
- nowa kara za ZMIANĘ akcji: −0.02·‖aₜ−aₜ₋₁‖² (ACTION_RATE_COST) — karze szarpanie,
  nie prędkość; wygładzenie trajektorii istotne dla sprzętu (przekładnie, odrzucane
  komendy przy skokowych deltach OSC).
Metoda: fine-tuning istniejącej polityki (nie trening od zera) — PPO jest on-policy,
funkcja wartości szybko adaptuje się do zmienionych kar.

**Wyniki fine-tuningu (6M → 8M kroków, reward v2.1)** — porównanie 100 epizodów
na model (`logs/board/eval100_compare.log`). Metodologia: obie serie startowały
z tego samego seeda globalnego, ale strumień losowości rozjeżdża się od 2. epizodu
(szum percepcji losowany per krok, a modele robią różną liczbę kroków) — czyli są
to dwie niezależne próby z tej samej dystrybucji warunków, nie parowanie
epizod-w-epizod. Przy n=100 i różnicy 87 vs 100 sukcesów wynik jest jednoznaczny
(test Fishera p ≈ 2·10⁻⁴). Do ściśle parowanych porównań (re-seed przed każdym
epizodem → epizod k ma identyczne warunki i sekwencję szumu dla każdego modelu)
służy `training/compare_models.py` (metryki, CSV, test Fishera).

| Metryka | v2 @ 6M | v2.1 @ 8M | zmiana |
|---|---|---|---|
| Sukcesy (5/5 przycisków) | 87 % | **100 %** | +13 pp |
| Średni czas sukcesu | 522 kroków (26 s) | **352 kroków (18 s)** | −33 % |
| Epizody z kontaktem z płytą | 95 % | 61 % | −34 pp |
| Średnio kroków kolizji / epizod | 15.8 | **2.4** | −85 % |
| Gładkość (śr. ‖Δa‖ / krok) | 3.22 | 3.15 | −2 % |

Wnioski: podniesienie kary kolizji do znaczącego poziomu wyeliminowało wyuczone
"szorowanie" po panelu (pozostały kontakt ~2 kroki/epizod to głównie moment samego
wciskania przycisku przy płycie), a usunięcie zbędnych kontaktów poprawiło też
niezawodność (100/100) i szybkość (−33 %). Kara za zmianę akcji miała marginalny
wpływ na surową metrykę ‖Δa‖ — szarpanie akcji na poziomie polityki jest w dużej
mierze filtrowane przez kontroler OSC; przy wdrożeniu sprzętowym i tak zalecane
jest dodatkowe ograniczenie prędkości/przyspieszeń po stronie kontrolera Kinovy.
Ostatnie 6 ewaluacji treningu: komplet 100 % sukcesów. Wideo: `v5_finetuned_8M.mp4`
(5/5, epizody 292–456 kroków).

**Reward v2.2 — bramka kontaktu palcowego (wdrożona 2026-07-18, trening w toku):**
obserwacja z wideo: model czasami wciska przyciski nie gripperem, lecz częścią
nadgarstkową od boku. Analiza kodu potwierdziła **drugi przypadek reward hackingu**:
bonus za wciśnięcie zależał wyłącznie od pozycji jointa przycisku (obojętne, co
go wgniata), a kara kolizji celowo omijała geomy przycisków — kontakt dowolnej
części robota z grzybkiem był darmowy. Kwantyfikacja (8 epizodów best_model @ 8M
w nowym env): kontakt nie-palcowy z przyciskami w **8/8 epizodów, śr. 138 kroków**
— nawyk znacznie powszechniejszy, niż sugerowało wideo.

Na sprzęcie to dyskwalifikujące z trzech powodów: (1) Kinova Gen3 ma moduł
wizyjny na nadgarstku — dokładnie w miejscu, którym polityka pcha; (2) detekcja
wciśnięcia zakłada kontakt w TCP — głębokość z kinematyki i siła z momentów
stawów (J^T·τ) liczone dla EEF są błędne przy kontakcie nadgarstkiem (inne ramię
dźwigni); (3) nadzorca przełączałby cele na podstawie fikcyjnych detekcji.

Zmiany (`envs/button_board.py`):
- **bramka na wciśnięcie**: aktywacja liczy się tylko przy jednoczesnym kontakcie
  geomu palca grippera (8 geomów z `important_geoms` Robotiq85) z grzybkiem celu —
  odwzorowuje detekcję nadzorcy na sprzęcie (siła/kinematyka w TCP nie zarejestruje
  wciśnięcia nadgarstkiem); bez kontaktu palcowego sekwencja NIE postępuje,
- **kara misuse**: kontakt nie-palcowej części robota z dowolnym przyciskiem
  karany jak kolizja z płytą (COLLISION_COST),
- **wymuszony zamknięty gripper**: `step()` nadpisuje 7. wymiar akcji na „zamknij"
  (wymiar akcji zostaje — checkpoint 8M pasuje do fine-tuningu); sztywny,
  dobrze zdefiniowany punkt kontaktu w palcach, zgodny z TCP.
Nowa metryka w `compare_models.py`: kroki misuse/epizod. Weryfikacja: test
negatywny (wgniecenie 20 mm bez kontaktu palców → brak zaliczenia), test
wymuszenia grippera, oraz 8 epizodów starego modelu w nowym env — **4/8 sukcesów**
(spadek ze 100 %: stary model częściowo polegał na wciskaniu nadgarstkiem;
wciśnięcia palcami są zaliczane poprawnie). Plan: fine-tuning od checkpointu 8M
(+2M kroków), ewaluacja 100 epizodów z metryką misuse.

**Wynik fine-tuningu v2.2 (2026-07-19): porażka — polityka nauczyła się unikać
przycisków.** Trening 8.03M → 10.04M kroków; ewaluacja deterministyczna
poprawiała się z −4.14 (stary model pod karą misuse) tylko do plateau ~−0.8,
epizody stale 1000 kroków. Porównanie 100 sparowanych epizodów (env v2.2):

| Metryka (100 epizodów, env v2.2) | v2.1 @ 8M | v2.2 best @ ~9.7M | v2.2 final @ 10M |
|---|---|---|---|
| Sukcesy 5/5 | **59/100** | 0/100 | 0/100 |
| Epizody z misuse / śr. kroki | 98/100 / 128.8 | 58/100 / 2.8 | 61/100 / 2.8 |
| Śr. kroki kolizji z płytą | 21.6 | 1.6 | 0.8 |
| Porażki z 0/5 wciśniętych | 7 | 60 | 60 |

Model oduczył się karanego kontaktu (misuse −98 %), ale razem z nim oduczył się
**wciskania w ogóle** (60 % epizodów kończy z 0/5). Diagnoza (5 epizodów starego
modelu z logowaniem par geomów): kara misuse odpalała się **podczas poprawnych
docisków palcami** — czubki zamkniętego Robotiq85 mają tuż za sobą wewnętrzne
knuckle i obudowę, które przy 12 mm skoku nieuchronnie muskają grzybek/bazę
(184 kroki misuse jednocześnie z palcem na grzybku celu; dominujące pary:
`inner_knuckle × cap/base`). Gradient „nie dotykaj przycisków wcale"
(−5/krok, gęsty) był silniejszy niż rzadki bonus +25 — wróciło optimum unikania
znane z rewardu v1, tym razem wywołane **nadmiarową karą**, nie brakiem nagrody.

**Reward v2.3 (wdrożony 2026-07-19): kara misuse zawężona do ogniw ramienia**
(`robot0_*`); kontakt chwytaka (knuckle, obudowa) z przyciskami jest wolny od
kary — towarzyszy poprawnym dociskom i jest bezpieczny na sprzęcie (to bramka
palcowa, nie kara, odwzorowuje detekcję TCP i ona zostaje bez zmian).
Weryfikacja na starym modelu (5 epizodów): kroki misuse 995 → 77, wyłącznie
pary `robot0_b_collision × btn0` (prawdziwe wciskanie nadgarstkiem przycisku
frontowego); nakładka misuse↔poprawny docisk 184 → 3 kroki. Fine-tuning
wznowiony od checkpointu v2.1 @ 8M (+2M kroków). Artefakty nieudanego
przebiegu: `logs/board_v22_failed_misuse/`.

**Wynik fine-tuningu v2.3 (2026-07-19, 8M → 10M):** ewaluacje treningowe rosły
przez cały przebieg (−1.44 na starcie → ~+0.3–0.6 w końcówce, max 0.611) —
w przeciwieństwie do płaskiego plateau v2.2. Porównanie 100 sparowanych
epizodów (env v2.3, `eval100_v23.log/csv`):

| Metryka (100 epizodów, env v2.3) | v2.1 @ 8M | **v2.3 best (~10M)** | v2.3 final @ 10M |
|---|---|---|---|
| Sukcesy 5/5 | 59/100 | **85/100** | 78/100 |
| Średni czas sukcesu | 29.5 s | **22.9 s** | 25.1 s |
| Śr. kroki kolizji z płytą | 21.6 | **3.2** | 3.5 |
| Śr. kroki misuse (ramię×przycisk) | 17.4 | **4.3** | 3.5 |
| Porażki z 0/5 wciśniętych | 7 | 3 | 2 |

Fisher exact (sukcesy): stary vs best p ≈ 6.7·10⁻⁵, stary vs final p ≈ 5.9·10⁻³.

**Kontrola: trening od zera w env v2.3 (2026-07-20, 3M kroków):** 0/20
sukcesów, 0/5 przycisków w każdym epizodzie; najlepszy checkpoint ewaluacyjny
to polityka „nie rób nic" (śr. ‖Δa‖ = 0.02 — stanie w miejscu minimalizuje
kary przy braku odkrytego bonusu). Ilustruje to wartość transferu z linii
fine-tune: 2M kroków od checkpointu v2.1 daje 85 %, podczas gdy 3M od zera
nie odkrywa jeszcze wciskania (bramka palcowa zawęża eksplorację; historyczny
run v2 potrzebował ~6M w łatwiejszym env). Model: `ppo_board_scratch_3M.zip`;
uczciwe porównanie „scratch vs fine-tune" wymagałoby ~8–10M kroków.
Misuse starego modelu wg definicji v2.3 to 17.4 kroku/epizod (nie 128.8 — tamta
liczba obejmowała dozwolony teraz kontakt chwytaka); v2.3 redukuje go o 75 %
przy jednoczesnym wzroście sukcesów 59 → 85 i utrzymaniu niskich kolizji.
Model wciska więc przyciski zamkniętym chwytakiem od frontu, a sekwencja
postępuje wyłącznie po wciśnięciach zaliczonych bramką palcową — zachowanie
zgodne z detekcją sprzętową.

**Kontynuacja fine-tuningu do 12M (2026-07-19): plateau ~85–87 %.** Dalsze
+2M kroków nie dało istotnej poprawy (`eval100_v23_12M.log/csv`): best nowego
przebiegu 85/100 (czas 22.8 s), final 87/100 (25.7 s, ale kolizje 6.2 vs 3.2
kroku u best @ 10M) — różnice w granicach szumu. Ewaluacje treningowe
oscylowały na 0.3–0.6 bez trendu. Kluczowa obserwacja z analizy sparowanej
(identyczne warunki epizodów dzięki re-seedowaniu): best @ 10M i final @ 12M
mają tylko **2 wspólne porażki na 100 epizodów** — zbiory błędów niemal
rozłączne (13 vs 11 unikatowych), a hipotetyczna „wyrocznia" z obu polityk
osiągnęłaby 98/100. Wniosek: nie istnieją systematycznie „trudne" konfiguracje
(pozycja boardu × kolejność × szum percepcji); każda polityka ma własne,
losowo rozmieszczone słabe punkty, a porażki to timeouty w trakcie sekwencji
(0 × stuck, 0 × 0/5 u finala — model zawsze robi postęp). Praktyczne
implikacje: (1) dalszy fine-tuning w tej linii ma malejące zwroty — sensowną
alternatywą byłby świeży trening od zera z rewardem v2.3 (~10M kroków, ~20 h);
(2) na sprzęcie nadzorca może tanio podnieść skuteczność mechanizmem retry
(brak postępu przez N s → odjazd i ponowny dojazd do celu), skoro porażki
są przejściowe, a nie terminalne. Modele: `best_model_v23_10M.zip` (85 %,
najmniej kolizji — kandydat na sprzęt), `ppo_board_final.zip` @ 12M (87 %,
zawsze ≥1 przycisk — kandydat do wideo/statystyk).

Porównanie v2 vs v3 przy 100k kroków (4.58 vs 2.44) pokazuje **cenę realizmu
obserwacji**: szum percepcji i brak podglądu wciśnięć spowalniają zbieżność — to
oczekiwany koszt polityki zdolnej do transferu.

### 6.4. Scratch @ 8M porzucony; nowa wada v2.3 — brak gracji kontaktu (2026-07-20)

Kontynuacja treningu od zera do ~8M (uruchomiona ręcznie po wyniku 0/20 @ 3M,
rozdz. 6.3) **bez postępu** — polityka utknęła w tej samej degeneracji
(„nie rób nic", widoczne na `watch_board.py` jako nadgarstek kręcący się
w miejscu). Decyzja: scratch porzucony, zostajemy przy fine-tune v2.3.
Artefakty zarchiwizowane: `logs/board/checkpoints_scratch_3M_to_8M/`,
`ppo_board_scratch_8M.zip`, `best_model_scratch_8M.zip`; wskaźniki
`ppo_board_final.zip` i `best_model/best_model.zip` (nadpisane przez ten
przebieg) przywrócone do modelu `ppo_board_v23_12M.zip`.

Obserwacja przy oglądaniu modelu v2.3 (fine-tune): brak precyzji
w klikaniu — gripper obija się o przyciski z różnych stron zamiast podejść
czysto, a zamknięty chwytak w chwili kontaktu wygląda, jakby jeden szczęk był
dociśnięty aż do nadgarstka, zamiast spoczywać w pozycji, w której oba się
stykają. Na sprzęcie to ryzyko rozjustowania/uszkodzenia chwytaka Robotiq
i zarysowań obudowy przycisków przy powtarzalnych uderzeniach.

**Kwantyfikacja (6 epizodów, `ppo_board_v23_12M.zip`):**
- kontakty palca z przyciskiem INNYM niż aktualny cel: 512 kroków vs 1511
  kroków kontaktu z celem — **~25% kontaktów palcowych to obijanie się
  o niewłaściwy przycisk** po drodze do celu
  *[KOREKTA 2026-07-21: ta liczba okazała się artefaktem pomiaru — ~93%
  tych kroków to zalegający kontakt z dopiero-co-wciśniętym przyciskiem
  podczas odjazdu (cel przeskakuje na następny w kroku sukcesu), a nie
  obijanie; prawdziwe obijanie o niewciśnięte przyciski to ~2% kontaktów.
  Ten sam artefakt w definicji kary okazał się przyczyną zapaści
  fine-tune v2.4 — szczegóły rozdz. 6.5-6.6]*,
- prędkość EEF w chwili kontaktu palec–przycisk: do **1.0 m/s** (szybkie
  uderzenie, nie kontrolowane dosunięcie),
- asymetria stawów palców (`finger_joint`/`right_outer_knuckle_joint` vs
  sprzężone stawy wewnętrzne) >0.15 rad podczas kontaktu w **6/6 epizodów** —
  potwierdza obserwację wizualną: przy uderzeniu pod kątem miękki regulator
  pozycji siłowników (kp=20) przegrywa z siłą kontaktu i szczęki chwytaka
  rozjeżdżają się asymetrycznie zamiast trzymać zamkniętą pozycję.

**Diagnoza:** to bezpośredni efekt uboczny naprawy v2.3 — zwolnienie kontaktu
chwytaka z kary (konieczne, by cofnąć kolaps „unikaj wszystkiego" z v2.2)
usunęło WSZELKĄ zachętę do delikatności. Reward nagradza wyłącznie finalny
kontakt palca z grzybkiem celu; nic nie karze szybkiego, chaotycznego dojazdu
ani obijania się o przyciski po drodze.

**Proponowany reward v2.4 (niewdrożony, wymaga kolejnego fine-tuningu
~2M kroków):**
1. kara za kontakt palca z przyciskiem INNYM niż aktualny cel (analogia do
   kary misuse na ramieniu, ale dla chwytaka — celuje bezpośrednio
   w obijanie się o niewłaściwe przyciski),
2. kara za prędkość EEF w chwili kontaktu z jakimkolwiek przyciskiem powyżej
   progu (np. 0.15–0.2 m/s) — wymusza spowolnienie przed dotknięciem,
3. (opcjonalnie, taniej) zwiększenie wagi `eef_align_with_target` — silniejsza
   zachęta do prostopadłego podejścia od początku ruchu.
Asymetria stawów nie wymaga poprawki w kodzie — to oczekiwany skutek fizyki
kontaktu przy miękkim sterowaniu pozycją (kp=20) chwytaka Robotiq, ustąpi
naturalnie wraz ze spadkiem prędkości/częstości uderzeń po v2.4.

### 6.5. Reward v2.4 wdrożony i fine-tune 12M→15M: PORAŻKA (2026-07-21)

Wdrożono dokładnie propozycję z rozdz. 6.4 (`envs/button_board.py`):
`FINGER_MISUSE_COST=2.0` za kontakt palca z przyciskiem innym niż cel,
`CONTACT_SPEED_COST=5.0` za nadwyżkę prędkości EEF powyżej
`CONTACT_SPEED_THRESH=0.15` m/s w chwili JAKIEGOKOLWIEK kontaktu palec–
–przycisk, oraz podniesiono `DENSE_ALIGN_COEF` 0.05→0.15. Fine-tune od
`ppo_board_v23_12M.zip`, 3M kroków (12M→15M), ~4h, bez interwencji w trakcie.
Modele: `ppo_board_v24_3M.zip` (final), `best_model_v24_3M.zip` (best, checkpoint
z najwyższym eval reward w trakcie treningu).

**Porównanie sparowane, 100 epizodów, `compare_models.py`
(`eval100_v24_vs_v23.csv`):**

| model | sukces | śr. czas sukcesu | epizody z kolizją | kolizje/ep | epizody z misuse | misuse/ep |
|---|---|---|---|---|---|---|
| v2.3 best@10M | **85/100** | 487 kr. | 54/100 | 1.9 | 70/100 | 3.2 |
| v2.3 final@12M | **90/100** | 440 kr. | 72/100 | 4.8 | 54/100 | 5.1 |
| v2.4 best@3M | **70/100** | 523 kr. | 64/100 | 2.7 | 54/100 | 3.6 |
| v2.4 final@3M | **43/100** | 646 kr. | 44/100 | 3.2 | 48/100 | 3.4 |

Sukces spadł względem punktu startowego (v2.3 best@10M 85% → v2.4 best@3M
70%) i **pogarszał się dalej z kolejnymi krokami fine-tuningu w tym samym
przebiegu** (best@3M 70% → final@3M 43%) — to trend, nie szum: ten sam wzorzec
co w kolapsie v2.2 (rozdz. 6.3), tylko łagodniejszy (polityka nie przestała
naciskać całkowicie, ale coraz częściej rezygnuje z dokończenia sekwencji —
rozkład porażek wg liczby wciśniętych przycisków przesuwa się w stronę 0-1/5
w miarę treningu).

**Diagnostyka gracji kontaktu, 25 epizodów/model, ten sam seed
(`diag_contact_grace.py`, `diag_grace_v24_vs_v23.log`)** — sprawdza, czy
problem z rozdz. 6.4 (obijanie się o zły przycisk, wysoka prędkość kontaktu,
asymetria szczęk) w ogóle się poprawił:

| model | obijanie się (zły przycisk) | kontakty >0.15 m/s | asymetria szczęk >0.15 rad |
|---|---|---|---|
| v2.3 best@10M | 24.6% | 58.0% | 88.2% |
| v2.3 final@12M | 26.4% | 51.9% | 90.8% |
| v2.4 best@3M | 24.2% | 53.7% | 95.0% |
| v2.4 final@3M | 21.6% | 57.1% | 89.7% |

**Wszystkie trzy metryki nieodróżnialne od v2.3 w granicach szumu 25-epizodowej
próby** — v2.4 NIE poprawił gracji kontaktu, mimo spadku sukcesu o 15-47 pp.
*(Uwaga: kolumna "obijanie się" w tej tabeli jest liczona starą, wadliwą
definicją — obejmuje zalegający kontakt po sukcesie, patrz diagnoza niżej;
do porównań względnych między modelami nadaje się, bo wada jest wspólna,
ale wartości bezwzględne są ~13× zawyżone.)*

**Diagnoza przyczyny — pierwotna (2026-07-21 rano, NIEPEŁNA):**
`CONTACT_SPEED_COST` karał prędkość przy **każdym** kontakcie palec–przycisk,
łącznie z kontaktem z celem, więc karał też poprawne szybkie dociśnięcia.

**Diagnoza właściwa (2026-07-21, zweryfikowana empirycznie — rozdz. 6.6):**
główny mechanizm zapaści był inny i głębszy. Maszyna stanów przeskakuje cel
na następny przycisk **w tym samym kroku**, w którym pada bonus za wciśnięcie
— a palec jeszcze przez kilkanaście kroków dotyka dopiero-co-wciśniętego
grzybka podczas odjazdu. Ten zalegający kontakt liczył się jako "kontakt
z NIE-celem": pomiar na 8 epizodach v2.3 wykazał, że **~93% wszystkich kroków
"złego kontaktu" to właśnie ten artefakt** (156/168 kroków; prawdziwe
obijanie o niewciśnięte przyciski: 12 kroków, ~2% kontaktów). Skutek: kara
misuse + kara prędkości (odjazd jest szybki) odpalały się **natychmiast po
każdym udanym wciśnięciu**, systematycznie "skubiąc" bonus +25 — polityka
uczyła się, że wciskanie się nie opłaca, tym mocniej im dłużej trenowała
(85%→70%→43%). Ten sam mechanizm co kolaps v2.2 (kara sprzężona z zachowaniem
docelowym), tylko wolniejszy. To tłumaczy też, czemu metryki gracji się nie
zmieniły: sygnał kary prawie wcale nie dotyczył prawdziwego obijania.

**Decyzja: v2.4 odrzucony.** Model do sprzętu/nadzorcy: `ppo_board_v23_12M.zip`
(final@12M, 90% sukces) lub `best_model_v23_10M.zip` (85% sukces, mniej
kolizji). Backupy v2.4: `ppo_board_v24_3M.zip`, `best_model_v24_3M.zip`;
wideo: `video_v24_best3M.mp4`, `video_v24_final3M.mp4`; nowe narzędzie:
`training/diag_contact_grace.py`.

*Errata porządkowa: wcześniejsza wersja tego rozdziału twierdziła, że
wskaźniki live nie zostały nadpisane — nieprawda. Nocny trening v2.4 nadpisał
na końcu `ppo_board_final.zip` (zapis końcowy), a krótki wadliwy start v2.5
nadpisał `best_model/best_model.zip` (EvalCallback). Oba wykryte po hashach
md5 i przywrócone do `ppo_board_v23_12M.zip` 2026-07-21.*

### 6.6. Reward v2.5 — naprawa właściwej przyczyny i fine-tune (2026-07-21)

Pierwsza wersja v2.5 (uruchomiona rano 21.07) ograniczała jedynie karę
prędkości do kontaktu z nie-celem — czyli naprawiała diagnozę pierwotną,
ale NIE artefakt zalegającego kontaktu (kontakt z dopiero-co-wciśniętym
przyciskiem nadal liczył się jako "zły"). Trening z tą wersją zatrzymano po
~226k kroków (przebieg odrzucony; checkpointy zarchiwizowane w
`checkpoints_v24_v25buggy/` razem z checkpointami v2.4, kopia wadliwego
best: `best_model_v25buggy_226k.zip`).

**Weryfikacja empiryczna artefaktu** (8 epizodów `ppo_board_v23_12M.zip`,
seed 4242): 168 kroków "złego kontaktu", z czego 156 (92.9%) to kontakt
wyłącznie z już-wciśniętymi przyciskami (odjazd po sukcesie), 12 (7.1%) to
prawdziwe obijanie. Kara prędkości przy zaleganiu: 72 kroki; przy prawdziwym
obijaniu: 3 kroki. Wniosek: w v2.4 **96% kar prędkości przy "złym kontakcie"
było wymierzonych w poprawny odjazd po udanym wciśnięciu**.

**Ostateczna definicja v2.5** (`envs/button_board.py`): obie kary
(`FINGER_MISUSE_COST`, `CONTACT_SPEED_COST`) odpalają się wyłącznie przy
kontakcie palca z przyciskiem, który (a) nie jest bieżącym celem **i**
(b) nie został jeszcze wciśnięty. Zalegający kontakt po sukcesie oraz
poprawny docisk celu (nawet szybki) są wolne od kar — opodatkowanie
zachowania docelowego zawaliło już dwa fine-tune'y (v2.2, v2.4). Kontakt
celu pozostaje świadomie niekarany; ewentualna kara za prędkość dojazdu
do celu (strefa <3 cm przed kontaktem) to pomysł na v2.6, jeśli sam
sygnał anty-obijaniowy nie wystarczy.

Poprawiono też `training/diag_contact_grace.py`: metryka obijania liczy
teraz wyłącznie kontakt z niewciśniętym nie-celem, zaleganie raportowane
osobno. Skorygowany punkt odniesienia dla v2.3 (final@12M, 4 ep.):
obijanie 1.6% kontaktów, zaleganie 15.9%.

**Wyniki fine-tune v2.5 (12M→15M, 3M kroków, 2026-07-21).** Porównanie
sparowane 100 epizodów, seed 12345 — wprost porównywalne z tabelą w 6.5
(te same warunki epizodów):

| model | sukces | śr. czas sukcesu | kolizje kroki/ep | misuse kroki/ep |
|---|---|---|---|---|
| v2.3 final@12M (baza) | **90/100** | 440 kr. | 4.8 | 5.1 |
| v2.3 best@10M | 85/100 | 487 kr. | 1.9 | 3.2 |
| v2.4 best@3M | 70/100 | 523 kr. | 2.7 | 3.6 |
| **v2.5 best@3M** | **83/100** | 510 kr. | 6.8 | 6.7 |
| **v2.5 final@3M** | **61/100** | 597 kr. | 8.2 | 8.3 |

Diagnostyka gracji (poprawiona metryka, 25 epizodów, seed 55555,
`diag_grace_v25.log`): obijanie o niewciśnięty nie-cel v2.3 1.8% → v2.5 best
1.4% / final 3.6% (szum przy tak niskiej bazie); prędkość kontaktu
>0.15 m/s: 51.9% → 45.3% / 55.5%; asymetria szczęk: bez zmian (~90%).

**Wnioski:**
1. Naprawa artefaktu zadziałała *częściowo*: v2.5 best (83%) nie zapadł się
   jak v2.4 best (70%), ale nadal nie przebił bazy (90%), a final znowu
   degraduje względem best (61%, Fisher p=8.5e-4) — łagodniejszy, lecz ten
   sam trend spadkowy z czasem treningu. Kolizje i misuse ramienia wręcz
   wzrosły (4.8→6.8-8.2 kroków/ep).
2. Gracja kontaktu nie poprawiła się mierzalnie — co po korekcie metryki
   przestało dziwić: prawdziwe obijanie to zaledwie ~2% kontaktów, więc kara
   anty-obijaniowa niemal nie ma na czym pracować; a głównych składników
   "braku gracji" (szybki docisk CELU, asymetria szczęk przy uderzeniu) v2.5
   świadomie nie karze, bo opodatkowanie zachowania docelowego dwukrotnie
   zawaliło politykę.
3. **Decyzja: v2.5 odrzucony, KONIEC prób naprawy gracji przez reward
   (v2.2, v2.4, v2.5 — trzy porażki).** Wskaźniki live przywrócone do
   `ppo_board_v23_12M.zip` (zweryfikowane md5). Backupy: `ppo_board_v25_3M.zip`,
   `best_model_v25_3M.zip`; wideo `video_v25_best3M.mp4`/`video_v25_final3M.mp4`;
   `eval100_v25.csv`, `diag_grace_v25.log`.
4. **Rekomendowana droga dla gracji kontaktu: warstwa nadzorcy, nie reward.**
   `SafetyLayer` w module `supervisor/` już clipuje akcje — naturalne
   rozszerzenie to limit prędkości TCP w strefie przy tablicy (np. <5 cm od
   płaszczyzny przycisków), działający identycznie w symulacji i na sprzęcie,
   bez ryzyka psucia wytrenowanej polityki. To rozwiązanie sim2real-właściwe:
   chroni robota także wtedy, gdy polityka zachowa się nieprzewidzianie.

### 6.7. Robot uczelniany to Gen3 **6DOF** — integracja `Kinova3_6DOF` (2026-07-29)

Ustalenie: fizyczny robot na uczelni to Kinova Gen3 w wariancie **6DOF**,
podczas gdy stockowy `Kinova3` w robosuite (używany we wszystkich dotychczasowych
treningach) to wariant **7DOF**. Różnice istotne dla sim2real: inna kinematyka
(brak redundancji łokcia, zasięg ~0.89 m vs ~0.90 m), o jeden staw mniej
w obserwacjach proprio.

**Integracja (bez modyfikacji site-packages, wszystko w repo):**

- Model MJCF + meshe: `my_assets/robots/kinova3_6dof/` — zaadaptowane z
  [goldengeko/robosuite_training_examples](https://github.com/goldengeko/robosuite_training_examples)
  (inercje z oficjalnego opisu Kortex; momenty 39 Nm duże stawy / 9 Nm nadgarstek).
- Klasa robota: `envs/kinova3_6dof_robot.py`, rejestrowana w **runtime** przez
  metaklasę robosuite + `@register_robot_class("FixedBaseRobot")`; import
  w `envs/__init__.py`, więc działa też w workerach SubprocVecEnv.
- Wybór robota w treningu: klucz `robot` w configu YAML (domyślnie `Kinova3`).

**Poprawki względem repo źródłowego (obie zweryfikowane empirycznie):**

1. **Błąd `init_qpos` w repo:** autor skopiował pozę startową 7DOF obcinając
   ostatni element — ale w 6DOF stawy pochyłu to 2/3/5, a w 7DOF 2/4/6, więc
   zgięcie łokcia (1.89 rad) trafiało w staw obrotowy i ramię startowało
   wyprostowane w górę (EEF z=2.67 m, poza zasięgiem tablicy). Po remapie
   `[0, 0.65, -1.89, 0, -0.6, -π/2]` EEF startuje w [0.427, 0.00, 1.60] —
   niemal identycznie jak 7DOF ([0.433, -0.03, 1.61]).
2. Tłumienie stawów 0 → 0.1 (duże) / 0.01 (nadgarstek), jak w stockowym XML.
3. Parytet sceny: baza `RethinkMount` (nie `SpotFloating` z repo), gripper
   `Robotiq85Gripper` (nie Robotiq140) — jak dotychczas.

**Weryfikacja (smoke testy):** wszystkie przyciski w zasięgu (0.60–0.78 m od
bazy), serwo OSC dojeżdża porównywalnie do 7DOF (odchyłki tego samego rzędu
na tych samych przyciskach), fizyka stabilna (brak NaN, |qvel| ramienia
w normie), render sceny poprawny.

**Konsekwencje — WAŻNE:**

- Wymiar obserwacji spada ze **128 do 120**: joint_pos, joint_pos_cos,
  joint_pos_sin i joint_vel mają po 6 elementów zamiast 7 (4×1 = 8 mniej).
  **Wytrenowane modele (w tym `ppo_board_v23_12M`) są NIEkompatybilne
  z 6DOF** — wejście sieci ma inny wymiar, fine-tune wprost niemożliwy.
- Przestrzeń akcji bez zmian (OSC_POSE 6D delta + gripper = 7), reward i env
  robot-agnostyczne — zmiana sprowadza się do `robot: Kinova3_6DOF` w configu.
- Do decyzji: pełny retrening dla 6DOF (scratch z bramką palcową v2.3 wcześniej
  się nie udał — realistycznie kurikulum jak dla 7DOF: v2.1 → fine-tune v2.3,
  ~10M kroków, ~20 h) albo pozostanie przy 7DOF w symulacji ze świadomością
  różnicy kinematyki przy przejściu na sprzęt (nadzorca wysyła komendy
  kartezjańskie OSC, więc różnica DOF jest częściowo maskowana przez
  kontroler Kortex, ale zachowanie przy ograniczeniach stawów będzie inne).

### 6.8. Retrening 6DOF, etap 1 — pierwsza próba NIEUDANA i diagnoza (2026-07-30)

**Plan kurikulum** (decyzja: pełny retrening dla 6DOF): etap 1 = scratch bez
bramki palcowej (scratch z bramką padał do polityki „nie rób nic", rozdz. 6.4),
etap 2 = fine-tune z bramką (pełny reward v2.3). Configi:
`training/configs/ppo_board_6dof_s1.yaml` / `_s2.yaml`, artefakty w
`logs/board_6dof/` (odseparowane od 7DOF).

**Pierwsza próba etapu 1 (2026-07-29→30, 6M kroków, ~13 h): PORAŻKA.**
Przez całe 6M ani jednego sukcesu ewaluacji (długość zawsze 1000 = pełny
horyzont), reward ewaluacji −0.2…−2.7 bez trendu, „best model" z 700k kroków,
std polityki rosło do 1.6 (polityka coraz bardziej losowa — entropia rośnie,
bo nie ma czego eksploatować). Diagnostyka rolloutów: polityka **nigdy nie
zbliżała się poniżej 18–39 cm od celu**, 0 wciśnięć, 0 kolizji, akcje
niemal maksymalne (ep_rew ≈ czysty koszt akcji).

**Wykluczone przyczyny (testy A/B 6DOF vs 7DOF, identyczny kod):**

- Obserwacje: struktura i wartości poprawne (120 wymiarów, `target_relative_pos`
  zgodny z prawdą sim co do 1e-4; kolejność kluczy identyczna jak w 7DOF).
- Sterowanie OSC: skryptowany serwo dojeżdża 0.43 m → 0.044 m w 60 kroków;
  śledzenie pozycji przy jednoczesnych losowych akcjach rotacji **nie gorsze
  niż na 7DOF** (mediana błędu 0.035–0.041 m vs 0.035–0.064 m).
- Fizyczna wykonalność docisku: skryptowany docisk bez sterowania orientacją
  zatrzymuje się na kostkach palców 4.4 cm od grzybka **identycznie na obu
  robotach** — to ograniczenie prymitywnego testu, nie defekt 6DOF
  (wytrenowana polityka 7DOF dociska po nauczeniu orientacji nadgarstka).

**Właściwa przyczyna: reward nie był tym, w którym 7DOF uczył się od zera.**
Udany scratch 7DOF („v4", rozdz. 6.3) biegł z rewardem v2: `COLLISION_COST
0.5` (pomijalna) i bez `ACTION_RATE_COST`; kary 5.0 i 0.02 dołożył dopiero
fine-tune v2.1 na wytrenowanej polityce. Od v2.1 te wartości są jednak
wpisane w env na stałe — więc scratch 6DOF dostał je od pierwszego kroku.
Bilans dla eksploracji: pełny dolot do celu wart ~10·0.7/225 ≈ +0.031,
a **jeden krok kontaktu z tablicą kosztuje 5/225 ≈ −0.022** — losowe
macanie tablicy to dziesiątki takich kroków, więc funkcja wartości uczy się
„nie podchodź do tablicy" zanim eksploracja odkryje bonus +25 za wciśnięcie.
Stąd polityka wisząca w bezpiecznej odległości, bez kolizji i bez wciśnięć.
To samo zjawisko co przy scratchu z bramką palcową (rozdz. 6.4): **kara
(lub brak nagrody) sprzężona z zachowaniem wymaganym do odkrycia zadania
dusi eksplorację** — tym razem w wersji „kara za przedpole celu".

**Naprawa:** `collision_cost` i `action_rate_cost` sparametryzowane w
konstruktorze `ButtonBoardEnv` (domyślne 5.0/0.02 = v2.3 bez zmian;
regresja potwierdzona bit-w-bit na sparowanych epizodach v23_12M) i wpięte
w YAML. Etap 1 powtórzony od zera w warunkach v2: `collision_cost 0.5`,
`action_rate_cost 0.0`, bramka OFF. Kary wracają w etapie 2 razem z bramką
(jak w historii 7DOF: v2 → v2.1 → v2.3). Artefakty nieudanej próby:
`logs/board_6dof/s1_failed_v21_penalties/` (modele, log stdout, wideo
`video_s1_failed_final.mp4` — widać wiszenie z dala od tablicy).

### 6.9. Druga porażka etapu 1 i właściwa przyczyna: błąd modelu kolizji 6DOF (2026-07-30)

Powtórzony etap 1 (reward v2-like) nauczył się dolotu (2–3 cm od celu ~2.5M)
i wgniatania do ~5 mm, ale do 5.2M kroków nie zaliczył ani jednego wciśnięcia —
także po dołożeniu od 3.9M **shapingu głębokości** (`depress_shaping_k`,
potential-based `k·(depr_t − depr_{t−1})`, push płaci / hold 0 / release oddaje;
człon domyślnie wyłączony, regresja v2.3 bit-w-bit czysta).

**Diagnoza (sekwencja wykluczeń):**

1. IK bez kolizji sugerował, że pozy dociskowe są osiągalne — ale teleport do
   tych póz pokazał **przenikania** (IK ignorował kolizje).
2. Skan pozycji bazy (`base_x_offset`, nowy parametr env — sim2real: gdzie
   parkuje Spot) z IK świadomym kolizji: przysuwanie bazy POGARSZA osiągalność
   (ramię musi się ciaśniej składać). Obecne ustawienie (baza 0.50 m od ściany)
   jest optymalne — zostaje.
3. **WŁAŚCIWY BŁĄD:** w XML robota 6DOF z repo źródłowego tylko `base_collision`
   miał `conaffinity="0"`; pozostałe ogniwa miały domyślne `conaffinity=1`,
   podczas gdy konwencja robosuite (stockowy Kinova3) to `conaffinity="0"` na
   WSZYSTKICH collision geomach ramienia (wyłączenie samokolizji ogniw).
   Skutek: **permanentny fantomowy kontakt base×shoulder z penetracją
   −14.4 mm w każdej konfiguracji** — stała siła kontaktowa na barku przez
   cały dotychczasowy trening 6DOF. Po naprawie (conaffinity=0 na 6 geomach)
   błąd wyrównania osi narzędzia w teście serwo z orientacją spadł
   z ~13–14.5° do **2.1–2.4°** — fantomowa siła paraliżowała precyzję
   orientacji nadgarstka.
4. Analiza mechanizmu docisku (kontakty + render): w pełni osiowy docisk
   „szczypcami na wprost" jest **zablokowany geometrią chwytaka na obu
   robotach** — pręty palców (inner_finger) zamkniętego Robotiq85 są szersze
   niż grzybek i opierają się o pierścień przycisku/płytę skosu, zanim opuszki
   wcisną 12 mm (max ~0.5 mm). Wytrenowany 7DOF wciska **skośnie, narożnikiem
   opuszki** — technika wymagająca precyzyjnej kontroli nadgarstka, której
   6DOF z fantomową siłą nie mógł opanować.

**Weryfikacja transferu:** checkpoint 5.2M w naprawionej fizyce od razu
dojeżdża na 1.6–1.7 cm i wgniata **6.7–7.5 mm** (wcześniej sufit ~4.6 mm) —
4.5 mm od progu aktywacji. Trening wznowiony z 5.2M (+3M) na naprawionym
modelu; granica reżimów fizyki w krzywych: **5.2M kroków**.

### 6.10. Obniżenie progu aktywacji do 10 mm jako element kurikulum (2026-07-31)

Po naprawie XML (rozdz. 6.9) polityka systematycznie pogłębiała wciśnięcia:
4.6 mm (2.5M) → 7.5 mm (5.2M) → 10.1 mm (6.4M) → plateau 9.3–10.9 mm (7.6M),
techniką **skośnego docisku opuszką** (kontakt `*_fingertip_collision`, siły
na grzybku 6–22 N — sufit siły OSC to nie problem; 12 mm ≈ 6 N + tarcie).
Postęp zamarł 1–2 mm pod progiem, przez ~1.5M kroków bez ani jednego
zaliczonego wciśnięcia.

**Decyzja:** `activation_depth` sparametryzowane w env (domyślne 0.012 =
zgodność 7DOF/v2.3, regresja bit-w-bit czysta); dla 6DOF **0.010 m**
(2/3 skoku 15 mm). Uzasadnienie sim2real: 12 mm było arbitralnym wyborem
projektowym symulacji, realna głębokość aktywacji Omniboardu nie jest znana,
a na sprzęcie wciśnięcie wykrywa **elektrycznie nadzorca** — próg w sim
definiuje zadanie treningowe, nie prawdę sprzętową (do zmierzenia na
sprzęcie przy wdrożeniu). Weryfikacja: polityka @7.7M w env z progiem 10 mm
od razu zalicza 1–2/5 wciśnięć bez retreningu; próg odblokował uczenie
(pierwsze wciśnięcia w treningu ~8.5M). Granice reżimów w krzywych eval:
**5.2M** (naprawa fizyki), **7.7M** (próg 10 mm).

> **KOREKTA (2026-07-31, po pomiarach referencyjnych 7DOF).** Pierwotnie
> opisano tu próg 12 mm jako *fizycznie nieosiągalny* dla 6DOF, na podstawie
> baterii testów skryptowanego docisku (max 0.5 mm szczypcami osiowo, 6.7 mm
> celowaną opuszką). **Ta teza jest fałszywa** — wynikała z błędu metody:
> wszystkie skrypty wymuszały orientację narzędzia **wzdłuż osi przycisku**,
> a wytrenowana polityka 7DOF wciska pod kątem **86.5° do tej osi** (pomiar
> w chwili wciśnięcia btn3: oś narzędzia [0.64, −0.53, −0.55] vs oś przycisku
> [0.71, 0, 0.71]) — czyli zahacza krawędzią opuszki *prostopadle*, a nie
> dociska osiowo. Referencja 7DOF na wszystkich pięciu przyciskach:
> 12.2–16.1 mm, wciśnięcie w 55–182 krokach. Wniosek: 12 mm jest osiągalne,
> a właściwym ograniczeniem 6DOF było **nieopanowanie techniki**, nie
> geometria. Obniżenie progu do 10 mm pozostaje uzasadnione **jako element
> kurikulum** (odblokowało sygnał uczący) i jako parametr projektowy zadania,
> ale nie wolno go uzasadniać niewykonalnością fizyczną. Metodologiczna
> lekcja do pracy: *negatywny wynik testu skryptowanego nie dowodzi
> niewykonalności — dowodzi tylko, że testowana strategia jest zła.*

### 6.11. Wyniki etapu 1 (10.7M kroków): technika opanowana, sekwencja nie (2026-07-31)

Etap 1 zakończony na 10.7M kroków. Ewaluacja 50 epizodów (warunki treningowe,
DR + szum percepcji, próg 10 mm, `logs/board_6dof/eval50_s1_final.log`):

| metryka | wynik |
|---|---|
| pełne sukcesy 5/5 | **0/50** |
| rozkład wciśnięć na epizod | 0×: 20, 1×: 17, 2×: 8, 3×: 3, 4×: 2 |
| wciśnięcia per przycisk (50 ep.) | btn0: 14, btn1: 14, btn2: 10, btn3: **0**, btn4: 12 |
| mediana długości epizodu | 1000 (timeout) |

Polityka **umie wciskać** (76 wciśnięć w 50 epizodach, 2 epizody z 4/5), ale
jest zbyt wolna i zawodna, by domknąć sekwencję 5 przycisków w horyzoncie
1000 kroków. Wideo: `logs/board_6dof/video_s1_final_10.7M.mp4`.

**btn3 (dolny skos) — 0/50: dostęp jest, brakuje techniki.** Test dostępności
(IK celujący **opuszką palca**, bez wymogu orientacji osiowej, z kontrolą
penetracji) wykazał bezkolizyjne konfiguracje z opuszką na czapce dla
**wszystkich pięciu** przycisków (btn3: 0.0 mm od czapki, penetracja 0).
Skan wysokości tablicy (`BOARD_Z` 1.05–1.25 m) nie zmienia obrazu btn3 —
to nie jest problem ustawienia sceny. Ponieważ 7DOF wciska btn3 w 55 krokach
(rozdz. 6.10, korekta), przyczyną jest **niedouczenie**: polityka odkryła
technikę docisku dopiero ~8.5M i ma za sobą ~2 M kroków jej eksploatacji,
podczas gdy 7DOF potrzebował ~4.5M od pierwszych sukcesów do 87 %
(rozdz. 6.3). Decyzja: **kontynuacja etapu 1** (+3M, do ~13.7M) przed
przejściem do etapu 2 — fine-tuning z bramką palcową na polityce 0/50
byłby stratą czasu (bramka tylko zaostrza warunek zaliczenia).

### 6.12. Pomiar postępu 10.7M → 12.2M i horyzont jako element kurikulum (2026-07-31)

Kontynuacja etapu 1 nie dała pełnych sukcesów w ewaluacji treningowej, więc
zmierzono postęp bezpośrednio (20 sparowanych epizodów na model, te same
seedy, `scratchpad/eval_progress.py`):

| pomiar | 10.7M, horyzont 1000 | 12.2M, horyzont 1000 | 12.2M, horyzont 2000 |
|---|---|---|---|
| sukcesy 5/5 | 0/20 | 0/20 | 0/20 |
| wciśnięcia razem | 19 (0.95/ep) | **27 (1.35/ep)** | **37 (1.85/ep)** |
| epizody bez wciśnięcia | 8 | 4 | 4 |
| btn3 | 0 | **1** | 1 |
| mediana kroków/wciśnięcie | 175 | 182 | 225 |

Trend jest jednoznacznie dodatni: **+42 % wciśnięć na 1.5M kroków**, o połowę
mniej epizodów pustych i **pierwsze w historii wciśnięcie btn3** — co
domyka argumentację z rozdz. 6.11 (btn3 to niedouczenie, nie geometria).

**Wąskie gardło nie jest tam, gdzie wyglądało.** Mediana tempa (~180 kroków
na wciśnięcie) mieściłaby pięć przycisków w horyzoncie 1000 (5 × 180 = 900);
problemem jest **wariancja** — pojedyncze wciśnięcia zajmują od 27 do ~1200
kroków, więc jeden trudny przycisk zjada cały epizod. Stąd rozkład urywa się
na 4/5 i nigdy nie sięga kompletu.

**Konsekwencja dla uczenia (właściwa przyczyna zastoju):** polityka **nigdy
nie zaliczyła kompletu**, więc nigdy nie doświadczyła ani `COMPLETE_BONUS`
(+100 — największy pojedynczy składnik rewardu, 44 % maksimum epizodu), ani
terminacji po sukcesie. Uczy się wyłącznie z `PRESS_BONUS` (+25), czyli
optymalizuje „wciskaj cokolwiek", a nie „domknij sekwencję". Funkcja wartości
nie ma jak wycenić stanu „zostały 2 przyciski".

**Decyzja:** horyzont treningowy 1000 → **2000** jako kolejny element
kurikulum (`training/configs/ppo_board_6dof_s1_h2000.yaml`, wznowienie
z 12.41M, +4M). Uzasadnienie: przy horyzoncie 2000 ten sam model robi 1.85
zamiast 1.35 wciśnięć na epizod, więc szansa dojścia do kompletu — a tym
samym zamknięcia pętli kredytu na `COMPLETE_BONUS` — rośnie istotnie.
Po opanowaniu sekwencji horyzont wraca do 1000, żeby protokół ewaluacji
pozostał porównywalny z 7DOF (rozdz. 6.3).

### 6.13. Dlaczego 6DOF uczy się ~9× wolniej — audyt i restart od zera (2026-07-31)

> **KOREKTA (2026-08-02, rozdz. 6.15):** wniosek tego rozdziału — że różnicę
> tłumaczy manipulowalność Yoshikawy — jest **nieuprawniony**. Baza 7DOF
> była mierzona przy chwytaku swobodnym, 6DOF przy wymuszonym zamkniętym,
> a obie przy błędnej geometrii (baza o 0.91 m za wysoko, tablica na 1.20 m
> zamiast 60 cm, brak obrotu 45°). Porównanie nigdy nie było kontrolowane.

Po 16M kroków (~30 h) przebieg 6DOF osiągnął **39 sukcesów na 680 epizodów
(5.7 %)**, i to przy warunkach ułatwionych względem 7DOF (próg 10 mm zamiast
12, horyzont 2000 zamiast 1000), podczas gdy 7DOF w runie v4 miał pierwsze
sukcesy przy **1.55M** i 50–70 % przy 2.8–3M. Przeprowadzono pełny audyt
różnicy.

**Wykluczone (zmierzone, bez różnic):**

- hiperparametry PPO, domain randomization, szum percepcji — identyczne
  z `ppo_board.yaml` (run v4),
- kontroler: ten sam `OSC_POSE`, kp 150, damping_ratio 1,
- fizyka członów: masa ramienia 6.78 kg (6DOF) vs 7.82 kg (7DOF), aktuatory
  skonfigurowane tak samo,
- **osobliwości**: mediana liczby warunkowej jakobianu w pozach dociskowych
  14.8 (6DOF) vs 14.1 (7DOF) — praktycznie identyczna,
- **rozdęte `std` polityki** (do 30 przy 15.8M) — sprawdzono i **odrzucono
  jako przyczynę**: działający model 7DOF v23_12M (90/100) ma `std` średnio
  13.7, w tym 28.1 na jednej osi. Wysokie `std` jest normą w tym setupie
  (reward normalizowany /225 → małe gradienty, człon entropii dominuje),
  a ewaluacja jest deterministyczna, więc `std` jej nie dotyczy.

**Realna różnica kinematyczna:** manipulowalność Yoshikawy
`sqrt(det(J·Jᵀ))` w pozach przy tablicy wynosi średnio **0.0248 (6DOF)
vs 0.0423 (7DOF)** — 6DOF ma **1.7× mniejszą zdolność manipulacyjną**.
Dochodzi brak redundancji: 7DOF ma dla każdej pozy chwytaka ciągłą
1-wymiarową rodzinę konfiguracji (nullspace), 6DOF — kilka dyskretnych.
Dla eksploracji RL to fundamentalna różnica: 7DOF może dojść do celu
„z dowolnej strony", korygując konfigurację bez zmiany pozy narzędzia.
To wyjaśnia różnicę rzędu 2–3×, **nie 9×**.

**Reszta różnicy to skażenie przebiegu (błąd metodyczny):**

| zakres kroków | co było nie tak |
|---|---|
| 0 – 5.2M (33 %) | trening z **fantomowym kontaktem** base×shoulder (rozdz. 6.9) — polityka uczyła się kompensować siłę, która nie istnieje |
| @3.9M | doklejony `depress_shaping_k` |
| @7.7M | zmiana progu 12 → 10 mm |
| @12.4M | zmiana horyzontu 1000 → 2000 |

Każda poprawka trafiała na **już zdeformowaną politykę**, a środowisko było
niestacjonarne przez cały przebieg — najgorszy możliwy scenariusz dla RL
(funkcja wartości uczy się rozkładu, który zaraz przestaje obowiązywać).
Run v4 na 7DOF miał od kroku 0 warunki stałe.

**Decyzja: czysty scratch** (`training/configs/ppo_board_6dof_s1_clean.yaml`,
`logs/board_6dof/s1_clean/`) — wszystkie ustalenia od kroku 0 i stacjonarnie:
naprawiony XML, próg 10 mm, shaping głębokości, horyzont 2000, reward
v2-like, bramka OFF; hiperparametry celowo **niezmienione** względem v4
(lekcja: nie zmieniać wielu rzeczy naraz). Przebieg skażony zachowany
w `logs/board_6dof/s1_contaminated/` jako materiał porównawczy.

**Oczekiwanie:** 7DOF potrzebował 1.55M kroków do pierwszych sukcesów;
przy 1.7× gorszej manipulowalności szacunek dla 6DOF to 3–6M. Jeśli do
~6M nie będzie sukcesów, hipoteza „różnica jest tylko kinematyczna" upada
i trzeba szukać dalej.

### 6.14. Czysty scratch 6DOF domknięty (12M): diagnoza potwierdzona, ale sufit bez zmian (2026-08-02)

> **KOREKTA (rozdz. 6.15):** teza tego rozdziału, że problem btn3 to „realna
> własność zadania dla tej kinematyki", jest **fałszywa** — 7DOF trafia btn3
> 95/100 pod tym samym kodem. btn3 był najdalszym przyciskiem wyłącznie
> z powodu błędnej geometrii. Wyniki poniżej opisują zadanie, które nie
> odpowiada ani konfiguracji 7DOF, ani regulaminowi zawodów.

Przebieg `s1_clean` doprowadzony do **12.0M kroków** (ostatnie 5.7M w jednym
biegu, 15.2 h, średnio 104 kroki/s wliczając narzut ewaluacji co 50k).
Zakończony czysto, bez błędów; modele: `logs/board_6dof/s1_clean/best_model/`
(punkt 11.25) i `ppo_board_final.zip`.

**Ewaluacja końcowa** (`compare_models.py`, 100 epizodów parowanych,
horyzont 2000, próg 10 mm — czyli warunki *treningowe*, ułatwione):

| metryka | `best_model` | `ppo_board_final` |
|---|---|---|
| sukcesy (5/5) | **3/100** | **3/100** |
| średni czas sukcesu | 1382 kroków (69 s) | 1599 kroków (80 s) |
| epizody z kolizją | 92/100 | 86/100 |
| śr. kroków kolizji/epizod | 247.9 | 86.0 |
| epizody z misuse | 58/100 | 52/100 |
| stuck | 17/100 | 12/100 |
| porażki wg wciśniętych (0..4) | [20, 33, 25, 11, 8] | [27, 28, 19, 14, 9] |

Różnica best vs final nieistotna (Fisher exact, **p = 1.00**) — model
„najlepszy" wg rewardu eval nie jest lepszy zadaniowo, co przy 3 sukcesach
na 100 jest spodziewane (reward eval jest zdominowany przez shaping, nie
przez sukcesy).

**Wciśnięcia per przycisk** (kluczowa diagnoza):

| | btn0 | btn1 | btn2 | btn3 | btn4 |
|---|---|---|---|---|---|
| `best` | 38 | 32 | 42 | **15** | 36 |
| `final` | 40 | 34 | 41 | **8** | 36 |

Średnio **1.63 wciśnięcia na epizod** (best) przy 5 wymaganych. Problem
btn3 z rozdz. 6.11 **powtórzył się w przebiegu całkowicie czystym** —
to zamyka sprawę: nie był artefaktem skażenia, tylko realną własnością
zadania dla tej kinematyki.

**Porównanie trzech przebiegów:**

| przebieg | pierwszy sukces | wynik końcowy |
|---|---|---|
| 7DOF, run v4 → v2.3 | 1.55M | **90/100** |
| 6DOF skażony (`s1_contaminated`) | 13.46M | 39/680 = 5.7 % @16M |
| 6DOF czysty (`s1_clean`) | **5.7M** | 3/100 @12M |

**Wniosek — hipoteza potwierdzona tylko połowicznie.** Restart potwierdził
diagnozę z rozdz. 6.13 co do **tempa uczenia**: pierwszy sukces przyszedł
2.4× wcześniej (5.7M vs 13.46M) i trafił w prognozowane okno 3–6M. Ale
**sufit się nie podniósł** — oba przebiegi 6DOF stoją w okolicy 3–6 %,
przy czym wskaźnik z callbacku eval (34/1140 = 3.0 % na 6.35–12M, w tym
5.2 % w ostatnim 1M) potwierdza plateau od ~8.4M. Skażenie wyjaśniało
więc, *jak wolno* polityka się uczyła, a nie *dlaczego zatrzymuje się
tak nisko*. Przyczyna plateau pozostaje otwarta.

**Nowa obserwacja: kolizyjność.** 92/100 epizodów z kontaktem z płytą,
średnio 248 kroków na epizod (12 % długości epizodu). Przy `collision_cost
0.5` (reward v2-like, łagodny — świadomy wybór etapu 1) polityka nie ma
bodźca, by tablicy unikać; w skrajnym epizodzie 1485/2000 kroków to
docisk do płyty przy `||da||` 0.39 (polityka „parkuje" na tablicy).
Dla sim2real jest to istotniejsze niż sam success rate — patrz nagrania.

**Nagrania** (`docs/video/`, odtwarzalne przez `--seed`, parowanie jak
w `compare_models.py`):

- `6dof_s1_clean_12M_success.mp4` — seed 1307, pełne 5/5 w 1284 krokach, 2 kroki kolizji,
- `6dof_s1_clean_12M_fail_3of5.mp4` — seed 1238, typowa porażka 3/5,
- `6dof_s1_clean_12M_pressing_pathology.mp4` — seed 1235, docisk do tablicy (reward −33.2).

**Decyzja: etap 2 (fine-tune na warunki docelowe) WSTRZYMANY.** Config
`ppo_board_6dof_s2_target.yaml` (horyzont 1000, próg 12 mm) jest gotowy,
ale odpalanie go z polityki o 1.63 wciśnięcia/epizod oznaczałoby
jednoczesne **skrócenie budżetu epizodu o połowę** i **podniesienie progu
o 20 %** — przy prostej ekstrapolacji ok. 0.8 wciśnięcia/epizod, czyli
sukces bliski zeru. Warunkiem wejścia w etap 2 jest najpierw podniesienie
sufitu etapu 1.

### 6.15. Audyt geometrii i chwytaka: cztery usterki, które unieważniają wnioski 6.13–6.14 (2026-08-02)

Po domknięciu etapu 1 na 3/100 (rozdz. 6.14) przeprowadzono audyt środowiska
względem commitów, w których 7DOF **nauczył się zadania od zera**
(`94d3816`, `9f8b4dd` — reward v2, pierwsze 5/5 przy 1.55M).

**Co się zgadzało** (sprawdzone linia po linii): stałe rewardu
(`SHAPING_K` 10, `PRESS_BONUS` 25, `COMPLETE_BONUS` 100, `DENSE_COEF` 0.05,
`ACTION_COST` 0.01, `REWARD_NORM` 225), hiperparametry PPO
(`s1_clean.yaml` vs `ppo_board.yaml@9f8b4dd`), shaping potencjałowy,
terminacja po sukcesie, `_check_board_collision` (różnica: spacja).
Wykrywanie kolizji jest poprawne — kapturki to `btn*_cap_collision`,
filtr `"board" in g` łapie wyłącznie `omniboard_board_collision`, więc
wciskanie nigdy nie było liczone jako kolizja. Test regresji: model 7DOF
`ppo_board_v23_12M` daje pod obecnym kodem **87/100** (udokumentowane 90/100),
z rozbiciem per przycisk 93/96/96/**95**/93 — czyli **btn3 nie jest trudny
geometrycznie**, wbrew tezie z 6.11 i 6.14.

**Usterka 1 — `force_gripper_closed` narzucony od kroku 0.** Wprowadzony
commitem `7332a99` („now it gets points only for clicking with closed
gripper"), czyli **już po** udanym scratchu v4 — ten uczył się z chwytakiem
w pełni sterowanym przez politykę (w `9f8b4dd` nie ma metody `step()`).
`envs/button_board.py` nadpisuje `action[-1] = 1.0` co krok, a
`train_board.py` **nie przekazywał tej flagi**, więc żaden YAML nie mógł jej
wyłączyć. Pomiar A/B na modelu v4, 40 epizodów parowanych:

| warunki | sukcesy | wciśnięcia/epizod |
|---|---|---|
| chwytak wolny (jak w treningu v4) | **33/40 (82 %)** | 4.67 |
| chwytak wymuszony zamknięty | **20/40 (50 %)** | 3.60 |

Samo zaspawanie chwytaka odbiera **32 punkty procentowe** gotowej polityce;
średnia komenda chwytaka −0.263 pokazuje, że polityka aktywnie chce go
otwierać. U 7DOF restrykcję nałożono **fine-tunem na politykę, która już
umiała zadanie** (v4 → v2.1 → `7332a99` → v2.3, 90/100). Bieg 6DOF nałożył
ją od kroku 0, pomijając fazę łatwej eksploracji.

**Usterka 2 — baza ramienia o 0.91 m za wysoko.** `KINOVA_BASE_Z = 0.65`
z komentarzem „Spot body (~0.5m) + arm mount (~0.15m)" było podawane wprost
do `set_base_xpos()`, które ustawia **spód cokołu**, a nie bazę ramienia.
Cokół `RethinkMount` ma `bottom_offset = −0.912 m`, więc:

| `KINOVA_BASE_Z` | faktyczne `robot0_base` |
|---|---|
| 0.00 | 0.912 m |
| 0.65 | **1.562 m** |

Ramię stało na 1.56 m — nie na Spocie, tylko na Spocie postawionym na stole.

**Usterka 3 — tablica na 1.20 m zamiast 60 cm.** Regulamin RoboCup Rescue
League: „Omni may be mounted on the wall at 60 cm or floor"; 60 cm to
wysokość środka tablicy. W symulacji `BOARD_Z = 1.20`.

**Usterka 4 — brak obrotu tablicy o 45°.** W zawodach omniboard montuje się
„na rogu": przyciski leżą na przekątnych (góra-lewo / góra-prawo /
dół-lewo / dół-prawo), a nie w pionie i poziomie. `BUTTON_FACES` miało
układ krzyżowy.

**Skutek łączny dla geometrii** (przyciski względem bazy ramienia):

| | zamierzone | było w symulacji | po naprawie |
|---|---|---|---|
| baza ramienia | 0.65 m | 1.562 m | 0.65 m |
| środek tablicy | 0.60 m | 1.241 m | 0.60 m |
| przyciski wzgl. bazy | opasują bazę | **−0.48 … −0.16 m** | −0.16 … +0.06 m |
| odległość btn3 od bazy | — | **0.638 m (najdalej)** | 0.466 m |
| rozrzut odległości | — | 0.454–0.638 m | 0.370–0.466 m |

W starej geometrii btn3 był najdalszym przyciskiem **i** leżał na dolnym
ścięciu (ścianka patrzy w dół), więc ramię musiało sięgnąć najdalej w dół,
wejść pod przycisk i pchać do góry — najbardziej wykręcona poza z piątki.
Diagnostyka polityki 6DOF to potwierdza: przy btn3 podchodziła **najbliżej**
(mediana 14.3 mm) i spędzała **najwięcej kroków** (630), osiągając 9.0 mm
przy progu 10 mm. Po obrocie o 45° i sprowadzeniu tablicy na 60 cm
odległości są wyrównane (0.37–0.47 m), a btn3 przestaje być odstający.

To także tłumaczy, skąd wzięło się obniżenie progu 12 → 10 mm (rozdz. 6.10):
**nie było kurikulum, tylko obejściem złej geometrii.**

**Naprawa** (`envs/button_board.py`):

- `KINOVA_BASE_Z` jest teraz wysokością **bezwzględną**; `_load_model`
  koryguje ją o `robot_model.bottom_offset` (nie zaszyte 0.912),
- `BOARD_Z = 0.60`, `BOARD_ROLL_DEG = 45.0`; `BUTTON_FACES` liczone przez
  `_rolled_button_faces()`, a bryła tablicy dostaje **ten sam** obrót
  (`R = Rx(roll) @ Ry(−90°)`), więc przyciski zawsze leżą na swoich ściankach,
- `force_gripper_closed` i `base_x_offset` przekazywane z YAML,
- `base_x_offset` domyślnie **−0.10**: po sprowadzeniu tablicy poza domowa
  ramienia (TCP na x≈0.43) trafiała dokładnie w kapturki (x=0.423) i epizod
  startował z penetracją przycisków — polityka dostawała kontakt w kroku 0.
  Przy −0.10 jest **zero kontaktów startowych** dla 6DOF i 7DOF przy pełnej
  randomizacji (12 resetów),
- kamera `board_view` przekadrowana pod nową scenę.

Weryfikacja: baza 0.65, tablica 0.60, przyciski na przekątnych, zero
kontaktów przy resecie, wymiar obserwacji bez zmian (120), trening startuje
(266 kroków/s). Zrzuty: `docs/img/env_geometry_before.png`,
`env_geometry_after.png`, `env_geometry_fixed.png`.

**Konsekwencje dla wcześniejszych wniosków:**

- **Wszystkie wyniki 6DOF (6.8–6.14) dotyczą innego zadania** niż to, na
  którym mierzony był 7DOF, i innego niż zawody. Modele 6DOF wczytają się
  (obs 120 bez zmian), ale są bezwartościowe.
- **Teza z 6.13, że różnicę tłumaczy manipulowalność Yoshikawy, jest
  nieuprawniona** — baza 7DOF była mierzona przy wolnym chwytaku, a obie
  konfiguracje przy złej geometrii. Porównanie nigdy nie było kontrolowane.
- **Teza z 6.11/6.14, że btn3 to własność kinematyki 6DOF, jest fałszywa** —
  7DOF trafia btn3 95/100 pod tym samym kodem.

**Dalej:** `training/configs/ppo_board_6dof_v4like.yaml` — replikacja
warunków v4 (chwytak wolny, bramka OFF, próg **12 mm** nominalny, horyzont
1000, kolizja 0.5, bez shapingu głębokości) na poprawionej geometrii.
To jest kontrolowany eksperyment, którego brakowało w 6.13.

### 6.16. Bieg `v4like` na poprawionej geometrii: geometria naprawiona, wąskim gardłem próg głębokości (2026-08-03)

Pierwszy scratch po naprawach z rozdz. 6.15
(`ppo_board_6dof_v4like.yaml`): 6.01M kroków, 11.6 h, 144 kroki/s, czysty
exit. Warunki v4 (chwytak wolny, bramka OFF, **próg 12 mm**, horyzont 1000,
kolizja 0.5, `depress_shaping_k = 0`) na robocie 6DOF.

**Ewaluacja końcowa** (50 epizodów parowanych, horyzont 1000, chwytak wolny):

| | sukcesy | wciśnięcia/ep | kroków kolizji/ep | btn0/1/2/3/4 |
|---|---|---|---|---|
| `best`, próg 12 mm | 0/50 | 0.88 | 36.7 | 11/12/9/**2**/10 |
| `final`, próg 12 mm | 0/50 | 1.18 | 36.9 | 14/14/12/**10**/9 |
| `best`, próg 10 mm (kontrola) | 1/50 | 1.48 | 45.7 | 17/16/16/**9**/16 |

**Co naprawa geometrii faktycznie dała** (porównanie ze starym `s1_clean`
@12M, próg 10 mm, horyzont 2000 — 3/100, 1.63 wciśnięcia/ep, 248 kroków
kolizji/ep):

- **Problem btn3 zniknął.** Model finalny: 14/14/12/**10**/9 — btn3 w normie.
  Stary bieg: 15/100 przy 32–42 dla reszty. Potwierdza rozdz. 6.15: btn3
  był artefaktem geometrii, nie kinematyki 6DOF.
- **Kolizyjność ~7× niższa**: 36.7 vs 248 kroków/epizod. Dla sim2real
  istotniejsze niż sam success rate.
- **Efektywność wciśnięć ~1.8× wyższa**: 1.48 wciśnięcia na 1000 kroków
  wobec 1.63 na 2000 kroków (0.82/1000) — przy **połowie budżetu**
  treningowego (6M vs 12M).

**Czego nie osiągnięto i dlaczego.** Sukcesów ~0 (0/50 przy 12 mm, 1/50 przy
10 mm). Pomiary w trakcie biegu (12 epizodów, model `best`):

| krok | mediana głębokości | min. dystans TCP–cel | wciśnięcia/ep |
|---|---|---|---|
| 3M | 7.7 mm | 11.8 mm | 0.13 |
| 4M | 7.6 mm | 9.6 mm | 0.25 |

Polityka **dolatuje i dociska**, ale zatrzymuje się ~4 mm pod progiem, a
głębokość **nie drgnęła** między 3M a 4M (max 11.6 mm, 0/12 epizodów ≥12 mm).
Przy `depress_shaping_k = 0` próg jest funkcją **schodkową**: na odcinku
7.6 → 12 mm nie ma żadnego gradientu, więc nie ma po czym się wspinać.
7DOF radził sobie bez shapingu, bo dociskał 12–16 mm.

**Uwaga metodyczna — `best_model` bywa mylący.** Model finalny jest
**lepszy zadaniowo** od `best` (1.18 vs 0.88 wciśnięcia/ep; btn3 10 vs 2),
bo `EvalCallback` wybiera po rewardzie eval, który przy zerze sukcesów jest
zdominowany przez shaping i kary, nie przez wciśnięcia. Przy ocenie biegów
bez sukcesów trzeba patrzeć na oba modele.

**Pułapka pomiarowa (naprawiona).** `compare_models.py` i `watch_board.py`
budowały env bez `force_gripper_closed`, więc modele trenowane z **wolnym**
chwytakiem oceniano z **zaspawanym** — pomiar @2M dawał 0.07 zamiast 0.27
wciśnięcia/ep. Dodano flagę `--free-gripper`; ewaluacja wewnątrz treningu
(`EvalCallback`) była poprawna od początku, bo dziedziczy `env_kwargs`.

**Test wykonalności docisku — NIEROZSTRZYGAJĄCY.** Skryptowany docisk
(P-regulator na oś przycisku) osiągnął w nowej geometrii 3.8–6.3 mm przy
chwytaku zamkniętym i ~0 przy otwartym. Próba kontrolna **na starej
geometrii dała 3.4–9.9 mm**, czyli skrypt jest równie słaby w obu — nie
mówi nic o wykonalności 12 mm (ta sama pułapka co w rozdz. 6.10). Jedyny
użyteczny wniosek: **przy otwartym chwytaku TCP dochodzi na 1.3 mm do
kapturka bez żadnego wciśnięcia** — palce omijają grzybek bokami.

**Dalej:** `ppo_board_6dof_depress.yaml` — ten sam config z **jedną**
zmienioną zmienną (`depress_shaping_k` 0 → 400, wartość z `s1_clean`),
budżet 6M, żeby porównanie było kontrolowane. Shaping jest potencjałowy
i teleskopuje się; pełne 12 mm daje 4.8 wobec `PRESS_BONUS` 25 (~19 %).

> **Realizacja:** zamiast scratchu wykonano **fine-tune** z modelu `v4like`
> @6M (rozdz. 6.17). Polityka miała już to, co trudne (dolot, unikanie
> kolizji, docisk do 7.6 mm) — brakowało jej przyrostu na **jednej**
> wielkości i właśnie na nią shaping daje gradient. Scratch okazał się
> zbędny; `ppo_board_6dof_depress.yaml` pozostaje nieużyty.

### 6.17. Shaping głębokości domyka zadanie 6DOF: 0 → 80/100 (2026-08-04)

Bieg `ppo_board_6dof_depress_ft.yaml` — **jedyna** zmiana względem `v4like`
to `depress_shaping_k` 0 → 400. Wznowienie z `v4like/ppo_board_final.zip`
(nie `best_model` — patrz uwaga metodyczna w 6.16), w dwóch etapach:

| etap | zakres | budżet | czas |
|---|---|---|---|
| 1 | 6.00M → 8.29M | 2.29M kroków | ~4.5 h |
| 2 | 8.21M → 14.23M | 6.01M kroków | 11 h 07 min |

Etap 1 przerwano na życzenie prowadzącego; etap 2 wznowiono z checkpointu
`ppo_board_8212928_steps.zip` (utrata 77k kroków — checkpointy co 100k).

**Krzywa uczenia** (`EvalCallback`, 10 epizodów co 50k kroków; sukces =
epizod krótszy od horyzontu, bo środowisko terminuje po komplecie):

| odcinek | sukces | reward eval | dł. epizodu |
|---|---|---|---|
| 6.0–6.5M | 0 % | −0.029 | 1000 |
| 6.5–7.0M | 3.0 % | +0.073 | 997 |
| 7.0–7.5M | 9.0 % | +0.203 | 988 |
| 7.5–8.0M | — | +0.215 | 983 |
| 8.0–8.5M | 16.0 % | +0.250 | 978 |
| 8.5–9.0M | 27.0 % | +0.389 | 944 |
| 9.0–9.5M | 42.0 % | +0.473 | 893 |
| 9.5–10.0M | 49.0 % | +0.572 | 854 |
| 10.0–10.5M | 47.0 % | +0.538 | 860 |
| 10.5–11.0M | 64.0 % | +0.691 | 801 |
| 11.0–11.5M | 63.0 % | +0.594 | 833 |
| 11.5–12.0M | 68.0 % | +0.761 | 771 |
| 12.0–12.5M | 71.0 % | +0.731 | 725 |
| 12.5–13.0M | 73.0 % | +0.738 | 739 |
| 13.0–13.5M | 77.0 % | +0.826 | 699 |
| 13.5–14.0M | 78.0 % | +0.833 | 695 |
| 14.0–14.21M | 70.0 % | +0.699 | 749 |

**Diagnoza z 6.16 potwierdzona.** Mediana głębokości ruszyła natychmiast po
włączeniu shapingu: 7.6 mm → **10.9 mm po 0.5M** → **11.4 mm po 1M**.
Pierwszy sukces padł @6.76M — `v4like` nie miał **żadnego** przez całe 6M
przy identycznych warunkach. Próg 12 mm rzeczywiście był funkcją schodkową,
a nie granicą wykonalności.

**Ewaluacja końcowa** (100 epizodów parowanych, horyzont 1000,
`--free-gripper`, `--robot Kinova3_6DOF`):

| model | sukcesy | czas sukcesu | kolizje/ep | misuse | btn0/1/2/3/4 |
|---|---|---|---|---|---|
| **`final` @14.23M** | **80/100** | 594 kroków (29.7 s) | 41.6 | 16/100 | 96/91/89/**90**/90 |
| `best_model` | 80/100 | 628 kroków (31.4 s) | 45.9 | 14/100 | 94/91/88/**88**/96 |
| `etap1` @8.21M | 12/100 | 805 kroków (40.3 s) | 37.2 | 16/100 | 60/56/61/**47**/58 |

Różnica `final` vs `etap1` jest przytłaczająca: Fisher **p = 2.4·10⁻²³**,
parowo 71 epizodów wygranych wyłącznie przez `final` wobec 3 przez `etap1`.
`final` vs `best` są **nierozróżnialne** (80 vs 80, p = 1, po 16 epizodów
na wyłączność każdy) — do dalszych prac przyjęto `final`, bo jest o 34 kroki
szybszy i mniej kolizyjny. Przy niezerowym wskaźniku sukcesu `best_model`
przestał być mylący, w odróżnieniu od sytuacji z rozdz. 6.16.

**btn3 ma 90/100 — tyle samo co u 7DOF.** Rozkład per przycisk jest płaski
(96/91/89/90/90). To ostatecznie domyka wątek z rozdz. 6.8–6.14: btn3 nigdy
nie był trudny kinematycznie, był tylko najdalszym przyciskiem w zepsutej
geometrii. Obniżenie progu 12 → 10 mm z rozdz. 6.10 było obejściem usterki,
nie kurikulum — cały bieg przeprowadzono na **nominalnym progu 12 mm**.

**Koszt: kolizyjność.** 99/100 epizodów ma kontakt z płytą, średnio 41.6
kroku, i wskaźnik **wzrósł** względem etapu 1 (37.2) oraz `v4like` (36.7).
Polityka dociska skuteczniej częściowo przez **opieranie się o tablicę** —
to bezpośredni skutek uboczny `depress_shaping_k = 400`, który nagradza
głębokość, a kara za kolizję wynosi tylko 0.5. Dla sim2real jest to istotne:
kontakt siłowy z tablicą jest na sprzęcie groźniejszy niż niższy wynik.
**Mitygacja po stronie nadzorcy** (limit siły/prędkości w `SafetyLayer`,
rozdz. 5.1), nie rewardem — próby naprawiania zachowania rewardem trzykrotnie
zawiodły przy 7DOF (rozdz. 6.5–6.6).

**Wideo** (`docs/video/`, seedy sparowane z `compare_models.py`, epizody
odtwarzają się co do kroku):

- `6dof_depress_ft_fast_success.mp4` — seed 1287, komplet w 280 krokach, 8 kroków kolizji
- `6dof_depress_ft_fail_4of5.mp4` — seed 1285, 4/5 przycisków, typowa porażka
- `6dof_depress_ft_collision_push.mp4` — seed 1292, sukces w 988 krokach przy 97 krokach kolizji (ilustracja patologii opisanej wyżej)

**Bilans 6DOF vs 7DOF.** ~~80/100 wobec 90/100 na plateau u 7DOF; pozostałe
~10 pp to realny koszt utraty jednego stopnia swobody.~~ **TO PORÓWNANIE JEST
NIEWAŻNE — patrz rozdz. 6.22.** Liczba 90/100 pochodzi ze **starej geometrii**
(model 7DOF z 19.07, poprawki geometrii z 02.08), więc zestawiano dwa różne
zadania. Przemierzony na obecnej geometrii ten sam model daje **0/100**.
Wniosek, który pozostaje w mocy: wyniki 6DOF **nie są** dowodem nieuczalności
zadania, jak sugerowały nieaktualne rozdziały 6.8–6.14. Model 6DOF jest gotowy
do wpięcia w nadzorcę sim2real.

**Uwaga narzędziowa.** `EvalCallback` przy wznowieniu **nadpisuje**
`eval/evaluations.npz` — dane per epizod z etapu 1 przepadły. Ocalała
natomiast krzywa w TensorBoardzie: SB3 przy `reset_num_timesteps=False`
kontynuuje w **tym samym** katalogu (`ppo_board_6dof_depress_ft_0`), więc
oba etapy leżą tam jako dwa pliki zdarzeń i składają się w ciągłą krzywą
6M → 14.2M. Przy wznowieniach warto kopiować `evaluations.npz` przed startem.

### 6.18. Zacieśnianie do pełnego rewardu v2.3: kolizyjność 4.7× w dół, ale bieg kolapsuje po ~2.5M kroków (2026-08-05)

Etap docelowy 6DOF: przejście z warunków „uczących" (wolny chwytak, łagodna
kara kolizyjna) na **protokół sprzętowy** = domyślną konfigurację
`ButtonBoardEnv`, czyli reward v2.3, ten sam, na którym mierzony był 7DOF.
Config `training/configs/ppo_board_6dof_s2.yaml`, fine-tune z modelu
z rozdz. 6.17 (`depress_ft/ppo_board_final.zip`, 80/100), budżet 6M kroków
dodatkowych (14.23M → 20.24M, 11 h 17 min, 120 ewaluacji).

**Cztery zmiany naraz** (świadomie, jako osobny stacjonarny etap):

| parametr | 6.17 | ten etap | po co |
|---|---|---|---|
| `force_gripper_closed` | false | **true** | na sprzęcie wciskamy czubkiem zamkniętych palców; otwarty chwytak uderzałby kamerą |
| `finger_press_gate` | false | **true** | odpowiednik detektora wciśnięcia w TCP u nadzorcy (rozdz. 5.1) |
| `collision_cost` | 0.5 | **5.0** | opieranie się o tablicę z 6.17 |
| `action_rate_cost` | 0.0 | **0.02** | v2.1+ |

`depress_shaping_k = 400` **zostawiono** (v2.3 u 7DOF miał 0). Uzasadnienie:
przy zamkniętym chwytaku zmienia się geometria kontaktu, więc głębokość trzeba
przeuczyć, a shaping jest potencjałowy i teleskopuje się, więc nie zmienia
polityki optymalnej. Jak się okazało, **to była błędna decyzja** — patrz niżej.

**Ryzyko policzone przed startem.** Model startowy kolidował w 99/100 epizodów
po 41.6 kroku, więc przy `collision_cost = 5.0` kara startowa to ~208 na epizod
wobec `REWARD_NORM` 225 — kara równa całej nagrodzie zadaniowej. To układ,
który u 7DOF zapadł się w v2.2 (rozdz. 6.3). Różnica na korzyść: tam karany był
także kontakt **chwytaka** (`finger_misuse_cost`), tu misuse = 0.

**Przebieg: wzrost do 16.5M, potem monotoniczny kolaps.**

| okno | sukces | reward eval | ep_len |
|---|---|---|---|
| 14.2–14.7M | 22 % | −1.16 | 936 |
| 14.7–15.2M | 35 % | −0.80 | 877 |
| 15.2–15.7M | 41 % | −0.49 | 861 |
| 15.7–16.2M | 55 % | −0.37 | 815 |
| **16.2–16.7M** | **59 %** | **−0.21** | **809** |
| 16.7–17.2M | 40 % | −0.57 | 852 |
| 17.2–17.7M | 51 % | −0.34 | 832 |
| 17.7–18.2M | 40 % | −0.54 | 891 |
| 18.2–18.7M | 30 % | −0.97 | 915 |
| 18.7–19.2M | 18 % | −1.15 | 962 |
| 19.2–19.7M | 4 % | −1.47 | 995 |
| 19.7–20.2M | 2 % | −1.22 | 998 |

Szok po przełączeniu configu (80 % → ~22 %) był zgodny z przewidywaniem
(A/B na v4: samo zamknięcie chwytaka ≈ −32 pp). Odbudowa do 59 % zajęła 2.3M
kroków. Potem polityka **zjechała do zera** — nie na plateau, tylko w dół,
monotonicznie przez ostatnie 3.5M kroków.

**Ewaluacja 100 sparowanych epizodów** (`compare_models.py`, próg nominalny
12 mm, chwytak zamknięty — tak jak model był uczony, więc **bez**
`--free-gripper`; `logs/board_6dof/s2/eval_100ep.csv`):

| model | sukces | kroki kolizji/ep | epizody z kolizją | misuse/ep | czas sukcesu |
|---|---|---|---|---|---|
| `ckpt15.93M` | 54/100 | 19.1 | 84/100 | 1.0 | 658 kr. |
| **`ckpt16.43M` = `best_model`** | **52/100** | **8.8** | 83/100 | **0.4** | 665 kr. |
| `final` @20.24M | 1/100 | 26.1 | 81/100 | 1.4 | — |

`best_model.zip` okazał się **co do epizodu tym samym modelem** co checkpoint
16.43M (zgodność w 100/100 epizodów) — tym razem `EvalCallback` trafił dokładnie
w optimum, inaczej niż w sytuacji z rozdz. 6.16, gdzie przy zerze sukcesów
wybierał po rewardzie zdominowanym przez shaping.

54 vs 52 to remis (Fisher p = 0.89, pary rozbieżne 29:27) — rozstrzyga
kolizyjność, stąd wybór `ckpt16.43M`. Względem `final`: p = 1.8·10⁻¹⁸,
pary 51:0.

**Wynik właściwy tego etapu — kolizyjność.** Wobec modelu z 6.17:

| metryka | 6.17 (wolny chwytak) | 6.18 `best` | zmiana |
|---|---|---|---|
| kroki kolizji / epizod | 41.6 | **8.8** | **4.7× mniej** |
| epizody z kolizją | 99/100 | 83/100 | −16 pp |
| misuse ramienia / epizod | 1.4 | 0.4 | 3.5× mniej |
| sukces | 80/100 | 52/100 | −28 pp |

Czyli `collision_cost = 5.0` **zadziałał** — pierwszy raz w całym projekcie
zachowanie kontaktowe poprawiło się rewardem, a nie mimo niego. Cena to 28 pp
sukcesu, z czego ~32 pp przypisywało A/B samemu zamknięciu chwytaka; realnie
więc bramka palcowa i kary kolizyjne wyszły blisko zera netto, a zysk siedzi
w kolizyjności. To jest **pierwszy model 6DOF nadający się na sprzęt**:
wciska zamkniętymi palcami, przez bramkę palcową, prawie nie opierając się
o tablicę.

**Diagnoza kolapsu.** Skośna para `depress_shaping_k = 400` (nagradza wciskanie
głębiej, czyli mocniejszy nacisk) wobec `collision_cost = 5.0` (karze kontakt)
jest **niestabilna w długim biegu**: przez ~2.5M kroków wygrywa zadanie, potem
kara. Epizody katastroficzne (reward < −10, czyli zacięcie oparte o tablicę
przez cały horyzont) narastały: 1/200 w oknie 15–16M, 2/90 w 18.2M+, łącznie
9/1200. Mechanizm jest ten sam co w v2.2 u 7DOF (rozdz. 6.3), tylko **opóźniony
o 2.5M kroków** przez shaping głębokości — dlatego kryterium stopu ustawione
na 2M kroków go nie wykryło. Wniosek metodologiczny: **kryterium stopu
sprawdzające tylko, czy polityka się podnosi, nie chroni przed późną
degradacją** — trzeba patrzeć też na trend malejący po szczycie.

**Propozycje na kolejne podejście** (niewykonane, wymaga osobnego biegu):

1. **wygaszać `depress_shaping_k`** po odzyskaniu głębokości (np. 400 → 0
   liniowo między 1M a 2M kroków fine-tune'u) — shaping jest potrzebny do
   przeuczenia docisku zamkniętymi palcami, ale po tym już tylko konkuruje
   z karą kolizyjną;
2. albo `collision_cost = 2.0` zamiast 5.0 — łagodniejszy gradient, kara ~83/225
   zamiast 208/225;
3. w obu wariantach budżet **3M, nie 6M** — szczyt wypadł przy 2.3M kroków
   dodatkowych, reszta biegu tylko psuła model.

**Model do użycia z tego etapu:** `logs/board_6dof/s2/best_model/best_model.zip`
(= checkpoint 16.43M), 52/100, 8.8 kroku kolizji/ep. `ppo_board_final.zip`
z tego biegu jest **bezwartościowy** (1/100) i służy wyłącznie jako
udokumentowanie kolapsu.

**Wideo** (`docs/video/`, model `best_model.zip`, seedy sparowane
z `compare_models.py`, chwytak zamknięty — epizody odtwarzają się co do kroku):

- `6dof_s2_success_no_collision.mp4` — seed 1247, komplet 5/5 w **381 krokach
  przy zerze kroków kolizji**. Epizod tego typu w rozdz. 6.17 nie istniał
  (kolizję miało 99/100 epizodów) — to jest efekt, dla którego robiono ten etap
- `6dof_s2_fail_4_out_of_5.mp4` — seed 1241, 4/5 (nietrafiony btn3), 2 kroki kolizji
- `6dof_s2_push_71steps.mp4` — seed 1270, najgorszy epizod pod względem
  kontaktu (71 kroków kolizji, 1/5 wciśnięty) — resztkowa patologia dociskowa
- `6dof_s2_stuck.mp4` — seed 1305, zacięcie wykryte flagą `stuck`
  (4/5 wciśnięte, EEF przestaje się przemieszczać). Zacięcia: 5/100 epizodów

**Znany artefakt:** w jednym epizodzie modelu `final` MuJoCo zgłosiło
`Nan, Inf or huge value in QACC at DOF 5` — niestabilność solvera przy
dociskaniu w okolicy osobliwości. Nie wpływa na policzone metryki (epizod
dobiegł do końca horyzontu), ale to kolejny argument za limitem siły
w `SafetyLayer`.

### 6.19. Obcięcie nagrody za głębokość i fizyczna ściana (2026-08-05)

Dwie zmiany w `envs/button_board.py`, obie wynikające z rozdz. 6.18: pierwsza
usuwa przyczynę kolapsu, druga usuwa lukę sim2real widoczną na nagraniach.

**1. Reward clipping z 1-milimetrowym buforem overtravel.**

Diagnoza z 6.18: `depress_shaping_k` nagradza wciskanie **bez ograniczenia
w głąb**, a `collision_cost` karze wynikający z tego kontakt. Oba człony ciągną
w przeciwne strony i po ~2.5M kroków wygrywa kara — polityka przestaje dotykać
tablicy w ogóle.

Rozwiązanie: głębokość wchodząca do shapingu jest **obcinana** na
`activation_depth + depress_clip_buffer` (domyślnie 12 + 1 = 13 mm). Za
wciskanie głębiej polityka nie dostaje już nic, a nadal płaci karę kolizyjną,
więc konflikt znika — optimum przesuwa się na „wciśnij do aktywacji i puść".

Nowy parametr konstruktora `depress_clip_buffer = 0.001`, przekazywany z YAML
(`train_board.py`). Przy `depress_shaping_k = 0` jest to no-op, więc **domyślna
konfiguracja v2.3 się nie zmienia** i wyniki 7DOF pozostają porównywalne.

Człon nadal **teleskopuje się**: obcięta głębokość jest funkcją samego stanu,
więc shaping pozostaje potencjałowy i nie zmienia polityki optymalnej — obcięcie
zmienia tylko to, gdzie gradient się kończy.

Weryfikacja liczbowa (przejazd 0 → 25 mm, `depress_shaping_k = 400`):

| bufor | suma shapingu | odpowiada |
|---|---|---|
| 1 mm | **5.20** | 400 × 0.013 = próg + bufor |
| brak (kontrola) | 10.00 | 400 × 0.025 = pełny przejazd |

**2. Ściana `wall_panel` staje się obiektem fizycznym.**

Na nagraniach z 6.18 widać, że manipulator **wchodzi za tablicę** i operuje
zza niej. Przyczyna w kodzie: geom `wall_panel` miał `contype = "0"` i
`conaffinity = "0"`, czyli był wyłącznie wizualny. Na sprzęcie omniboard jest
przykręcony do litej ściany i takie pozy są fizycznie niemożliwe — polityka
mogła więc uczyć się podejść, które **nie przenoszą się na robota**.

Zmiana: `contype/conaffinity = "1"`, a `_check_board_collision()` traktuje
`wall_panel` **identycznie jak płytę tablicy** (uderzenie w ścianę obok tablicy
nie jest bezpieczniejsze niż uderzenie w tablicę).

Sprawdzone, że włączenie kolizji nie generuje pasożytniczego kontaktu mimo
montażu na styk (tył tablicy i front ściany oba na `x = WALL_X = 0.50`):
`OmniBoardObject` ma `joints=None`, więc tablica i ściana są **przyspawane do
świata** i MuJoCo filtruje tę parę. Przyciski mają złącza przesuwne, ale leżą
na froncie (`x ≈ 0.42`), 8 cm od ściany. Test: 0 kontaktów ściana–tablica
i ściana–przycisk po resecie, `qacc` skończone, brak kontaktu w kroku 0.

Test blokowania: przy komendzie „w bok, potem prosto w ścianę" TCP dojeżdża do
`x = 0.492` przy ścianie zaczynającej się na `0.500` i dalej nie przechodzi;
51 kontaktów w 300 krokach, `_check_board_collision()` zwraca `True`.

**Konsekwencja dla porównań.** Modele z rozdz. 6.16–6.18 były uczone i mierzone
w środowisku **bez** ściany, więc ich liczby (80/100, 52/100) pochodzą z zadania
łatwiejszego niż obecne — część podejść zza tablicy była tam dozwolona. Wymiar
obserwacji się nie zmienia (ściana nie wchodzi do obs), więc stare modele nadal
się ładują, ale ich wyniki w nowym środowisku trzeba **zmierzyć od nowa**, zanim
zostaną z czymkolwiek zestawione.

**Pomiar kontrolny: ile ściana faktycznie zabrała.** `s2/best_model` przemierzony
w nowym środowisku, 100 sparowanych epizodów, protokół identyczny jak w 6.18
(`logs/board_6dof/s3/baseline_wall_100ep.csv`):

| metryka | bez ściany (6.18) | **ze ścianą** | zmiana |
|---|---|---|---|
| sukces | 52/100 | **51/100** | −1 pp (nieistotne) |
| kroki kolizji / epizod | 8.8 | **15.4** | **+75 %** |
| epizody z kolizją | 83/100 | 91/100 | +8 pp |
| misuse ramienia / epizod | 0.4 | 0.1 | −0.3 |

Wynik rozstrzyga interpretację: polityka **nie budowała skuteczności na
operowaniu zza tablicy** — sukces się nie ruszył. Wjeżdżała jednak w obszar, który
teraz zajmuje ściana, i te 6.6 dodatkowego kroku kontaktu na epizod było wcześniej
**niewidoczne i darmowe**. Luka sim2real była więc realna, choć mniejsza, niż
sugerowały nagrania. Nowy punkt odniesienia dla kolejnych biegów:
**51/100 przy 15.4 kroku kolizji/ep**, a nie 52/100 przy 8.8.

### 6.20. Bieg s3: obcięcie nagrody NIE zapobiega degradacji — wynik negatywny (2026-08-05)

Test hipotezy z rozdz. 6.19: jeśli kolaps z 6.18 brał się z konfliktu między
`depress_shaping_k` (nagradza głębszy docisk) a `collision_cost` (karze
wynikający z niego kontakt), to obcięcie nagrody na 13 mm powinno go usunąć.

Config `ppo_board_6dof_s3.yaml`, fine-tune z `s2/best_model.zip` (16.43M =
szczyt s2), budżet 3M. Wobec s2 zmieniły się **tylko dwie rzeczy, obie w env**:
obcięcie nagrody i fizyczna ściana. Reward v2.3 i hiperparametry PPO bez zmian.

**Przebieg — ten sam kształt co s2, tylko szybszy.**

| okno | sukces | pkt | reward eval |
|---|---|---|---|
| 16.4–16.9M | 51 % | 9 | −0.27 |
| 16.9–17.4M | **52 %** | 10 | −0.39 |
| 17.4–17.9M | 38 % | 10 | −0.55 |
| 17.9–18.4M | 27 % | 6 | −0.89 |

Bieg **przerwany na 18.21M** (1.78M z 3M) po spełnieniu kryterium stopu (b):
dwa kolejne pełne okna spadające o >8 pp (−14 pp, potem −11 pp). Kryterium
zadziałało tak, jak miało — w s2 taka sama degradacja kosztowała 3.5M kroków
zanim została zauważona.

**Ewaluacja 100 sparowanych epizodów** (`logs/board_6dof/s3/eval_100ep.csv`):

| model | sukces | kroki kolizji/ep | epizody z kolizją | misuse ep. |
|---|---|---|---|---|
| `s2_best` (punkt startowy) | 51/100 | **15.4** | 91/100 | 7/100 |
| `s3_ckpt17.33M` = `s3_best` | 52/100 | **20.4** | 95/100 | 15/100 |

Sukces: Fisher **p = 1**, pary rozbieżne 26:27 — modele **nierozróżnialne**.
Kolizyjność: **+5.0 kroku/epizod na niekorzyść s3** (54 epizody gorsze, 41
lepszych), misuse ramienia podwojony. `s3_best` znów tożsamy z checkpointem
szczytowym co do epizodu.

**Wniosek: hipoteza z 6.19 jest OBALONA.** Obcięcie nagrody działa dokładnie
tak, jak zaprojektowane (weryfikacja liczbowa w 6.19: 5.20 zamiast 10.00), ale
**nie wpływa na przebieg biegu** — degradacja wystąpiła i tak, wcześniej niż
w s2. Konflikt shaping-vs-kara nie był więc mechanizmem kolapsu, co najwyżej
jego towarzyszem.

**Obserwacja przeciwna do intuicji.** s3 uczył się **ze ścianą** i mimo to
koliduje z nią **częściej** (20.4) niż model, który ściany nigdy nie widział
(15.4). Kara `collision_cost = 5.0` nie przebija się więc przez gradient
zadania w tej konfiguracji — to nie jest kwestia „za mało kroków".

**Bilans trzech prób naprawy rewardem u 6DOF** (po trzech analogicznych
u 7DOF, rozdz. 6.5–6.6):

| próba | zmiana | wynik |
|---|---|---|
| s2 | `collision_cost` 0.5 → 5.0 | kolizyjność 4.7× w dół, ale kolaps po 2.5M |
| s3 | + obcięcie nagrody (13 mm) | bez zmian w zadaniu, kolizyjność **w górę** |

Sufit ~52 % przy pełnym v2.3 okazał się **odporny na obie interwencje**.
Zgodnie z linią z rozdz. 6.5–6.6 dalsze strojenie rewardu nie jest właściwą
drogą; kolejny krok powinien być **strukturalny** (horyzont, poza bazy,
parametry kontrolera) albo przenieść ciężar bezpieczeństwa do `SafetyLayer`
nadzorcy.

**Model na sprzęt pozostaje `logs/board_6dof/s2/best_model/best_model.zip`**
(51/100 ze ścianą, 15.4 kroku kolizji/ep). s3 nie dostarczył nic lepszego.

### 6.21. Sufit 52 % był w dużej mierze artefaktem horyzontu: 51 → 74/100 (2026-08-05)

Po trzech nieudanych interwencjach w reward (6.18–6.20) sprawdzono hipotezę
**strukturalną**, nie rewardową: czy limit 1000 kroków nie ucina zwycięstw.

**Przesłanka z danych** (`s2/best_model`, h=1000): rozkład czasu sukcesu był
**ucięty przy limicie** — mediana 705, 90. percentyl 899, maksimum **959**
kroków, czyli 41 kroków przed końcem horyzontu. Do tego 15 porażek miało
4/5 wciśniętych, a 13 kolejnych 3/5.

**Wynik** (ten sam model, 100 sparowanych epizodów, jedyna zmiana to horyzont):

| metryka | h = 1000 | **h = 1500** |
|---|---|---|
| sukces | 51/100 | **74/100** |
| średni czas sukcesu | 682 kr. (34 s) | 840 kr. (42 s) |
| kroki kolizji / epizod | 15.4 | 24.7 |
| porażki 4/5 → 3/5 → 2/5 | 15 → 13 → 10 | 8 → 7 → 6 |
| epizody `stuck` | 4 | 1 |

Fisher **p = 0.0012**, pary **23 : 0** — ani jeden epizod nie wypadł lepiej
przy krótszym horyzoncie (idealne zagnieżdżenie, jak dla tej samej polityki
z większym budżetem czasu). **23 sukcesy zajęły ponad 1000 kroków**, więc przy
starym protokole były niemożliwe.

> **SPROSTOWANIE (2026-08-06, rozdz. 6.23).** Zdanie zapisane tu pierwotnie —
> „ogon jest domknięty: maksimum 1429, h = 1500 wystarcza, h = 2000 nic by nie
> dodało" — jest **nieprawdziwe**. Pomiar przy h = 2000 dał **85/100**, w tym
> 11 sukcesów dłuższych niż 1500 kroków. Maksimum 1429 nie było końcem ogona,
> tylko ogonem **uciętym przez h = 1500** — czyli dokładnie ten sam błąd
> rozumowania, który ten rozdział wykrywa dla h = 1000, popełniony ponownie
> jeden akapit dalej.

**Wniosek.** Sufit ~52 %, z którym zmagały się rozdz. 6.18–6.20, był w znacznej
części **artefaktem protokołu pomiarowego**. Mierzył „ile robot zdąży w 50 s",
a nie „czy robot umie zadanie". Polityka z s2 umiała je w 74 % przypadków —
potrzebowała ~70 s zamiast 50 s. Nie unieważnia to wniosków o kolizyjności ani
o kolapsie (dotyczyły treningu, nie pomiaru), ale przesuwa ich wagę: znaczna
część wysiłku 6.18–6.20 goniła liczbę leżącą po stronie protokołu.

**Błąd w oszacowaniu z góry**: przewidywano
górną granicę +15 pp, licząc tylko epizody 4/5. Rozumowanie było wadliwe —
przy dodatkowych 500 krokach epizod z 3/5 może wcisnąć **dwa** przyciski.
Konwersja objęła cały rozkład porażek, nie tylko jego czoło.

**Zastrzeżenie metodologiczne.** Dla sprzętu wydłużenie horyzontu jest
akceptowalne (~70 s to realny czas zadania; nadzorca 7DOF z retry działał
75 s — rozdz. 5.1), ale w tabelach trzeba podawać horyzont przy **każdej**
liczbie sukcesu. Próba kontrolnego przemierzenia 7DOF przy obu horyzontach
ujawniła osobny, poważniejszy problem — rozdz. 6.22.

### 6.22. Baseline 7DOF (90/100) jest z INNEJ GEOMETRII i nie nadaje się do porównań (2026-08-05)

Żeby zestawienie 74/100 (6DOF, h=1500) z 90/100 (7DOF) było kontrolowane,
przemierzono model 7DOF `ppo_board_v23_12M.zip` na obecnym środowisku:

| model 7DOF v2.3 @12M | sukces | wciśnięcia per przycisk | misuse/ep |
|---|---|---|---|
| h = 1000 | **0/100** | 9 / 6 / 0 / 3 / 1 | 22.3 |
| h = 1500 | **0/100** | 10 / 6 / 1 / 3 / 1 | 31.4 |

Porażki wg wciśniętych: **83 epizody z zerem** przycisków. To nie jest regresja
modelu, tylko pomiar na **innym zadaniu**: model pochodzi z 19.07, a poprawki
geometrii z audytu (rozdz. 6.15) weszły 02.08 — zmieniły wysokość tablicy
(1.20 → 0.60 m), wysokość bazy (1.562 → 0.65 m) i dołożyły obrót 45°.
Do tego doszła fizyczna ściana (6.19). Polityka steruje ramieniem w miejsce,
gdzie tablica stała **przed** audytem.

**Konsekwencja — sprostowanie do rozdz. 6.17.** Zapisane tam zdanie, że różnica
80/100 (6DOF) wobec 90/100 (7DOF) to „realny koszt utraty stopnia swobody",
**nie ma pokrycia w danych**: obie liczby pochodzą z różnych wersji zadania.
Ta sama teza trafiła do aktualizacji wysłanej promotorowi i wymaga sprostowania.

**Kontrola i ablacja** (`training/diag_7dof_geometry.py`, ten sam model
w czterech wariantach geometrii, 25 epizodów każdy). Pytanie kontrolne było
zasadne: skoro obserwacja zawiera **względną** pozycję przycisku
(`target_relative_pos`) i **oś docisku** (`target_press_axis`), polityka
powinna w zasadzie przenieść się na nową geometrię.

| wariant | tablica | baza | roll | sukces | wciśnięć/ep |
|---|---|---|---|---|---|
| A — obecna | 0.60 | 0.65 | 45° | 0/25 | 0.16 |
| **B — stara (kontrola)** | 1.20 | 1.562 | 0° | **23/25 (92 %)** | 4.80 |
| C — tylko roll cofnięty | 0.60 | 0.65 | 0° | 0/25 | 0.12 |
| D — tylko wysokości cofnięte | 1.20 | 1.562 | 45° | 0/25 | **2.04** |

**B potwierdza, że model jest sprawny** (92 % ≈ historyczne 90/100), więc 0/100
w wariancie A to wyłącznie skutek zmiany zadania.

**Rozkład winy jest nierówny i pouczający:**

- **Obrót 45° polityka częściowo znosi** (D: 2.04 wciśnięcia/ep mimo obrotu,
  którego nigdy nie widziała). To zasługa względnej reprezentacji celu —
  `target_relative_pos` i `target_press_axis` niosą tę informację. Argument
  za tym, że projekt obserwacji pod sim2real był słuszny.
- **Zmiana wysokości jest zabójcza** (C: 0.12 wciśnięcia/ep). Obserwacja
  zawiera też **absolutne kąty stawów i pozycję EEF**; przeniesienie bazy
  o 0.91 m i tablicy o 0.60 m zmienia wysokość tablicy względem bazy
  z −0.36 m na −0.05 m. Wektor do celu wygląda znajomo, ale **postawa ramienia
  potrzebna do jego zrealizowania leży poza rozkładem treningowym**, a sieć
  (MLP na pełnym wektorze obs) nie przenosi wyuczonego odwzorowania do innego
  rejonu przestrzeni stawów.

Wniosek dla pracy: względna reprezentacja celu daje **odporność na zmianę pozy
tablicy**, ale **nie** na przeniesienie bazy robota. Przy sim2real oznacza to,
że wysokość montażu ramienia na Spocie musi się zgadzać z symulacją —
inaczej polityka nie przeniesie się nawet przy idealnej percepcji.

**Stan faktyczny:** dla obecnej geometrii **nie istnieje ważny baseline 7DOF**.
Żeby go uzyskać, trzeba by przetrenować 7DOF na poprawionej geometrii. Ablacja
wyżej pokazuje, że **scratch nie jest konieczny**: model działa (92 % w starej
geometrii), więc wystarczyłby fine-tune na nowej — rzędu 2–3M kroków (~5 h)
zamiast 10–12M od zera. Nadal jest to koszt trudny do uzasadnienia, skoro
robotem docelowym jest 6DOF. Rekomendacja: **nie odtwarzać baseline'u 7DOF**,
a w pracy opisać wyniki 6DOF jako samodzielne, z 7DOF przedstawionym jako
wcześniejszy etap metodyczny (na innej wersji zadania), nie jako punkt
odniesienia liczbowego.

**Lekcja.** Każda zmiana geometrii/fizyki env unieważnia WSZYSTKIE wcześniejsze
liczby, nie tylko te z bieżącego wątku. Modele ładują się bez błędu (obs się
zgadza), więc pomiar wygląda na poprawny — jedynym sygnałem jest absurdalnie
niski wynik. Przy każdej liczbie w pracy podawać **wersję env**, nie tylko
horyzont.

### 6.23. Horyzont 2000: 85/100 — sprostowanie do 6.21 i domknięcie wątku (2026-08-06)

Rozdz. 6.21 zamknął się tezą, że ogon rozkładu czasu sukcesu jest domknięty
przy h = 1500 (maksimum 1429 kroków) i h = 2000 nic by nie dodał. Teza była
**błędna**, i to w sposób pouczający: maksimum 1429 to nie koniec ogona, tylko
ogon ucięty przez sam mierzony horyzont. Ten sam model przemierzono więc przy
h = 2000 (`logs/board_6dof/s2/eval_h2000_100ep.csv`, log
`eval_horyzont_domkniecie.log`).

**Wynik** (`s2/best_model`, 100 sparowanych epizodów, jedyna zmiana to horyzont):

| metryka | h = 1000 | h = 1500 | **h = 2000** |
|---|---|---|---|
| sukces | 51/100 | 74/100 | **85/100** |
| średni czas sukcesu | 682 kr. (34 s) | 840 kr. (42 s) | 950 kr. (47.5 s) |
| mediana / 90. perc. / max | 705 / 899 / 959 | 799 / 1274 / 1429 | 891 / 1574 / **1926** |
| kroki kolizji / epizod | 15.4 | 24.7 | **32.7** |
| epizody z misuse | — | 9/100 | 9/100 |
| porażki 4/5 → 3/5 → 2/5 | 15 → 13 → 10 | 8 → 7 → 6 | 2 → 3 → 5 |
| epizody `stuck` | 4 | 1 | 1 |

Wciśnięcia per przycisk przy h = 2000 pozostają płaskie: 93 / 90 / 94 / 87 / 90.

**Istotność — dwa testy, dwa różne pytania.** Test Fishera na tabeli 85/15 vs
74/26 daje **p = 0.079**, czyli formalnie brak istotności. Ale Fisher zakłada
próby **niezależne**, a tu jest ta sama polityka na tych samych 100 seedach;
właściwy jest test parowany. Pary wypadają **11 : 0** (żaden epizod nie wypadł
lepiej przy krótszym horyzoncie), test dwumianowy dokładny **p = 0.00098**.
Uwaga praktyczna: `compare_models.py` raportuje Fishera, więc przy porównaniach
horyzontów jego p-wartość jest **zbyt konserwatywna** — trzeba czytać kolumnę
par, a nie samo p.

**Czy ogon jest teraz domknięty?** Ostrożniej niż poprzednio: maksimum 1926 to
74 kroki przed limitem, czyli rozkład **nadal dotyka granicy**. Przy h = 2500
doszłoby zapewne jeszcze kilka sukcesów. Różnica jest taka, że to już **nie
jest pytanie pomiarowe, tylko zadaniowe**: 2000 kroków to 100 s, a nadzorca
7DOF z retry pracował w 75 s (rozdz. 5.1). Dalsze wydłużanie mierzyłoby
cierpliwość, nie umiejętność.

**Kolizyjność rośnie proporcjonalnie do horyzontu** (15.4 → 24.7 → 32.7 kroku
na epizod, czyli ~1.6 kroku kolizji na 100 kroków epizodu niezależnie od
limitu). Dłuższy horyzont nie poprawia polityki — daje jej tylko więcej czasu,
w tym więcej czasu na ocieranie się o tablicę. Dla sprzętu jest to argument za
limitem prędkości/siły w `SafetyLayer`, nie przeciwko dłuższemu horyzontowi.

**Co raportować w pracy.** Rekomendacja: **74/100 przy h = 1500 (42 s)** jako
wynik główny, **85/100 przy h = 2000 (47.5 s śr., do 96 s w ogonie)** jako
pomiar uzupełniający pokazujący, gdzie leży sufit czasowy polityki. Uzasadnienie
wyboru h = 1500 jest zadaniowe, nie statystyczne: mieści się w budżecie czasu,
w którym nadzorca 7DOF osiągał 92/100 z retry.

**Lekcja metodologiczna (druga z tego samego wątku).** Wnioskowanie „maksimum
obserwowanego czasu leży poniżej limitu, więc limit nie wiąże" jest **błędne
przy rozkładach uciętych** — obserwuje się tylko epizody, które zdążyły, więc
maksimum zawsze wygląda na bezpieczne. Jedynym rozstrzygnięciem jest pomiar
przy dłuższym horyzoncie. Ten sam błąd popełniono tu dwa razy pod rząd
(h = 1000 → 1500 → 2000), za drugim razem **w akapicie wykrywającym go za
pierwszym**.

### 6.24. Webots jako źródło geometrii: zadanie przeniesione na wymiary areny + szum pod realną percepcję (2026-09-01)

Przed wyjściem na sprzęt zadanie postawiono w drugim symulatorze — `webots_ros2_spot`
(MASKOR / FH Aachen), gałąź `kinova_gen3`. Powód był początkowo wąski: napisać
percepcję (ArUco, później YOLO) i przetestować nadzorcę na Spocie z kamerami,
zanim dotknie się prawdziwego robota. Bieg okazał się mieć konsekwencje dla
samego środowiska treningowego.

**Co ta gałąź zawiera.** `Gen36dofWithRobotiq2f140.proto` + `GEN3-6DOF_VISION.urdf`
— czyli dokładnie robot uczelniany, 6DOF, nie 7DOF. Do tego gotowy
`webots_spot/detect_dex_board.py` (detekcja tablicy: HSV + głębia + broadcast TF),
`dex_sequence.py`, `nav2dex.py` i `servo_launch.py` (MoveIt Servo,
`servo_node/delta_twist_cmds`). Kamera nadgarstkowa Gen3 Vision publikuje jako
`Gen3/kinova_color` i `Gen3/kinova_depth` (640×480, `minRange` 0.001,
`maxRange` 10) — i to jest właściwa kamera dla tego zadania, bo realny Gen3 ma ją
fizycznie, więc transfer percepcji jest 1:1.

**Pomiar geometrii.** Wykonany na działającej symulacji przez TF, nie odczytany
z pliku świata:

```
/Spot/gps                      -> base_link          z = 0.5073
base_link -> gen3_base_link    = [0.256, 0.000, 0.112]   (bez obrotu)
=> baza ramienia                                     z = 0.619

gniazda przycisków (węzeł DEF estop, przeliczone przez łańcuch przekształceń):
  estop (środkowy)  z = 0.639      estop(1)  z = 0.714
  estop(4)          z = 0.716      estop(2)  z = 0.574
  estop(3)          z = 0.561
=> środek tablicy                                    z = 0.639
```

**Rozbieżność.** W robosuite tablica leżała 5 cm **poniżej** bazy ramienia
(`BOARD_Z` 0.60, `KINOVA_BASE_Z` 0.65). W Webots leży 2 cm **powyżej**. Różnica
7 cm — poza `board_pos_noise = 0.05`, więc nie do nadrobienia randomizacją.
Promień gniazd od środkowego: 0.106 / 0.110 / 0.110 (czwarte 0.092 odrzucone jako
niedokładność modelu) wobec przyjętych 0.120.

Obrót 45° **potwierdzony niezależnie**: kąty gniazd wyszły +45.0 / +135.4 /
−45.0 / −135.0 stopnia. Wysunięcie gniazda środkowego przed pozostałe: ~0.034
wobec naszych 0.040. Te dwie decyzje z audytu 6.15 były trafione.

**Decyzja: dostroić trening do Webots, nie odwrotnie.** Dotychczasowe 0.60 i 0.65
były **przyjęte, nie zmierzone** — 0.60 z widełek regulaminu Rescue League ("Omni
may be mounted on the wall at 60 cm or floor"), 0.65 z oszacowania "Spot ~0.5 m +
mocowanie ~0.15 m". Model MASKOR robi zespół mający fizyczną arenę z omniboardem,
więc jest bliżej celu niż nasze założenia. Hierarchia wiarygodności:
**realna arena > Webots > robosuite**, przy czym Webots też jest modelem — widać
to po tym czwartym gnieździe na 0.092, gdy trzy pozostałe leżą na 0.106–0.110.
Stąd zasada: brać z Webots **układ i rzędy wielkości, nie milimetry**; docelowo
zmierzyć tablicę miarką na uczelni.

**Zmiany w `envs/button_board.py`:**

| parametr | było | jest | podstawa |
|---|---|---|---|
| `BOARD_Z` | 0.60 | **0.64** | środek tablicy 0.639 |
| `KINOVA_BASE_Z` | 0.65 | **0.62** | baza ramienia 0.619 (TF) |
| promień gniazd | 0.120 | **0.107** | mediana z 0.106/0.110/0.110 |
| `BOARD_ROLL_DEG` | 45.0 | 45.0 | potwierdzone, bez zmian |

**Szum podniesiony pod realną percepcję.** Dotychczasowe poziomy opisywały odczyt
pozy z symulatora, nie z kamery. Na sprzęcie pozę tablicy poda ArUco:

| parametr | było | jest |
|---|---|---|
| `board_pos_noise` | 0.05 | 0.06 |
| `percep_pos_bias` | 0.005 | **0.015** |
| `percep_pos_noise` | 0.002 | **0.005** |
| `percep_axis_noise` | 0.02 | **0.05** |
| `base_z_noise` | — | **0.03** (nowy) |

Bias 15 mm to rząd błędu pozy znacznika ArUco na kamerze 640×480 z odległości
roboczej, 5 mm to drżenie między klatkami. `percep_axis_noise` podniesiony
**proporcjonalnie mocniej** niż pozycyjny, bo błąd orientacji z ArUco jest
znacznie gorszy od pozycyjnego: płaski znacznik ma niejednoznaczność pozy i
normalna potrafi przeskakiwać. Szum jest **wyłącznie w obserwacji** — nagroda i
detekcja wciśnięcia dalej liczą się na prawdzie z symulatora, inaczej polityka
uczyłaby się oszukiwać własny czujnik.

`base_z_noise` nie jest szumem percepcji, tylko odpowiedzią na **jedyny zmierzony
tryb awarii transferu** (6.22): względna reprezentacja celu chroni przed pozą
tablicy, ale nie przed przeniesieniem bazy, bo obs zawiera także bezwzględne kąty
stawów i pozycję EEF. Na Spocie wysokość korpusu jest sterowalna
(`/Spot/set_height`), a montaż nie będzie trafiony co do centymetra — więc ta oś
musi być w treningu, nie w kalibracji.

**Czego NIE zmieniono.** Geometrii samego grzybka: Webots ma Ø60 × 10 mm
wystający 75 mm nad gniazdo, nasz model Ø44 × 24 mm wystający 53 mm. Powód:
przyciski w Webots **nie mają fizyki** (`boundingObject` w całym `spot.wbt`
występuje 0 razy — kolidują wyłącznie obiekty `SolidBox`, których PROTO definiuje
bryłę wewnętrznie), więc ich wymiary są tak samo niezweryfikowane jak nasze. Za to
nasz model ma dostrojony skok 15 mm, `stiffness 500` i próg 12 mm, na których
wisi cała nagroda. Wymiana jednej niepotwierdzonej geometrii na drugą kosztowałaby
ponowne strojenie progu bez zysku.

**Weryfikacja nowej geometrii** (25 resetów, `Kinova3_6DOF`):

```
baza z:       0.591 .. 0.648   (randomizacja działa)
przyciski z:  0.478 .. 0.797
TCP startowy: x = 0.327,  z = 0.631 .. 0.688
KONTAKT W KROKU 0:  0/25 epizodów
```

Ostatnia liczba była głównym ryzykiem: `base_x_offset = -0.10` było strojone pod
starą geometrię (6.15) i mogło przestać chronić przed startem z penetracją
kapturków. Nie przestało.

**Konsekwencja pomiarowa.** Zmiana geometrii i szumu **unieważnia 74/100 przy
h = 1500** jako opis tego środowiska. Nie zestawiać wyników sprzed i po 01.09 —
to ten sam błąd, co porównywanie 7DOF 90/100 z 6DOF 80/100 (6.17, sprostowane
w 6.22). Model `s2/best_model` też nie jest ważną bazą na nowej geometrii; jeśli
potrzebny punkt odniesienia, zmierzyć go w NOWYM env przed startem fine-tunu i
podać jako "przed dostrojeniem".

**Czego nie zweryfikowano.** Czy wszystkie pięć przycisków jest osiągalne przy
najgorszej kombinacji randomizacji — przycisk na 0.797 przy bazie na 0.591 leży
21 cm powyżej bazy. Jeśli rozbicie per przycisk pokaże jeden ze stałym 0 %,
kandydatem jest zawężenie `base_z_noise` do 0.02.

**Baseline „przed dostrojeniem"** (`s2/best_model` w NOWYM env, h = 1500, 100
epizodów, seed 1234, `logs/board_6dof/s2/eval_geom_webots_h1500_100ep.csv`):

```
sukcesy:                     53/100        (na starej geometrii: 74/100 @h=1500)
sredni czas sukcesu:         892 krokow (44.6 s)
kolizje:                     100/100 ep., 37.6 kroku/ep   (bylo 24.7)
misuse przycisku:            10/100 ep., 0.3 kroku/ep     (bylo ~0)
gladkosc sr. ||da||/krok:    2.884
porazki wg wcisnietych 0..4: [4, 4, 11, 17, 11], stuck: 1
wcisniecia per przycisk:     btn0 80 | btn1 74 | btn2 82 | btn3 76 | btn4 74
```

Trzy wnioski, wszystkie istotne dla planu fine-tunu:

1. **Żaden przycisk nie wypadł.** Rozrzut 74–82/100 przy rozstępie 8 pp
   odpowiada na otwarte pytanie o osiągalność przy `base_z_noise = 0.03`:
   wszystkie pięć gniazd jest osiągalne także przy skrajnej randomizacji.
   Zawężanie `base_z_noise` do 0.02 jest **niepotrzebne**.

2. **To nie jest awaria typu „polityka poza rozkładem".** Z 47 porażek aż 39
   (83 %) miało wciśnięte 2 lub więcej przycisków, a 28 miało 3 lub 4. Tylko
   4 epizody skończyły się z zerem. Dla kontrastu: 7DOF po zmianie geometrii
   (6.22) dawał 0/100 przy **zerze** wciśnięć w 83 epizodach. Tutaj polityka
   wykonuje zadanie, tylko wolniej i mniej niezawodnie — to punkt wyjścia,
   z którego fine-tune ma z czego korzystać.

3. **Uwaga na horyzont — po raz trzeci.** 17 porażek z 4/5 wciśniętymi przy
   średnim czasie sukcesu 892 kroków to dokładnie sygnatura ucięcia
   horyzontem, opisana w 6.21 i 6.23. Zanim ta liczba wejdzie do pracy jako
   „53/100", trzeba ją przemierzyć przy h = 2000 — inaczej powtarza się błąd
   z 6.23, tam popełniony **w akapicie wykrywającym go za pierwszym razem**.

Wzrost kolizyjności 24.7 → 37.6 kroku/ep jest realny i istotny dla sprzętu:
tablica leży teraz wyżej względem bazy, więc ramię pracuje w innej postawie.
Do obserwacji w fine-tunie — `collision_cost = 5.0` był dobrany przy starej
geometrii.

**Domknięcie horyzontu dla nowej geometrii** (ten sam model, ten sam seed 1234,
100 sparowanych epizodów, `eval_geom_webots_h2000_100ep.csv`):

```
                        h = 1500        h = 2000
sukcesy                 53/100          66/100
sredni czas sukcesu     892 krokow      1063 krokow  (44.6 s / 53.1 s)
kolizje                 37.6 kroku/ep   50.7 kroku/ep
porazki wg wcisnietych  [4,4,11,17,11]  [4,2,9,12,7]
per przycisk            74..82          78..89

pary niezgodne: sukces TYLKO przy h=2000: 13 | TYLKO przy h=1500: 0
test dwumianowy (n=13, k=13, p=0.5):  p = 2.44e-04
```

Hipoteza z poprzedniego akapitu **potwierdzona**: 7 z 11 porażek, które przy
h = 1500 miały wciśnięte 4/5, zamieniło się w sukcesy przy h = 2000. Pary 13:0 —
żaden epizod nie stracił sukcesu przy dłuższym horyzoncie, co jest oczekiwane
przy horyzoncie jako jedynej zmiennej i potwierdza, że parowanie działa.

**Ogon NADAL jest ucięty.** Najdłuższy sukces przy h = 2000 trwał **1995 kroków
przy limicie 2000**, a 6 sukcesów wypadło w ostatnich 200 krokach. Dokładnie ta
sama sytuacja co w 6.23 (max 1429 przy limicie 1500). Czyli **66/100 też jest
dolnym oszacowaniem**, nie sufitem — h = 2500 najprawdopodobniej dołożyłby
kolejne. Reguła z [[lekcje-pomiarowe]] potwierdza się po raz trzeci: przy
rozkładach uciętych maksimum zawsze wygląda na bezpieczne, bo obserwuje się
tylko epizody, które zdążyły.

**Dwie różne liczby na dwa różne pytania** — nie mieszać ich w pracy:

- *„Czy polityka umie zadanie na tej geometrii?"* → **66/100 przy h = 2000**,
  i to wciąż dolne oszacowanie.
- *„Ile zdąży w budżecie nadzorcy?"* → **53/100 przy h = 1500**. 1500 kroków
  przy 20 Hz to dokładnie 75 s, czyli budżet nadzorcy z retry (rozdz. 5.1).
  h = 2000 to 100 s i wychodzi poza ten budżet.

Do oceny fine-tunu bazą jest **53/100 @ h = 1500**, bo to liczba operacyjna.
66/100 @ h = 2000 służy do stwierdzenia, że polityka nie zgubiła zadania po
zmianie geometrii — a nie zgubiła.

**Bieg**: `training/configs/ppo_board_6dof_webots_ft.yaml`, fine-tune 2M kroków
z `logs/board_6dof/s2/best_model/best_model.zip`, `learning_rate` 1e-4 (niższy
niż 3e-4 w s2 — chodzi o przesunięcie polityki, nie przebudowę), reward v2.3
nietknięty, żeby zmienną niezależną były wyłącznie geometria i szum. Budżet 2M
zamiast 6M, bo s2 kolapsował po ~2.5M, a s3 pokazał, że obcięcie nagrody tego nie
zmienia (6.20) — liczy się model ze szczytu, nie końcowy.

### 6.25. Eksplozja `log_std`: polityka bang-bang jako przyczyna plateau — 53 → 76/100 (2026-09-04…07)

Bieg `webots_ft` (fine-tune 2M na geometrii z 6.24) nie poprawiał wyniku, a jego
diagnostyka rosła monotonicznie: `approx_kl` 0.09 → 0.40, `clip_fraction` 0.67,
`std` 21.3 → 27.1 przy `mean_reward` bez trendu. To ta sama sygnatura co w 6.18
(s2 kolapsuje po ~2.5M) i 6.20 (s3 degraduje się szybciej). Zamiast po raz
czwarty zmieniać reward, zbadano **parametry samego rozkładu polityki**.

**Pomiar 1 — `log_std` rośnie z długością treningu, niezależnie od robota:**

```
model                          śr. std   max std
7DOF scratch_3M (wczesny)         1.00      1.01   <- wartość początkowa SB3
7DOF v4_6M                        5.89      7.29
7DOF v23_12M (90/100)            13.71     28.05
6DOF s2 (74/100 @h=1500)         21.32     48.90
```

**Pomiar 2 — akcje są nasycone** (`s2/best_model`, 200 kroków):

```
akcje stochastyczne (tak działa TRENING):     96.2 % składowych na granicy ±1
akcje deterministyczne (tak działa EWALUACJA): 95.9 %
```

**Pomiar 3 — surowa średnia sieci, przed obcięciem:**

```
zakres  -81.3 … +63.8      średnie |mu| = 14.80
udział |mu| <= 1 (w dopuszczalnym zakresie akcji):  4.1 %
```

**Wniosek: polityka jest przełącznikiem (bang-bang), nie regulatorem.** Sieć
wypluwa średnie kilkanaście razy poza `[-1, 1]`, obcięcie zamienia je w skrajne
wartości. Sterowanie proporcjonalne nie istnieje — ani w treningu, ani przy
ewaluacji deterministycznej.

**Mechanizm.** Entropia rozkładu Gaussa rośnie z `sigma` bez ograniczeń, więc
`ent_coef = 0.005` **stale pcha `log_std` w górę**. Równolegle SB3 obcina akcję
przed przekazaniem jej do środowiska, ale `log_prob` liczy na akcji **przed**
obcięciem — polityka może więc przesuwać średnią dowolnie daleko, bo zachowanie
i tak jest już nasycone i nic jej nie hamuje. Brak siły przywracającej.

**Dlaczego `ACTION_COST` tego nie złapał.** Kara `-ACTION_COST * sum(a^2)`
istnieje (0.01), ale jest **strukturalnie ślepa**: środowisko widzi wyłącznie
akcję po obcięciu, więc `sum(a^2)` nie przekroczy 7 niezależnie od tego, czy
średnia sieci wynosi 1 czy 80. Maksymalna kara to `0.07 / 225 = 0.0003` wobec
`PRESS_BONUS = 25 / 225 = 0.111` — **350x mniej**. Siła przywracająca musi
działać na politykę, nie na nagrodę.

**Co to wyjaśnia wstecz:**

- **dlaczego gracji nie dało się naprawić rewardem** (3 nieudane próby, 6.5–6.6,
  oraz `action_rate_cost` w v2.1): bang-bang **fizycznie nie potrafi** poruszać
  się gładko. Wniosek z 6.6 („gracji nie naprawiać rewardem, tylko limitem
  prędkości w SafetyLayer") był słuszny, ale z niewłaściwego powodu — problem
  nie leżał w funkcji celu, tylko w reprezentacji polityki;
- **dlaczego fine-tune degraduje**: parametry rozkładu dryfują bez konsekwencji
  behawioralnych, stąd `approx_kl` 0.40 przy płaskim wyniku;
- **dlaczego plateau jest odporne na strojenie rewardu** (6.18–6.20): zmienia się
  funkcję celu, a polityka i tak dysponuje wyłącznie przełącznikiem.

**Czego to NIE wyjaśnia — kontrola.** `v23_12M` osiągnął 90/100 przy `std = 13.7`,
więc eksplozja `std` **nie uniemożliwia sukcesu**. Nie jest to zatem jedyna
przyczyna plateau, a hipoteza „to wyłącznie wina 6DOF" pozostaje nierozstrzygnięta.
Ustalone jest natomiast, że reward nie był właściwym miejscem naprawy, a różnica
`std` 13.7 vs 21.3 idzie w parze z różnicą wyników.

**Odpowiedź na pytanie „czy SAC byłby lepszy".** Dla tej konkretnej patologii —
tak: SAC z konstrukcji używa gaussa ściśniętego przez `tanh`, więc średnia nie
może uciec poza zakres akcji, i stroi entropię do zadanego celu zamiast dodawać
premię rosnącą bez ograniczeń. Nie jest to jednak powód do przepisania projektu:
PPO tu działa (53–66/100), a przyczynę można usunąć w samym PPO.

**Interwencja.** Dodano `LogStdClamp` (`training/train_board.py`) — callback
ograniczający `log_std` po każdym rolloucie, sterowany parametrem `log_std_max`
w YAML. Ograniczenie `sigma` ogranicza też pośrednio ucieczkę średniej: przy
małym `sigma` próbki nie odbiegają daleko, więc `mu` nie ma za czym gonić.
Dodano też obsługę `target_kl` (wcześniej nieobsługiwaną) oraz `eval_freq` i
`n_eval_episodes` z configu.

#### Wyjaśnienie mechanizmu (dla rozdziału metodycznego pracy)

**Polityka nie zwraca akcji, tylko rozkład.** Sieć daje dwie wielkości: `mu`
(średnia — „w co celuję") i `sigma` (rozrzut — „jak bardzo losuję wokół"). W
treningu akcja jest losowana z `N(mu, sigma)` dla eksploracji; w ewaluacji brane
jest samo `mu`. Zakres akcji to `[-1, 1]`, wszystko poza nim jest obcinane.

**Wpływ `sigma` na to, co faktycznie robi robot** (polityka celuje w `mu = 0.3`,
czyli łagodny ruch; 200 tys. próbek):

| `sigma` | % próbek w zakresie | przykład 8 wylosowanych akcji |
|---|---|---|
| 0.2 | 100.0 % | `0.31 0.37 0.13 0.29 0.05 0.10 0.42 0.27` |
| 0.5 | 91.4 % | `-0.05 -0.19 1.00 0.85 -0.20 0.71 0.87 0.07` |
| 1.0 | 66.0 % | `1.00 -0.33 -1.00 1.00 0.87 -0.73 0.84 -1.00` |
| 5.0 | 15.8 % | `-1.00 -1.00 1.00 1.00 1.00 -1.00 0.20 -0.64` |
| **21.3** | **3.6 %** | `-1.00 -1.00 -1.00 -1.00 1.00 1.00 1.00 -1.00` |

Przy `sigma = 0.2` akcje krążą wokół zamierzonych 0.3 — polityka robi to, co
zamierza. Przy `sigma = 21.3` (wartość zmierzona w `s2/best_model`) próbki są
rozrzucone w zakresie ok. ±60, więc po obcięciu **każda ląduje na −1 albo +1**;
zamiar `0.3` przestaje mieć znaczenie. Wiersz 3.6 % zgadza się z niezależnym
pomiarem na modelu (4.1 % surowych średnich w zakresie).

**Bang-bang** to sterowanie wyłącznie wartościami skrajnymi, bez stanów
pośrednich — odpowiednik kierowcy dysponującego tylko pełnym gazem i pełnym
hamulcem. Taki kierowca dojedzie do celu, szarpiąc i przejeżdżając, ale nie
zaparkuje precyzyjnie. To jest dokładnie profil trudności zadania: dolot do
przycisku i docisk na 12 mm wymagają sterowania proporcjonalnego.

**Dlaczego `sigma` rosło — to jest reward hacking, tylko nie w nagrodzie
zadania, lecz w regularyzatorze PPO.** Entropia rozkładu Gaussa to w
przybliżeniu `log(sigma) + const`, więc premia `ent_coef = 0.005` rośnie wraz z
`sigma`. Kluczowe jest to, że **gdy `sigma` przekroczy ok. 2, dalszy wzrost nie
zmienia już zachowania** (akcje i tak są obcinane do ±1), ale nadal zwiększa
premię entropijną. Polityka znalazła darmowy dochód: podnoś `sigma`, inkasuj
premię, nie płać niczym. Ta sama asymetria dotyczy średniej — `mu = 5` i
`mu = 50` dają identyczne zachowanie po obcięciu, więc nic nie ciągnie `mu` z
powrotem do zakresu i uciekła do `|mu| = 14.8`.

**Skutek dla interpretacji całego projektu:** kolejne zmiany funkcji nagrody
(6.5–6.6, 6.18–6.20) modyfikowały **cel**, podczas gdy polityka nie dysponowała
**środkami** do jego realizacji. Przy `sigma = 21` polityka przestaje być
funkcją stanu — wykonuje w przybliżeniu to samo losowanie niezależnie od tego,
co obserwuje.

**Co daje ograniczenie `log_std <= 0` (czyli `sigma <= 1`).** Zamyka darmowy
dochód: próbki wracają w okolicę `mu`, więc wybór `mu` znowu przekłada się na
zachowanie — a to jest warunek konieczny sterowania proporcjonalnego. Pośrednio
ogranicza też ucieczkę średniej, bo przy małym `sigma` próbki nie odbiegają
daleko i gradient nie ma za czym gonić `mu`.

**Dlaczego to prawdopodobnie nie wystarczy przy fine-tunie.** Ściągnięcie
`sigma` z 21 do 1 nie zmienia faktu, że `mu` jest już przy 14.8 — akcje
pozostaną nasycone, tylko przestaną być losowe. Fine-tune może być więc
nienaprawialny i rozstrzygnięcia dostarczą dopiero biegi od zera (`sc1`, `sc2`),
w których polityka startuje z `sigma = 1` i `mu` w zakresie.

**Przemiat weryfikujący** (`training/run_sweep.sh`, `training/configs/sweep/`),
6 biegów, reward v2.3 i geometria nietknięte:

| bieg | typ | zmiana |
|---|---|---|
| `f1_targetkl` | fine-tune 1.5M | `target_kl 0.03` — kontrola, `std` nietknięte |
| `f2_kl_ent` | fine-tune 1.5M | `target_kl 0.03` + `ent_coef 0.001` |
| `f3_clamp` | fine-tune 1.5M | `ent_coef 0` + `log_std <= 0` (`std <= 1.0`) |
| `f4_clamp_tight` | fine-tune 1.5M | `ent_coef 0` + `log_std <= -0.7` (`std <= 0.5`) |
| `sc1_ent0` | **scratch 3M** | `ent_coef 0` + `log_std <= 0` |
| `sc2_ent0_kl` | **scratch 3M** | `ent_coef 0` + `log_std <= 0` + `target_kl 0.03` |

Scratche są tu istotne: wszystkie fine-tune'y startują z `s2/best_model`, czyli
**dziedziczą** `std = 21.3` i `|mu| = 14.8`. Obniżenie `ent_coef` może ściągnąć
`sigma`, ale średniej prawdopodobnie nie przywróci — skoro akcje są nasycone, nie
ma gradientu, który by ją cofnął. Fine-tune może być nienaprawialny i wtedy
odpowiedzi udzielą dopiero biegi od zera.

Wyniki lądują w `logs/board_6dof/sweep/WYNIKI.md` (sukces @h=1500 na 100
epizodach plus końcowe `std` każdego modelu). Baza do pobicia: **53/100**.

#### Wyniki przemiatu (2026-09-05) — hipoteza NIE potwierdzona w tej formie

Sześć biegów zakończonych, ewaluacja 100 sparowanych epizodów przy h = 1500,
ten sam seed 1234 co baza. Do każdego modelu domierzono `sigma`, surową średnią
polityki `|mu|` i udział akcji nasyconych:

| bieg | `sigma` | `\|mu\|` | % `mu` w `[-1,1]` | % akcji na ±1 | sukces | p vs baza |
|---|---|---|---|---|---|---|
| `s2` (baza) | 21.32 | 14.80 | 4.1 % | 95.9 % | **53/100** | — |
| `f3_targetkl` | 21.92 | 15.80 | 4.1 % | 96.0 % | 57/100 | 0.63 |
| `f1_clamp` | 1.00 | 14.61 | 5.2 % | 94.8 % | 50/100 | 0.75 |
| `f2_clamp_tight` | 0.50 | — | — | — | 44/100 | 0.20 |
| `sc1_loose` | 1.00 | 0.88 | 65.6 % | 35.1 % | 15/100 | 1.4e-08 |
| `ft_sc1_v23` | 1.00 | 1.06 | 52.6 % | 48.0 % | 17/100 | 2.1e-07 |
| `sc2_full` | 0.48 | 0.52 | 86.9 % | 13.2 % | 0/100 | 3.2e-13 |

**Wynik negatywny nr 1: żaden fine-tune z `s2` nie różni się istotnie od bazy.**
`f3` = 57 (p = 0.63), `f1` = 50 (p = 0.75), `f2` = 44 (p = 0.20); pary `f3` vs
`f1` dają p = 0.36. Sześć wariantów hiperparametrów, zero ruchu. Strojenie
hiperparametrów PPO na tej polityce **nie działa** — tak samo jak wcześniej nie
działało strojenie nagrody.

**Wynik negatywny nr 2: teza „bang-bang jest przyczyną plateau" upada w tej
formie.** Zależność jest wręcz odwrotna i monotoniczna — im bardziej
proporcjonalna polityka, tym gorszy wynik. `sc2_full` ma najlepsze sterowanie ze
wszystkich (86.9 % `mu` w zakresie, tylko 13.2 % akcji nasyconych) i **0/100**.

**Interwencja zadziałała mechanicznie.** `LogStdClamp` zrobił dokładnie to, co
miał: w biegach od zera `sigma` została na 1.00, `|mu|` na 0.88–1.06, a nasycenie
spadło z 96 % do 35–48 %. Sterowanie proporcjonalne zostało przywrócone.
Przewidywanie z poprzedniego akapitu też się potwierdziło: w `f1_clamp` `sigma`
spadła do 1.00, ale `|mu| = 14.61` zostało i akcje pozostały nasycone w 94.8 % —
**`f1` i `f2` w ogóle nie testowały hipotezy**, tylko potwierdziły, że fine-tune
zdegenerowanej polityki jest nienaprawialny.

**`sc2_full` = 0/100 potwierdza konieczność kurikulum.** `sigma` spadła sama do
0.48, czyli *poniżej* clampa — polityka z własnej woli ograniczyła eksplorację
i zamarła. To przewidywany kolaps „nie ruszaj się" przy `collision_cost = 5.0`
i rzadkiej nagrodzie od kroku 0, zgodny z historią (`s1_contaminated`,
`s1_clean`: 3–6 %).

#### Konfundent, przez który wynik NIE jest rozstrzygnięty

Nasycenie jest **idealnie skorelowane z długością treningu**, bo eksplozja
`sigma` rozwija się przez miliony kroków:

```
s2, f1, f3     16.4M kroków   nasycone 95-96 %      53-57/100
sc1             4.0M kroków   proporcjonalne 35 %       15/100
ft_sc1_v23      5.9M kroków   proporcjonalne 48 %       17/100
```

Nie da się rozdzielić „nasycenie pomaga" od „więcej kroków pomaga". Co więcej,
zestawienie z historyczną krzywą uczenia (6.17) sugeruje, że biegi z clampem są
**szybsze, nie gorsze**:

| budżet | historia (bez clampa) | z clampem |
|---|---|---|
| 4.0M | — | `sc1` **15 %** |
| 6.0–6.5M | 0 % | `ft_sc1_v23` (5.9M) **17 %** |
| 6.5–7.0M | 3 % | |
| 7.0–7.5M | 9 % | |
| 8.0–8.5M | 16 % | |

Historyczna ścieżka potrzebowała ~8M kroków na 16 %; `sc1` osiągnął 15 % przy
4M, a `ft_sc1_v23` 17 % przy 5.9M.

#### Test rozstrzygający: hipoteza POTWIERDZONA przy dopasowanym budżecie (2026-09-07)

`training/configs/sweep/ft_sc1_v23_long.yaml` — wznowienie `ft_sc1_v23` z 5.9M
o kolejne 10M, do **15.91M**, czyli budżetu `s2/best_model` (16.4M). Kryterium
postawione przed biegiem: dojście w okolice 53/100 obala hipotezę, wyraźne
przebicie ją potwierdza.

**Przebieg — przełamanie nastąpiło dopiero po 8M kroków:**

| odcinek | `ep_len_mean` | zmierzony sukces @h=1500 |
|---|---|---|
| 5.9–7.5M | 984–990 | 17/100 (przy 5.9M) |
| 7.5–8.0M | 983 | |
| 8.0–8.5M | 973 | |
| 8.5–9.0M | 962 | |
| 9.0–10.0M | 920 | 26/100 (przy 9.5M) |
| 10–11M | 874 | |
| 11–12M | 836 | |
| 12–13M | 774 | |
| 13–14M | 728 | |
| 14–15.9M | 721 | **70/100** (model końcowy) |

Nachylenie `ep_len_mean` od 7.5M: −37.6 kroku/1M przy `r = −0.85`; od 9.0M już
−42.2 przy `r = −0.92`. Pierwsze 1.7M biegu było płaskie (nachylenie **+7.1**,
`r = +0.40`) i ocena wykonana wtedy — przy 7.59M — wypadła jednoznacznie
negatywnie. Był to ostatni płaski punkt **tuż przed przełamaniem**.

**Wynik końcowy** (`ppo_board_final.zip`, 15.91M kroków, 100 sparowanych
epizodów, seed 1234, ten sam co baza):

| metryka | `s2` (16.4M) | clamp (15.91M) | zmiana |
|---|---|---|---|
| sukces @h=1500 | 53/100 | **70/100** | +17 pp, pary 37:20, **p = 0.033** |
| sukces @h=2000 | 66/100 | 77/100 | +11 pp, pary 25:14, p = 0.108 (n.s.) |
| średni czas sukcesu @h=1500 | 892 kroków (44.6 s) | **495 kroków (24.8 s)** | 1.8x szybciej |
| epizody z kolizją | 100/100 | **43/100** | — |
| kroki kolizji / epizod | 37.6 | **6.6** | 5.7x mniej |
| gładkość `\|\|da\|\|`/krok | 2.884 | **1.229** | 2.3x gładziej |
| misuse przycisku | 10/100 | 5/100 | — |
| per przycisk | 74–82 | 79–90 | lepiej i równiej |
| `stuck` | 1 | 6 | **jedyna regresja** |

Poprawa przy h = 1500 jest istotna (p = 0.033). Przy h = 2000 kierunek ten sam,
ale **nieistotny** (p = 0.108) — przy dłuższym horyzoncie baza nadrabia część
strat, więc różnica maleje. Podawać obie liczby.

**Ogon po raz pierwszy w projekcie NIE jest ucięty.** Przy h = 2000 najdłuższy
sukces trwał 1901 kroków przy limicie 2000, powyżej 1500 kroków wpadło 7
sukcesów, a w ostatnich 200 krokach tylko **1**. We wszystkich wcześniejszych
pomiarach maksimum lądowało tuż pod limitem (1429/1500, 1995/2000) i oznaczało
ogon ucięty (6.21, 6.23, 6.24). Tutaj **77/100 jest wynikiem realnym, nie dolnym
oszacowaniem** — co jest spójne ze średnim czasem sukcesu 495 kroków.

**Liczba operacyjna do pracy: 70/100 @ h = 1500** (1500 kroków = 75 s = budżet
nadzorcy z retry). Średni sukces w 24.8 s zostawia nadzorcy duży zapas na retry;
przy bazie było to 44.6 s.

#### Sprostowanie do wniosku z przemiatu

Wniosek zapisany 2026-09-05 („teza *bang-bang jest przyczyną plateau* upada")
był **przedwczesny i wymaga sprostowania**. Konfundent — nasycenie idealnie
skorelowane z długością treningu — został wtedy poprawnie zidentyfikowany
i opisany, ale mimo to sformułowano wniosek tak, jakby hipoteza była obalona.
Przemiat porównywał modele po 4–6M krokach z modelem po 16.4M; przy dopasowanym
budżecie kierunek jest odwrotny do tego, co z niego wyczytano.

Ten sam błąd powtórzył się w skali jednego biegu: ocena przy 7.59M („brak
trendu, `ep_len` rośnie, prawdopodobnie ślepa uliczka") padła 0.5M kroków przed
przełamaniem. **Reguła: przy rzadkiej nagrodzie i shapingu progowym płaski
odcinek nie jest dowodem sufitu.** Kryterium stopu musi być określone
z góry w krokach, a nie ustalane w reakcji na bieżący wykres — to ta sama
dyscyplina, którą wymusza reguła o podawaniu horyzontu.

Trzecia lekcja, tym razem narzędziowa: `eval/mean_reward` **prowadzi na
manowce**, gdy rośnie kara kolizyjna wraz z aktywnością polityki — w tym biegu
spadał (−0.44 na ostatnim odcinku), podczas gdy sukces rósł 26 → 70/100.
`best_model` wybierany po tym wskaźniku pochodził sprzed przełamania. Wszystkie
liczby wyżej pochodzą z **modelu końcowego**, nie z `best_model`. To rozszerzenie
obserwacji z 6.16 na przypadek, w którym reward eval jest zdominowany przez kary,
a nie przez shaping.

#### Wnioski

1. **Eksplozja `log_std` była realną przyczyną, a nie ciekawostką.** Jej
   usunięcie dało +17 pp skuteczności, 5.7x mniej kroków kolizji i 1.8x krótsze
   epizody — przy tym samym rewardzie, tej samej geometrii i porównywalnym
   budżecie. Jedyna zmiana to jeden callback ograniczający `log_std`.
2. **Wątek gracji jest domknięty.** Trzy próby naprawy nagrodą zawiodły
   (v2.2 → 0/100, v2.4 → zapaść 85→43 %, v2.5 → 83/100), a wniosek z 6.6 brzmiał
   „nie naprawiać rewardem, tylko limitem prędkości w SafetyLayer". Był słuszny
   co do rewardu, ale z niewłaściwego powodu: problem leżał w **reprezentacji
   polityki**. Przy `|mu| = 14.8` i 96 % nasyconych akcji gładki ruch był
   fizycznie niewykonalny. Clamp dał 2.3x gładszy ruch bez dotykania nagrody.
3. **Kurikulum pozostaje konieczne** — `sc2_full` (pełne v2.3 od kroku 0
   z clampem) dał 0/100 przy `sigma` opadłej samoczynnie do 0.48. Działająca
   ścieżka to `scratch na luźnych warunkach` → `zacieśnianie fine-tunem`.
4. **Clamp kosztuje tempo, nie sufit.** Biegi z clampem uczą się wolniej na
   początku (17/100 przy 5.9M, 26/100 przy 9.5M), ale nie zatrzymują się tam,
   gdzie polityka nasycona.
5. **Nowy model na sprzęt**:
   `logs/board_6dof/sweep/ft_sc1_v23_long/ppo_board_final.zip` — lepszy
   jednocześnie w skuteczności, szybkości i bezpieczeństwie kontaktowym.
   Zastępuje `s2/best_model` w tej roli.

#### Kontynuacja do 19M: sufit potwierdzony, degradacja zachowania (2026-09-07)

`ft_sc1_v23_long2` — wznowienie modelu 15.91M o kolejne 3M, do **18.93M**
(`target_kl` uciął ostatnią aktualizację, tak jak w poprzednim biegu).

| metryka | 15.91M | 18.93M | test |
|---|---|---|---|
| sukces @h=1500 | **70/100** | 62/100 | pary 14:22, p = 0.243 (n.s.) |
| sukces @h=2000 | **77/100** | 66/100 | |
| `stuck` | **6** | 17 | pary 13:2, **p = 0.0074** |
| epizody z kolizją | **43/100** | 54/100 | |
| kroki kolizji / epizod | **6.6** | 7.2 | |
| gładkość | 1.229 | 1.181 | |
| per przycisk | **79–90** | 72–82 | |

Sam spadek skuteczności **nie jest istotny** (p = 0.243) i nie należy go raportować
jako pogorszenie wyniku. Istotna jest natomiast **regresja zachowania**: `stuck`
wzrósł niemal trzykrotnie (p = 0.0074) — model znacznie częściej wpada w stany
bez wyjścia. Towarzyszy temu wzrost kolizyjności i pogorszenie na wszystkich
pięciu przyciskach.

Krzywa zapowiadała to wcześniej: nachylenie `ep_len_mean` spadło z −42.2 na
**−10.2** kroku/1M, a ostatni odcinek (18.5–19.0M) **zawrócił w górę** (679 po
632 na odcinku 18.0–18.5M).

**Wniosek: sufit tej konfiguracji leży w okolicach 70/100 @h=1500 i jest
osiągany około 16M kroków.** Dalszy trening nie dokłada skuteczności, a psuje
zachowanie — ten sam wzorzec co kolaps `s2` po ~2.5M (6.18), tylko łagodniejszy:
clamp spowalnia degradację, ale jej nie usuwa.

**Model na sprzęt pozostaje ten z 15.91M**
(`logs/board_6dof/sweep/ft_sc1_v23_long/ppo_board_final.zip`). Model z 18.93M
zachowany jako materiał dowodowy granicy.

Pozostaje otwarte: `stuck` 1 → 6 przy samym przejściu na politykę proporcjonalną
(niezależnie od degradacji przy 19M). Hipoteza: polityka nasycona „przepycha się"
przez stany bez wyjścia siłą, proporcjonalna nie ma takiej możliwości. Do
obejrzenia przez `watch_board.py --record` na epizodach oznaczonych `stuck`
w `eval_final_h1500.csv`.

#### Sprostowanie pomiarowe: zaszyty `board_pos_noise` w narzędziach (2026-09-07)

Przy diagnozowaniu epizodów `stuck` wyszło, że skrypt odtwarzający nie
reprodukował epizodów z CSV. Przyczyna: **`compare_models.py` i `watch_board.py`
miały zaszyte `board_pos_noise=0.05`**, nieaktualizowane przy podniesieniu szumu
z 01.09 (6.24, `0.05 → 0.06`). Pomiar szedł więc w warunkach *innych* niż
trening. Ta sama klasa błędu co w 6.22 — parametr zduplikowany w dwóch miejscach
i zmieniony tylko w jednym, bez żadnego objawu poza cichą rozbieżnością.

Naprawa: oba narzędzia **nie podają już tych parametrów wcale**, biorą domyślne
z `ButtonBoardEnv`. Jedno źródło prawdy; kolejna zmiana szumu automatycznie
obejmie pomiar.

**Przemiar obu modeli w warunkach treningowych** (100 sparowanych epizodów,
seed 1234, h = 1500, identyczne ustawienia dla obu):

| metryka | `s2/best_model` (16.4M) | `ft_sc1_v23_long` (15.9M) | zmiana |
|---|---|---|---|
| sukces @h=1500 | 53/100 | **76/100** | pary 34:11, **p = 8.2e-04** |
| średni czas sukcesu | 891 kroków (44.5 s) | **565 kroków (28.3 s)** | 1.6x szybciej |
| epizody z kolizją | 97/100 | **44/100** | — |
| kroki kolizji / epizod | 37.2 | **7.9** | 4.7x mniej |
| gładkość `\|\|da\|\|`/krok | 2.936 | **1.236** | 2.4x gładziej |
| misuse przycisku | 19/100 | **5/100** | 3.8x mniej |
| per przycisk | 69–76 | **83–89** | — |
| `stuck` | 1 | 9 | jedyna regresja |

Poprzednie liczby (53 vs 70) pochodziły z pomiaru przy `board_pos_noise=0.05`.
Wniosek się nie zmienił — **usterka nie zafałszowała porównania**, bo dotyczyła
obu modeli jednakowo; zmienił się zestaw wylosowanych epizodów. Różnica 70 vs 76
mieści się w rozrzucie próby (przy `n = 100` i `p ≈ 0.75` odchylenie to ok.
4.3 pp). **Obowiązujące liczby to te z tabeli wyżej.**

Uwaga metodyczna: `compare_models.py` raportuje test **Fishera** (tu p = 1.08e-03),
który zakłada niezależność prób. Epizody są sparowane seedem, więc właściwy jest
test dwumianowy na parach (p = 8.24e-04). Tutaj oba prowadzą do tego samego
wniosku, ale w 6.23 rozbieżność była dramatyczna (Fisher 0.079 wobec dwumianowego
0.00098). **Do rozważenia: dodać test na parach do samego narzędzia.**

#### Nagrania (2026-09-07)

- `docs/video/6dof_clamp_15.9M_76pct.mp4` — model końcowy, 6 epizodów,
  seed 1234 (parowanie z `eval_h1500_pelny_szum.csv`);
- `docs/video/6dof_stuck_*.mp4` — epizody `stuck` do diagnostyki.

Kadr kamery `board_view` jest o ~4 cm za nisko: dostrojony pod `BOARD_Z = 0.60`,
a tablica stoi na 0.64 od 01.09. Wpływa wyłącznie na nagrania, nie na obserwacje
ani nagrodę.

#### Diagnoza `stuck`: nadgarstek na limicie stawu `j4` (2026-09-07)

Punktem wyjścia była obserwacja z nagrań: ramię zawisa nad przyciskiem i
**obraca nadgarstkiem w lewo-prawo**, nie zbliżając się do celu. Oscylacja przy
nieruchomym TCP jest sygnaturą utraty stopnia swobody, nie błędu sterowania.

**Pomiar** (`ppo_board_final.zip`, 9 epizodów `stuck` vs 10 udanych,
odtworzonych po seedzie i zweryfikowanych wobec nagrań — liczba wciśniętych
przycisków zgadza się co do epizodu):

| grupa | % czasu z `j4` w 3° od limitu |
|---|---|
| `stuck` (n = 9) | **73.6 %** |
| sukces (n = 10) | 20.0 % |
| Mann-Whitney (stuck > sukces) | **p = 0.0031** |

Osiem z dziewięciu utknięć spędza 80–92 % epizodu z `j4` opartym o limit
(`[-2.10, +2.10]` rad, margines 0.00–0.04 rad). Stawy `j0`, `j3`, `j5` są
**ciągłe** (`jnt_range` = 0, czyli bez ograniczenia), ograniczone są tylko
`j1`, `j2`, `j4`.

Struktura ruchu w zablokowanym stanie (amplitudy w ostatnich 300 krokach):

```
              ograniczone            ciagle
ep17     j1=0°  j2=0°  j4=1°    j0=1°  j3=4°  j5=36°
ep45     j1=0°  j2=0°  j4=1°    j0=1°  j3=4°  j5=22°
```

`j5` (obrót nadgarstka) jest **jedynym stawem, który się jeszcze porusza** —
i to jest obserwowane „kręcenie nadgarstkiem". Polityka próbuje kompensować
jedynym wolnym stopniem swobody nadgarstka, ale zablokowana oś to `j4`, więc
ruch `j5` nie przybliża do celu.

**To nie jest problem orientacji, tylko zasięgu.** W dwóch z trzech
przeanalizowanych epizodów `eef_align_with_target` wynosi 8–12° (czyli
orientacja jest dobra), a TCP stoi 7.7–8.6 cm od celu. Ramię wie, gdzie jest
przycisk, i jest poprawnie ustawione — po prostu nie może się dalej wysunąć.

**Hipoteza „polityka celuje w widmo" — OBALONA.** Sprawdzono per-epizodowy bias
percepcji (`percep_pos_bias`, do ±15 mm):

| grupa | `\|bias_pos\|` |
|---|---|
| `stuck` | 14.4 mm |
| sukces | **15.6 mm** (większy!) |
| Mann-Whitney | p = 0.48 |

Sukcesy mają średnio *większy* błąd percepcji niż utknięcia. Polityka jest na
bias odporna — przyczyna jest wyłącznie kinematyczna.

**Blokada jest zależna od ścieżki, nie od geometrii.** Dwa z trzech
przeanalizowanych utknięć dotyczyły `btn0` — przycisku środkowego, czołowego,
geometrycznie najłatwiejszego i trafianego w 85/100 epizodów. Skoro to samo
gniazdo jest zwykle osiągalne, blokada wynika z konfiguracji, w jaką ramię
wpadło po drodze, a nie z nieosiągalności celu. Wspiera to obserwacja, że
w udanych epizodach `j4` też dotyka limitu (20 % czasu), ale ramię z niego
wychodzi.

**Konsekwencja dla nadzorcy:** istnieje **mierzalny wyzwalacz retry**, dużo
lepszy niż ogólne „brak postępu" — `j4` w granicach ok. 3° od limitu przez N
kolejnych kroków. `joint_states` Kinovy podaje `j4` wprost, więc detektor działa
identycznie w symulacji i na sprzęcie. Szacowany pułap: 9 z 24 porażek to
utknięcia, więc nawet idealny retry daje **~85/100**, nie 100/100.

Zastrzeżenie sim2real: `percep_pos_bias` jest w symulacji **stały na epizod**,
więc retry wewnątrz epizodu go nie zmienia. Na sprzęcie ArUco przeliczy pozę po
odjeździe, ale tylko jeśli zmieni się **punkt obserwacji** — retry z tej samej
pozy kamery odtworzy ten sam błąd. Retry musi więc obejmować zmianę punktu
widzenia, nie samo cofnięcie i powtórzenie ruchu.
### 6.26. Sim2sim Webots — warstwa A: kontroler. Zmierzona rozbieżność mechanizmów (2026-09-10)

Pierwszy etap przenoszenia polityki do Webots: **czy kontrolery mówią tym samym
językiem**. Bez tego reszta transferu nie ma sensu — akcje polityki znaczyłyby
w obu symulatorach co innego.

**Wybrana ścieżka.** Gen3 w Webots jest sterowany przez
`kinova_joint_trajectory_controller`, czyli w przestrzeni **stawów**. Polityka
wypuszcza deltę **kartezjańską** (OSC_POSE). Tłumaczenie realizuje usługa MoveIta
`/compute_ik`: poza TCP + delta → poza docelowa → kąty stawów → `JointTrajectory`.

Odrzucono MoveIt Servo (brak pakietu `ros-humble-moveit-servo`, dodatkowa czarna
skrzynka) oraz sterowanie w przestrzeni stawów à la `rl_bridge/gen3_rl_jointPos`
— tamten węzeł dodaje akcje wprost do kątów stawów, co jest poprawne **tylko dla
polityk uczonych w `JOINT_POSITION`**. Nasza jest uczona w OSC_POSE; dodanie
metrów do radianów dałoby ruch w losowym kierunku.

Narzędzie: `ros2_bridge/diag_ik_move.py`.

**Weryfikacja łańcucha.** `/compute_ik` odpowiada `error_code.val = 1` dla pozy
bieżącej oraz dla przesunięć ±5 cm w każdej osi, zwracając za każdym razem
istotnie różne kąty (|Δkątów| 0.32–0.77 rad). KDL wystarcza, `pick_ik`
niepotrzebny. Ramka komend: `gen3_base_link` (= `input_ref_frame: "base"` z OSC).

**Pomiar — pojedynczy ruch +0.05 m w Z, `time_from_start = 0.05 s`:**

| t [s] | Δz [m] | v [m/s] | % celu |
|---|---|---|---|
| 0.069 | 0.0074 | 0.116 | 15 % |
| 0.135 | 0.0287 | **0.323** | 57 % |
| 0.196 | 0.0394 | 0.175 | 79 % |
| 0.262 | 0.0447 | 0.080 | 89 % |
| 0.400 | 0.0487 | 0.019 | 97 % |
| 0.722 | 0.0500 | 0.002 | 100 % |

Zażądano 1.000 m/s (5 cm w 50 ms), osiągnięto 0.323 m/s w szczycie, pełne
przemieszczenie po **0.72 s**. Profil: rozpędzenie i asymptotyczne dojście do
celu.

**Przyczyna — limity modelu, nie kod.** `protos/Gen36dofWithRobotiq2f140.proto`
ogranicza silniki: `maxVelocity 1.3963` rad/s dla `joint_1..3` i `1.2218` dla
`joint_4..6`, momenty 39 / 9 Nm. Do tego `moveit_joint_limits.yaml` ma
`max_acceleration: 0.7` rad/s², co samo dałoby 1.34 s na tę zmianę konfiguracji
(0.316 rad). To jest **realistyczne** — prawdziwy Gen3 też ma takie limity,
a robosuite ich nie modeluje.

**Kluczowy wniosek: to są dwa jakościowo różne mechanizmy sterowania.**

| | robosuite OSC_POSE | Webots IK + JointTrajectoryController |
|---|---|---|
| natura | prędkość ciągła (regulator impedancyjny) | dojazd do zadanej pozycji |
| przy stałej komendzie | jedzie bez końca, 0.263 m/s | dojeżdża 5 cm i **staje** |
| w jednym kroku polityki (50 ms) | 0.0132 m | ok. 0.004 m |

W robosuite akcja `1.0` w Z znaczy „jedź w górę z prędkością 0.263 m/s i nie
przestawaj". W Webots ta sama komenda znaczy „przesuń się o 5 cm i zatrzymaj".
Średnia prędkość całego ruchu wychodzi **3.8x niższa** niż ustalona prędkość
w robosuite.

Konsekwencja dla transferu: polityka wypuszcza nową akcję co 50 ms, więc będzie
gonić cel, którego nie dogania, a `target_relative_pos` będzie maleć wolniej,
niż nauczyła się oczekiwać. To jest **pierwsza zmierzona luka sim2sim** i musi
zostać skompensowana albo świadomie przyjęta.

**Zastrzeżenie pomiarowe okazało się kluczowe.** Powyższe to pojedynczy dojazd.
W pętli sterowania każda nowa komenda przerywa poprzedni dojazd w fazie
rozpędzania, więc ramię nigdy nie wchodzi w wyhamowywanie — i wynik jest
zupełnie inny.

#### Pomiar w pętli — wniosek odwrócony (`ros2_bridge/diag_ik_loop.py`)

Nowa poza docelowa liczona co krok z bieżącego TCP, publikacja przy 20 Hz,
`set_ready_position` między osiami (bez resetu drugi pomiar startuje już poza
zasięgiem i daje same `IK FAIL`).

| oś | Webots IK+JTC | robosuite OSC | stosunek | 90 % @krok | sprzężenie |
|---|---|---|---|---|---|
| X | −0.01140 | −0.01126 | **1.01x** | 5 | 4.6 % |
| Y | +0.01065 | +0.00722 | **1.48x** | 1 | 1.9 % |
| Z | +0.01206 | +0.01317 | **0.92x** | 2 | 2.0 % |

**Kontrolery są praktycznie równoważne w pętli.** Pojedynczy dojazd sugerował
3.8x wolniej; w pętli wszystkie osie mieszczą się w 0.92–1.48x. `output_max =
0.05` można przenieść **bez przeliczania** — akcja polityki daje w Webots ruch
tego samego rzędu.

**Różnice między osiami się jednak odwróciły.** W robosuite Y było
najwolniejsze (0.00722 — OSC pokonuje większą masę zredukowaną w bok),
w Webots jest najszybsze (0.01065). To potwierdza mechanizm: **OSC czuje
bezwładność, IK liczy czystą kinematykę.** Stąd 1.48x na Y i 0.92x na Z.

Sprzężenie na pozostałe osie spadło z 13.4 % (Y, robosuite) do 1.9 % — IK
realizuje żądany kierunek dokładniej, bo rozwiązuje pozycję, a nie generuje siłę.

**Ocena ryzyka dla transferu: niska.** Rozbieżność rzędu ±30 % w tempie ruchu
jest mniejsza niż zaburzenia, na które polityka jest już odporna
(`board_pos_noise` 0.06, `percep_pos_bias` 0.015, `base_z_noise` 0.03).

**Dwa realne ryzyka, oba zidentyfikowane:**

1. **Granica zasięgu jest cicha.** Oś X wyczerpała zasięg po 11 krokach, Z po
   25. Zanim IK zwróci `-31`, oddaje **rozwiązania częściowe**: przyrost w osi
   zadanej spada (0.0124 → 0.0079 m/krok), a sprzężenie boczne rośnie
   40-krotnie (0.0002 → 0.0080 m/krok). Ramię jedzie w bok zamiast tam, gdzie
   kazano, **bez żadnego sygnału błędu**. Polityka tego nie wykryje.
2. **Reset między próbami jest konieczny** — w pętli sterowania musi go
   zapewnić nadzorca (`ros2 run webots_spot set_ready_position`).

**Napotkane pułapki ROS** (do rozdziału o implementacji):
- **discovery DDS** — publisher utworzony i użyty w ciągu kilkunastu ms nie ma
  jeszcze subskrybenta; wiadomość przepada bez śladu. Trzeba odczekać, spinując;
- **`time.sleep()` nie przetwarza wiadomości** — węzeł „widzi" świat wyłącznie
  gdy spinuje. Sen blokuje wątek, bufor TF zamarza, pomiar czyta stan sprzed
  ruchu i pokazuje zerową deltę;
- **bufor TF nie jest gotowy po starcie** — `TransformListener` zapełnia się
  dopiero podczas spinowania; pierwsze `lookup_transform` zawsze rzuca wyjątkiem;
- **`GetPositionIK.Request` ma jedno pole `ik_request`** — wszystkie parametry
  są zagnieżdżone. Struktury wiadomości sprawdzać przez
  `ros2 interface show <typ>`, nie zgadywać;
- odpowiedź IK zawiera **28 stawów** (palce chwytaka + napędy nóg Spota) —
  filtrować po nazwie, nigdy po indeksie;
- `rclpy` logger **nie przyjmuje obiektu wyjątku**, tylko `str`; przekazanie
  wyjątku rzuca `TypeError` wewnątrz bloku obsługi błędu i maskuje przyczynę.


#### Warstwa B — rozbieżność ramek EEF i modelu chwytaka (2026-09-10)

Przy budowie wektora obserwacji z ROS wykonano **test kinematyki prostej**: te
same kąty stawów wstawiono do obu symulatorów i porównano wynikową pozycję
chwytaka. Kąty odczytano z Webotsa (`/joint_states`), wstawiono do
`sim.data.qpos` w MuJoCo, wywołano `sim.forward()`.

```
katy                    [0.00, -1.90, -2.54, 0.00, -1.00, 1.57]
robosuite  eef - baza   [ 0.1114,  0.0014,  0.3828]
Webots  TF base->eef    [-0.0330,  0.0010,  0.3930]
roznica                 [ 0.1444,  0.0004, -0.0102]   |d| = 0.1448 m
```

Y i Z zgadzają się (0.4 mm i 10 mm), X różni się o 14.4 cm. **To nie jest błąd
kinematyki** — kolejność stawów, znaki i zera są poprawne. Oś Z ramki
`end_effector_link` wskazuje w tej pozie wzdłuż `[0.998, 0, −0.069]`, a
`0.1448 m` w tym kierunku daje `[0.1445, 0, −0.0100]`, czyli dokładnie zmierzoną
rozbieżność. Przesunięcie jest **wzdłuż osi narzędzia**.

**Ramki EEF znaczą co innego w obu symulatorach:**

| | ramka | odległość od kołnierza |
|---|---|---|
| robosuite | `gripper0_right_grip_site` — punkt chwytu między palcami | 0.1448 m |
| Webots | `end_effector_link` — kołnierz narzędzia | 0.000 m |
| Webots | `*_inner_finger_pad` — wkładki palców | 0.167 m |

Wstawienie `end_effector_link` wprost jako `eef_pos` przesunęłoby cały
`target_relative_pos` o 14 cm — przy `percep_pos_bias = 0.015` to katastrofa.

**Osobna rozbieżność: model chwytaka nie odpowiada laboratorium.**

```
robosuite      Robotiq 85     punkt chwytu 0.1448 m      <- zgodne z laboratorium
laboratorium   Robotiq 85
Webots         Robotiq 2f_140 wkladki palcow 0.167 m     <- NIEzgodne
```

Różnica 2.2 cm jest **fizyczna**, nie do usunięcia wyborem ramki. Co istotne,
zainstalowany pakiet `ros-humble-robotiq-description` dostarcza **2f_85**
(`robotiq_2f_85_gripper.urdf.xacro` + komplet meshy); katalog `2f_140` powstał
z ręcznej kopii wykonanej wg punktu 3 README MASKOR (6.24). `resource/gen3.urdf`
odwołuje się do `2f_140` w liniach 246–269.

**Decyzja:** kompensować w moście — `eef_pos` liczyć jako
`end_effector_link + 0.1448 m` wzdłuż jego lokalnej osi Z, co odtwarza punkt
chwytu Robotiq85, zgodny **i z treningiem, i z realnym robotem**. Podmiana
modelu chwytaka w Webots na 2f_85 zostaje jako zadanie **przed pomiarami
kontaktowymi** (fizyka przycisków), bo tam geometria wkładek zacznie mieć
znaczenie. Dla warstwy B, która sprawdza sam transfer polityki, długość chwytaka
w Webots jest bez wpływu, o ile obserwacja jest poprawna.

**Uwaga metodyczna:** rozbieżność wykryto porównaniem kinematyki prostej, a nie
lekturą dokumentacji. To jest tania kontrola (kilkanaście minut), którą warto
wykonać przy każdym przenoszeniu polityki między symulatorami — sama zgodność
liczby stawów i nazw ramek niczego nie gwarantuje.

**Druga rozbieżność, wykryta przy okazji:** `/joint_states` ma w Webots **dwóch
wydawców publikujących rozłączne zestawy stawów** — `spot_driver` (16 napędów
nóg) i `joint_state_broadcaster` (6 stawów Gen3 + `finger_joint`). Zapamiętywanie
„ostatniej wiadomości" daje kod, który losowo działa i losowo rzuca
`ValueError`. Trzeba **akumulować wartości po nazwach**. Do tego kolejność
w wiadomości jest przemieszana (`joint_1, joint_2, joint_4, joint_5, joint_3,
joint_6`) — filtrowanie po indeksie zamieniłoby `joint_3` z `joint_4` bez
żadnego objawu.

**Chwytak w obserwacji:** robosuite oczekuje `gripper_qpos[6]` i
`gripper_qvel[6]` (kinematyka palców Robotiq85), a Webots wystawia **jeden**
staw (`finger_joint`). Odczyt z Webotsa jest więc niemożliwy. Przy
`force_gripper_closed=True` chwytak był zamknięty przez cały trening, więc
w moście wstawiane są mediany z robosuite (300 kroków, chwytak zamknięty):
`qpos [0.4117, −0.0919, 0.0036, 0.6345, 0.2445, 0.2810]`,
`qvel [−2.05, −22.43, −1.39, −0.06, −10.07, −0.07]`. Fluktuacja jest duża
(`qvel` sięga 113 w szczytach), mediana stabilna.

**`eef_quat_site`** nie ma odpowiednika w Webots — to ramka wewnętrzna
robosuite. Zweryfikowano na 60 pozach, że jest to `eef_quat` złożony ze
**stałym** obrotem −90° wokół lokalnej osi Z (kwaternion `[0, 0, −0.7071,
0.7071]`, odchylenie macierzy 7.5e-07). Liczona w moście, nie odczytywana.

#### B0 domknięte: most obserwacji odtwarza wektor treningowy (2026-09-11)

`ros2_bridge/obs.py` buduje 120-wymiarowy wektor obserwacji z ROS i porównuje go
z robosuite **przy tych samych kątach stawów** (odczytanych z Webotsa, wstawionych
do `sim.data.qpos`, `sim.forward()`). Szum percepcji w env wyzerowany.

| blok | max \|różnica\| |
|---|---|
| `joint_pos` / `cos` / `sin` / `vel` | 0.000000 |
| `eef_pos` | 0.000175 |
| `eef_quat` | 0.000003 |
| `eef_quat_site` | 0.000003 |
| `target_relative_pos` | 0.000175 |
| `target_distance` | 0.000130 |
| `target_onehot` | 0.000000 |
| `target_press_axis` | 0.000000 |
| `eef_align` | 0.000009 |
| `gripper_qpos` / `qvel` | **rozbieżne — patrz niżej** |

Dwanaście z czternastu bloków zgadza się co do **0.2 mm**. Pozostałe dwa nie mogą
się zgodzić z przyczyn sprzętowych.

**Dwie usterki wykryte dopiero tym porównaniem** — żadna z wcześniejszych kontroli
(długość wektora, duplikat, brak `NaN`, zgodność kinematyki prostej) ich nie łapała:

**1. `eef_pos` był w złej ramce.** W robosuite `obs[24:27]` jest **bezwzględne**
w układzie świata, nie względem bazy ramienia. Most zwracał pozycję w
`gen3_base_link`, czyli przesuniętą o `[-0.10, 0, 0.62]`. Naprawa: stała
`BASE_IN_WORLD`. To nie jest kosmetyka — bezwzględna poza EEF jest dokładnie tym
mechanizmem, który zabił transfer 7DOF po przeniesieniu bazy (6.22).
`target_relative_pos` był odporny, bo różnica wektorów skraca początek układu.

**2. Znak kwaternionu.** `q` i `−q` opisują ten sam obrót, więc wszystkie testy
kątowe pokazywały 0°. Ale **sieć widzi liczby**. Pomiar wpływu na `ppo_board_final`
(150 kroków, odwrócony znak `eef_quat` i `eef_quat_site`):

```
srednia |roznica akcji| : 0.5004     (zakres akcji [-1, 1])
maks   |roznica akcji|  : 2.0000     (pelne odwrocenie)
% krokow z roznica >0.1 : 100.0 %
```

Konwencje odtworzono z kodu robosuite i zweryfikowano na 200 pozach:

| obserwacja | źródło w robosuite | reguła znaku |
|---|---|---|
| `eef_quat_site` | `T.mat2quat(site_xmat)` | `w >= 0` (mat2quat wymusza jawnie) |
| `eef_quat` | surowy `body_xquat` z MuJoCo | największa co do modułu składowa **ujemna** |

Przy okazji ujawniła się znana niespójność robosuite (issue #298, opisana
w docstringu `robots/robot.py`): **`eef_pos` czytane jest z `site`, a `eef_quat`
z `body`** — dwie różne rzeczy w jednym wektorze obserwacji. `eef_quat_site`
dodano później jako spójną wersję, ale `eef_quat` zachowano dla zgodności ze
starymi zbiorami danych. Most musi odtwarzać **obie**.

**Świadome uproszczenie: `gripper_qpos` / `qvel`.** Robosuite oczekuje po 6
wartości (kinematyka palców Robotiq85), Webots wystawia **jeden** staw
(`finger_joint`) — odczyt jest niemożliwy. Przy `force_gripper_closed=True`
chwytak był zamknięty przez cały trening, więc wstawiane są mediany z robosuite.
Fluktuacja jest duża (`qvel` sięga 113 w szczytach), mediana stabilna.

> **Sprostowanie (rozdz. 6.27).** Wpisane wówczas wartości `qvel` nie były
> medianą, tylko **odchyleniem standardowym ze znakiem minus**. Błąd przeszedł
> walidację B0, bo ta porównywała pozycje bloków, a nie odpowiedź polityki.
> Wykryty dopiero w B1 przez porównanie akcji. Poprawione wartości i ocena
> wrażliwości polityki na ten blok — rozdz. 6.27.

**Metodycznie:** kontrola „wektor ma poprawną długość, duplikat się zgadza, nie
ma `NaN`" jest **niewystarczająca**. Obie usterki przechodziły ją bez zarzutu.
Dopiero porównanie **element po elemencie z referencyjnym symulatorem, przy tej
samej konfiguracji stawów**, je ujawniło. To jest kontrola warta wykonania przy
każdym przenoszeniu polityki — koszt kilkunastu minut, a wykrywa klasę błędów,
która inaczej objawia się dopiero jako niewyjaśniona utrata skuteczności.

### 6.27. Sim2sim Webots — warstwa B1: polityka podłączona, obserwacja zwalidowana akcją (2026-09-11)

Warstwa B0 (rozdz. 6.26) domknęła **budowanie** wektora obserwacji z ROS-a.
B1 dokłada politykę, ale **nie wysyła akcji** — most liczy `model.predict()`
i wypisuje wynik. Celem jest odpowiedź na pytanie, którego B0 nie mogło
postawić: czy polityka, karmiona tym wektorem, zachowuje się tak samo jak
w robosuite.

**Narzędzie:** `ros2_bridge/policy_bridge.py`, tryb `--dry-run`.

#### Bazowanie: poza startowa jest częścią kontraktu

Pierwsze uruchomienie dało dystans do celu **0.508 m**, po ręcznym podniesieniu
ramienia **0.892 m**. Pomiar w robosuite (8 ziaren, pełne epizody):

| wielkość | wartość |
|---|---|
| dystans na resecie | 0.182 ± 0.026 m |
| **największy dystans w całym epizodzie** | **0.296 m** |
| nasycenie akcji na resecie | 68 % |
| nasycenie średnie w epizodzie | 48 % |

Polityka **nigdy w treningu nie widziała dystansu większego niż 0.30 m**.
Most podawał jej 0.5–0.9 m, czyli ekstrapolację.

Przyczyną było to, że Webots startuje z ramieniem złożonym (TCP w ramce bazy
`[-0.0332, 0.0014, 0.3928]`), a robosuite resetuje do pozy wyciągniętej
(`[0.4265, 0.0014, 0.0396]`). Różnica 0.46 m w osi `x`.

Poza resetu w `ButtonBoardEnv` jest **stała** — odchylenie standardowe zero na
wszystkich sześciu stawach przez 8 ziaren:

```
joint_pos [rad] : [0.0, 0.65, -1.89, 0.0, -0.60, -1.5708]
joint_pos [deg] : [0, 37.2, -108.3, 0, -34.4, -90.0]
```

**Wniosek metodyczny:** poza startowa jest elementem kontraktu sim2real na
równi z układem wektora obserwacji. Polityka trenowana z jednego resetu jest
zdefiniowana tylko w otoczeniu trajektorii z tego resetu. Most dostał metodę
`home()`, która wysyła te sześć kątów wprost na `JointTrajectory`, **z pominięciem
`/compute_ik`**: nie ma wtedy dwuznaczności konfiguracji łokcia, orientacja
wychodzi sama, a `obs[0:6]` zgadza się co do bitu. `time_from_start` dla
bazowania to 3 s, nie 0.05 s jak w pętli sterowania.

Efekt uboczny wart odnotowania: `home()` weryfikuje przy okazji **kolejność
`JOINTS`**. Rozbieżność na jednym stawie to za krótki czas przejazdu albo
ogranicznik; rozbieżność na dwóch naraz to przestawiona kolejność nazw.

#### Poza robocza wygląda nienaturalnie i jest poprawna

Po zbazowaniu ramię w Webots układa się z przedramieniem w górę i chwytakiem
skierowanym **pionowo w dół**. Wygląda to na błąd, a jest wyuczonym zachowaniem:

```
oś Z narzędzia w świecie : [0.002, 0.000, -1.000]
eef_quat                 : [-1, 0, 0, 0]
eef_align_with_target    : 1.5692 rad = 89.9°
```

`eef_align` bliskie 90° znaczy, że chwytak jest **prostopadły** do osi
wciskania. Polityka naciska **kostkami palców przy chwytaku skierowanym w dół**,
a nie osią narzędzia w przycisk. Jest to spójne z rewardem v2.3, który premiuje
kontakt palców i karze kontakt ogniw ramienia (rozdz. 6.18).

#### Usterka: stałe chwytaka to było odchylenie standardowe, nie mediana

Po zbazowaniu dystans i poza zgadzały się z robosuite, ale akcja nie:

| | robosuite | most |
|---|---|---|
| `a[0:3]` | `[-1.0, -0.578, -1.0]` | `[0.898, -0.251, -0.599]` |
| `\|a\|` średnie | 0.940 | 0.450 |
| nasycenie | 86 % | 0 % |

Test podmiany, przeprowadzony **w robosuite** przez wstawienie stałych mostu
do referencyjnego wektora obserwacji, wskazał sprawcę jednoznacznie:

| podmieniony blok | `a[0:3]` | `\|a\|` |
|---|---|---|
| nic (oryginał) | `[-1.0, -0.578, -1.0]` | 0.940 |
| `gripper_qpos` | `[-1.0, -0.357, -1.0]` | 0.791 |
| **`gripper_qvel`** | `[0.912, -0.272, -0.740]` | **0.458** |
| oba | `[0.899, -0.251, -0.598]` | **0.450** |

Ostatni wiersz odtwarza wynik mostu co do trzeciego miejsca po przecinku.
Oznacza to, że **cały pozostały wektor — 108 z 120 wymiarów, w tym oba
kwaterniony, oś wciskania i kąt wyrównania — był poprawny od początku**.

Przyczyna: `GRIPPER_QVEL_MED` zawierało **odchylenie standardowe ze znakiem
minus**, nie medianę.

| | wpisane | zmierzone (6 epizodów, 2977 kroków, szum treningowy) |
|---|---|---|
| `GRIPPER_QPOS_MED` | `[0.4117, -0.0919, 0.0036, 0.6345, 0.2445, 0.2810]` | `[0.4301, -0.2016, 0.2189, 0.6243, 0.1544, 0.2708]` |
| `GRIPPER_QVEL_MED` | `[-2.0529, -22.4271, -1.3936, -0.0558, -10.0700, -0.0734]` | `[-0.0009, -0.0103, 0.0017, 0.0011, -0.0050, 0.0001]` |

Zmierzone `std` dla `qvel` to `[2.48, 24.99, 1.68, 0.14, 11.36, 0.14]` — co do
wartości bezwzględnej pokrywa się z błędnymi stałymi. Chwytak przy
`force_gripper_closed=True` **drga wokół zera** z dużym rozrzutem; mediana jest
bliska zeru, a nie kilkunastu rad/s.

**To jest samodzielne ryzyko sim2real.** Blok chwytaka to 12 z 60 unikalnych
wymiarów, a sama podmiana prędkości zmienia `|a|` z 0.940 na 0.458. Polityka
reaguje na niego **nieproporcjonalnie mocno** w stosunku do jego rozmiaru, a most
podaje go jako **stałą**, bo Webots ma 2f_140 o innej kinematyce niż Robotiq85
z treningu. Na sprzęcie z Robotiqiem 85 należy odczytać wartości rzeczywiste.

#### Wynik B1

Po poprawce stałych, poza `home`, cel btn0, `--dry-run`:

| | wzorzec robosuite | most w Webots |
|---|---|---|
| `a[0:3]` | `[-1.0, -0.217, -1.0]` | `[-1.0, -0.216, -1.0]` |
| `\|a\|` średnie | 0.786 | 0.785 |
| nasycenie | 71 % | 71 % |
| dystans | 0.045 | 0.045 |
| kroki z `NaN` | — | 0 |

**Warstwa B1 domknięta.** Ścieżka ROS → obserwacja → polityka odtwarza
robosuite.

#### Fałszywy alarm wart odnotowania

W trakcie diagnozy `TRAINING_POS` (pozycje gniazd w ramce bazy) zostało błędnie
uznane za niezgodne z env. Pomiar porównawczy wykonano na pierwszym site
z `important_sites` obiektu przycisku, podczas gdy `_setup_observables` liczy
`target_relative_pos` na site **`btn{i}_button_top`**, czyli na czubku kapturka.
Oba site różnią się o kilka centymetrów w osi `x`. Po pomiarze na właściwym
site wartości w moście okazały się poprawne co do czwartego miejsca po przecinku.

Wniosek: przy walidacji krzyżowej między symulatorami trzeba porównywać
**dokładnie ten punkt, którego używa obserwacja**, a nie dowolny site o
zbliżonej nazwie. Zapis `envs/obs_contract.json` podaje znaczenie pola, ale nie
nazwę site — to luka w kontrakcie.

#### Znane odstępstwo do domknięcia w B2

Most podaje **geometrię treningową**, nie rzeczywistą płytę z Webotsa:
`button_pose()` zwraca stałe z robosuite. Na B1 to jest właściwe, bo izoluje
ścieżkę obserwacji od percepcji. Po zamknięciu pętli ramię pojedzie w miejsce
z robosuite, a nie tam, gdzie stoi omniboard w symulacji — objawi się to jako
mijanie przycisku o kilka centymetrów i będzie wyglądać na błąd polityki.
Do B2 potrzebne jest przeliczenie współrzędnych świata Webotsa do ramki bazy,
czyli poza Spota.

Kontrola dostępna od razu: różnica btn0→btn1 zmierzona w świecie Webotsa to
`(-0.039, +0.075, +0.075)`, a pół-rozstaw gniazd w env wynosi `0.0757`
(= promień `0.107` / √2). Kształt płyty w obu symulatorach się zgadza —
nieznana pozostaje wyłącznie poza bazy względem niej.

### 6.28. Warstwa B2 — orientacja jest obowiązkowa, a mechanizmy się nie pokrywają (2026-09-11)

**Sprostowanie do 6.26 i do zaleceń z B1.** Zapisana wcześniej konkluzja
warstwy A („skale osi 0.92–1.48× robosuite, `output_max = 0.05` przenosi się
bez przeliczania") **nie jest wiarygodna**. Pomiar wykonano ścieżką, która nie
odejmowała `GRIP_OFFSET`, czyli celowała kołnierzem 14.5 cm za daleko. Po
poprawieniu tej ścieżki zmierzona skala translacji przy `time_from_start=0.05`
wynosi **0.55×**, nie 0.92×.

**Orientacji nie da się odłożyć.** Zalecenie z B1, żeby domknąć najpierw
pozycję, jest błędne dla tej polityki. Wyzerowanie `a[3:6]` w robosuite
odtwarza awarię obserwowaną w Webots: dystans ucieka `0.045 → 0.331`, a
`eef_align` stoi w okolicy 85°. Z pełną akcją `align` schodzi z 89.9° do ~24°
w 30 krokach przy prawie stałym dystansie. **Strategią tej polityki jest obrót
nadgarstka, nie dojazd pozycją.**

Złożenie delty obrotu zaimplementowano na kwaternionach i zweryfikowano
przeciwko `robosuite.utils.transform_utils` na 500 losowych przypadkach
(maks. błąd 2.3e-07). Kolejność to `R_cel = R_delta @ R_bieżące`, czyli
mnożenie z lewej, zgodnie z `input_ref_frame = "base"`.

**Drugie sprostowanie:** przypuszczenie, że czysty obrót powinien zostawiać
punkt chwytu nieruchomo, jest błędne. OSC w robosuite też go przesuwa, i to
bardziej (0.342 m wobec 0.171 m w moście przez 25 kroków).

**Kalibracja mechanizmu.** Jedynym nastawnikiem jest `time_from_start`:

| `tfs` [s] | transl. `+Z` | × robosuite | obrót `+X` | × robosuite |
|---|---|---|---|---|
| 0.02 | 0.00992 | 0.77 | 4.10° | **1.01** |
| 0.03 | 0.00962 | 0.74 | 2.87° | 0.71 |
| 0.05 | 0.00718 | 0.55 | 2.76° | 0.68 |
| 0.08 | 0.00455 | 0.35 | 2.40° | 0.59 |

Przyjęto `tfs = 0.02` i `POS_SCALE = 0.065` zamiast 0.05, co daje translację
1.05× robosuite. Kierunki obrotu zweryfikowano osobno — oś Z narzędzia idzie
w tę samą stronę dla `rot X`, `rot Y` i `rot Z`.

**Wzmocnienie obrotu per oś.** Zapisane wyżej „`+X` = 1.01×" jest **błędne** —
mierzono przechyleniem osi Z narzędzia, a ta miara zaniża obrót wokół samej osi
narzędzia. Poprawną miarą jest kąt geodezyjny pełnej orientacji,
`arccos((tr(Rᵃᵀ Rᵇ) − 1) / 2)`. Pomiar 20 kroków od pozy home, `tfs = 0.02`:

| oś | robosuite [°/krok] | most [°/krok] | stosunek | błędy IK |
|---|---|---|---|---|
| `+X` | 3.946 | 3.416 | 0.87 | 0 |
| `−X` | 3.975 | 3.570 | 0.90 | 0 |
| `+Y` | 4.143 | 2.961 | **0.71** | **7/20** |
| `−Y` | 3.299 | 2.864 | 0.87 | **4/20** |
| `+Z` | 5.138 | 2.797 | **0.54** | 0 |
| `−Z` | 5.137 | 2.871 | 0.56 | 0 |

Pojedyncza skala nie pokryje zakresu 0.54–0.90. Istotniejsze: **robosuite sam
jest anizotropowy i niesymetryczny** (`+Y` 4.14 wobec `−Y` 3.30 przy identycznym
module komendy), więc wzmocnienie zależy od konfiguracji ramienia, a nie jest
stałą mechanizmu. Wektor poprawek dopasowany w pozie home będzie błędny gdzie
indziej. To przesuwa rozwiązanie od strojenia skal w stronę zmiany regulatora
albo fine-tune'u polityki na zmierzonym mechanizmie.

Osobny problem: obrót wokół `Y` generuje **błędy IK w 4 do 7 przypadkach na 20**.
Ramię wchodzi w konfiguracje, których MoveIt nie rozwiązuje, a pętla traci wtedy
krok sterowania.

**Wynik: B2 NIE jest domknięte.** Po kalibracji ucieczka zmalała z 0.61 m do
plateau ok. 0.21 m, ale polityka nadal nie zbiega: `align` stoi w przedziale
80–89° zamiast schodzić do ~24°. Pozostała rozbieżność to **anizotropia
obrotu** — `rot +X` ma 1.01×, ale `rot +Y` tylko ok. 0.75×. Dopasowanie
wzmocnień po jednej osi nie wystarcza, bo mechanizm IK plus regulator
położenia stawów ma inną strukturę sprzężeń niż impedancyjny OSC, na którym
polityka była trenowana.

Kierunki do sprawdzenia: przemiatanie `tfs` poniżej 0.02 łącznie z korektą
skali per oś obrotu; zastąpienie ścieżki IK plus trajektoria regulatorem
bliższym impedancyjnemu; fine-tune polityki w Webots na zmierzonym mechanizmie.

### 6.29. Warstwa B2 — MoveIt Servo: anizotropia usunięta, ale sufit tempa zostaje (2026-09-11)

Rozdz. 6.28 zostawił dwa objawy: wzmocnienie zależne od osi (0.54–0.90) i błędy
IK przy obrocie wokół `Y`. Hipoteza mówiła, że winien jest regulator, który
interpoluje w przestrzeni **stawów**, przez co to samo zadanie kartezjańskie
kosztuje różną liczbę radianów zależnie od jakobianu. Test: przełączyć ścieżkę
wykonawczą na MoveIt Servo, czyli regulator kartezjański liczący jakobian sam.

#### Co się zmieniło w moście, a co nie

**Ścieżka obserwacji jest nietknięta.** `obs.py`, `build()`, `home()` i `act()`
działają identycznie. Zmieniają się wyłącznie trzy ostatnie linie pętli:
`action_to_target` + `solve_ik` + `send` zastąpione przez `send_twist()`.
Obie drogi żyją obok siebie za flagą `--servo`, więc są porównywalne.

Servo okazało się wyjątkowo dobrze dopasowane do tego zastosowania:
`command_in_type: "unitless"` przyjmuje twist w zakresie `[-1, 1]`, czyli
dokładnie w formacie akcji polityki, a `robot_link_command_frame` to
`gen3_base_link`, ta sama ramka, w której polityka dostaje obserwację.
Znikają `GRIP_OFFSET`, składanie kwaternionów i cała klasa błędów
z `action_to_target`.

#### Hipoteza potwierdzona

| | droga przez IK | przez Servo |
|---|---|---|
| rozrzut wzmocnienia po 6 osiach | 0.54–0.90 | **0.04–0.05, jednakowe** |
| błędy IK przy obrocie `Y` | 4–7 na 20 | brak |

Anizotropia **znika całkowicie**. Wszystkie sześć osi, oba znaki, translacja
i obrót mają to samo wzmocnienie. Diagnoza z 6.28 była poprawna.

#### Czego nie udało się domknąć: sufit tempa

Wzmocnienie jest jednorodne, ale dwudziestokrotnie za małe. Sprawdzono trzy
dźwignie, wszystkie zmierzone:

**Wielkość komendy.** Nasyca się. Translacja osiąga 0.32× tempa robosuite przy
komendzie bezwymiarowej 0.2 i dalej nie rośnie (0.4 i 0.6 dają tyle samo).
Obrót powyżej zakresu `[-1, 1]` daje ruch **zerowy**.

**Limity przyspieszeń** w `moveit_joint_limits.yaml` (repozytorium MASKOR):
podniesione z `0.7` na `10.0` dla stawów 1–3 i z `1.5` na `15.0` dla 4–6.
Pomogło przy małych komendach (0.05× → 0.17×), ale **sufitu nie ruszyło**.
Zmiana została w pliku, bo poprawia odpowiedź, i jest tam opisana.

**`publish_period`** w `moveit_servo_config.yaml`: przemiecione 0.05 / 0.10 /
0.15 / 0.25 dało 0.31–0.32× w każdym przypadku. Parametr **nie jest dźwignią**;
zmiana cofnięta do oryginalnego 0.01 z adnotacją.

Sufit końcowy: **translacja 0.32×, obrót 0.10×** tempa robosuite.

#### Właściwa przyczyna

Obie ścieżki — IK plus trajektoria oraz Servo — publikują na **ten sam**
`/kinova_joint_trajectory_controller/joint_trajectory`. Servo ma go wpisanego
jako `command_out_topic`. Ten regulator realizuje około jednej trzeciej
zadanego punktu, zanim następny go nadpisze. Wąskim gardłem nie jest więc ani
IK, ani Servo, ani limity stawów, tylko **regulator położenia stawów
w Webots**. Servo naprawiło kształt odpowiedzi, nie jej amplitudę.

#### Zachowanie polityki

| ścieżka | dystans po 40 krokach | `align` | charakter |
|---|---|---|---|
| IK, `tfs = 0.05` | 0.045 → **0.614** | 89.9° → 55° | oscylacja co drugi krok |
| IK, skalibrowana | 0.045 → 0.21 (plateau) | stoi 80–89° | plateau |
| **Servo** | 0.045 → **0.077** | 89.9° → 86.1° | **gładko, bez oscylacji** |

Przez Servo ruch jest po raz pierwszy stabilny i kierunkowo sensowny. Polityka
nie rozbiega się, tylko **nie zdąża** — przy 0.10× tempa obrotu nie wykona
w 40 krokach manewru, który w robosuite zajmuje 30.

#### Wnioski i dalsze kroki

Strojenie stałych jest wyczerpane. Zostają dwie drogi:

- **Zmienić regulator w Webots.** Sterowanie prędkością albo momentem zamiast
  pozycją stawów usunęłoby sufit u źródła. To ingerencja w sterownik MASKOR.
- **Fine-tune polityki z randomizacją wzmocnień.** W robosuite, nie w Webots —
  w Webots nie da się policzyć nagrody, bo przyciski nie mają fizyki (6.24),
  a 1M kroków przy 20 Hz w czasie rzeczywistym to ok. 14 h zegara. Wariant
  sensowny: opakowanie skalujące osie akcji przed OSC, ze współczynnikami
  **losowanymi na epizod** (np. 0.3–1.2), żeby polityka uodporniła się na
  mechanizm zamiast dopasowywać do jednej jego wersji.

Druga droga jest wartościowa niezależnie od pierwszej, bo prawdziwy Gen3 ma
jeszcze inne API sterowania kartezjańskiego, a Webots jest tylko platformą
walidacyjną.

### 6.30. Randomizacja wzmocnienia mechanizmu — uzasadnienie i przebieg (2026-09-11)

#### Problem, który to wywołał

Rozdziały 6.28 i 6.29 zmierzyły, że **ten sam wektor akcji daje w Webots ułamek
ruchu, który daje w robosuite**:

| ścieżka wykonawcza | translacja | obrót |
|---|---|---|
| IK + `JointTrajectory` | 0.54–0.90×, **różne dla każdej osi** | 0.54–0.90× |
| MoveIt Servo | 0.32× | 0.10× |

Polityka wystawia akcje identyczne z robosuite, zweryfikowane co do 0.001, więc
to nie jest usterka mostu ani obserwacji. To **rozbieżność mechanizmu**. Sufit
leży w `JointTrajectoryController` Webotsa, na który publikują obie ścieżki.

#### Dlaczego to nie jest „to samo, tylko wolniej"

Gdyby wszystkie osie spowolniły jednakowo, a obserwacja nie zawierała
prędkości, trajektoria w przestrzeni stanu byłaby identyczna, tylko rozciągnięta
w czasie — polityka jest bezpamięciowa (`MlpPolicy`, bez rekurencji), więc
w danym stanie zawsze wystawia to samo. Oba warunki są jednak złamane:

1. **`obs[18:24]` to prędkości stawów.** Przy 0.32× są trzykrotnie mniejsze niż
   cokolwiek, co polityka widziała w treningu — obserwacja jest poza rozkładem.
2. **Spowolnienie jest anizotropowe** (0.32 wobec 0.10). Zmienia się przez to
   *kształt* trajektorii, nie samo tempo.

Wydłużenie horyzontu tego nie naprawi i nie jest rozwiązaniem.

#### Dlaczego randomizacja, a nie dopasowanie do Webotsa

Alternatywą było zmierzyć wzmocnienie Webotsa i wstawić je na sztywno, albo
przebudować sterownik w `webots_ros2_driver` na prędkościowy. Odrzucone
z trzech powodów:

1. **Wzmocnienie nie jest stałą mechanizmu, tylko funkcją konfiguracji ramienia.**
   Dowód jest w samym robosuite: `+Y` daje 4.14 °/krok, a `−Y` tylko 3.30 °/krok
   przy identycznym module komendy (6.28). Stała dopasowana w pozie home będzie
   błędna gdzie indziej, a polityka przejeżdża przez wiele konfiguracji.
2. **Webots jest platformą walidacyjną, nie celem.** Prawdziwy Gen3 ma własne API
   kartezjańskie Kinovy i jeszcze inny mechanizm. Dostrojenie do sterownika
   MASKOR nie przeniesie się na sprzęt.
3. **Randomizacja daje politykę obojętną na mechanizm** — jedyną rzecz, która
   faktycznie jedzie do laboratorium. To także jedyny wariant, który adresuje
   ryzyko, że sprzęt okaże się jeszcze inny niż oba symulatory.

Naprawa sterownika pozostaje otwarta jako osobny wątek, ale jest inwestycją
w środowisko, które i tak zostanie porzucone.

#### Implementacja

`ButtonBoardEnv` dostał dwa parametry: `gain_noise_lin` i `gain_noise_rot`,
każdy jako `(lo, hi)` albo `None`. Mnożnik jest losowany **na epizod
i osobno dla każdej z sześciu osi**, żeby odwzorować zmierzoną anizotropię.
Przyjęty zakres to `[0.3, 1.2]`: dolna granica pokrywa zmierzone 0.32 z zapasem,
a górna przekracza 1.0, żeby polityka nie nauczyła się, że mechanizm jest zawsze
wolniejszy od nominalnego.

Jedna pułapka warta odnotowania. Nagroda zawiera `ACTION_COST` i
`action_rate_cost`, liczone na akcji przekazanej do `step()`. Gdyby skalowanie
weszło przed tym punktem, randomizacja zmieniałaby **reward**, a bieg mieszałby
dwie zmienne naraz. Dlatego `step()` zapamiętuje `self._raw_action` przed
przeskalowaniem, a `reward()` liczy karę na akcji polityki, nie na akcji podanej
regulatorowi. Skalowanie widzi wyłącznie mechanizm.

Do pomiaru `compare_models.py` dostał flagę `--gain`, która ustawia zakres
zdegenerowany do punktu, czyli wzmocnienie **stałe** zamiast losowanego.

#### Kryterium sukcesu

Podwójne i oba trzeba zmierzyć przy `h = 1500`:

- **utrzymanie:** przy `gain = 1.0` skuteczność zostaje w okolicy 76/100.
  Inaczej zapłaciliśmy odpornością za jakość;
- **zysk:** przy `gain = 0.5` i `gain = 0.32` rośnie wyraźnie wobec modelu
  bazowego.

Sam zysk bez utrzymania **nie jest sukcesem**. Zadanie jest teraz trudniejsze od
bazowego, bo dochodzi sześć osi randomizacji, więc spadek o kilka punktów przy
`gain = 1.0` jest oczekiwany.

#### Model bazowy przy obniżonym wzmocnieniu — pomiar „przed"

`ft_sc1_v23_long/ppo_board_final.zip` (15.91M), 30 epizodów, `h = 1500`,
wzmocnienie **stałe** (`compare_models --gain`), bez randomizacji:

| wzmocnienie | sukcesy | porażki wg wciśniętych `[0..4]` | zacięcia | wciśnięcia btn0–btn4 |
|---|---|---|---|---|
| 1.00 | **19/30** | `[0, 5, 4, 2, 0]` | 3 | 21 / 21 / 21 / 26 / 25 |
| 0.50 | **2/30** | `[18, 6, 1, 3, 0]` | 3 | 5 / 5 / 6 / 3 / 8 |
| 0.32 | **0/30** | `[30, 0, 0, 0, 0]` | **16** | 0 / 0 / 0 / 0 / 0 |

Wiersz `1.00` zgadza się z udokumentowanymi 76/100 w granicach błędu
próbkowania przy n = 30.

**Wiersz `0.32` jest kluczowy, bo to dokładnie wzmocnienie, które dostarcza
MoveIt Servo w Webots** (6.29). Model bazowy nie wciska tam **ani jednego
przycisku w 30 epizodach**, a w 16 z nich się zacina. To zamyka wątek
diagnostyczny warstwy B2: zachowanie obserwowane w Webots było w całości
skutkiem rozbieżności mechanizmu, a nie usterką mostu, obserwacji czy polityki.

Degradacja jest gwałtowna, nie stopniowa: 19 → 2 → 0 przy spadku wzmocnienia
1.00 → 0.50 → 0.32. Potwierdza to argument z początku rozdziału, że nie jest to
„to samo, tylko wolniej" — gdyby było, dłuższy horyzont by wystarczył.

Uwaga metodyczna: powyższe to trzy **niezależne** przebiegi, nie epizody
parowane. Finalne porównanie bazy z modelem po fine-tunie zostanie zrobione
`compare_models` z obydwoma modelami naraz, osobno dla każdego wzmocnienia,
żeby dostać test istotności na identycznych warunkach początkowych.

#### Stan biegu (PRZERWANY na 18.71M)

Bieg zatrzymany ręcznie po 2.80M z zaplanowanych 3.00M kroków dodatkowych
(4 h 40 min, tempo ok. 100k / 9–10 min). Zapisane:

- ostatni checkpoint `logs/board_6dof/gain_rnd/checkpoints/ppo_board_18710624_steps.zip`
- `logs/board_6dof/gain_rnd/best_model/best_model.zip` — wybierany po nagrodzie
  ewaluacyjnej, przy czym środowisko ewaluacyjne **dziedziczy randomizację
  wzmocnienia**, więc selekcja idzie pod odporność, nie pod nominał

Nagroda ewaluacyjna trzymała się w przedziale −2.4 … +0.2. To **nie jest sygnał
awarii**: bieg bazowy `ft_sc1_v23_long` miał tę samą skalę (−1.5 … +0.7,
końcowo 0.6). W tym środowisku nagroda jest zdominowana przez kary i shaping,
które prawie się znoszą, więc jej wartość bezwzględna nie mówi nic
o skuteczności — oceniać wyłącznie przez `compare_models`.

Wznowienie:

```
python training/train_board.py \
    --config training/configs/ppo_board_6dof_gain_rnd.yaml \
    --resume logs/board_6dof/gain_rnd/checkpoints/ppo_board_18710624_steps.zip \
    --timesteps 200000
```

Bieg dokończony 2026-09-12 — wyniki poniżej.
#### WYNIK: NEGATYWNY (2026-09-12)

Bieg dokończony do **18.92M** (2.81M kroków dodatkowych, 4 h 58 min łącznie).
Porównanie z bazą na **epizodach parowanych**, `compare_models` z obydwoma
modelami naraz, po 40 epizodów na poziom, `h = 1500`:

| wzmocnienie | baza | po fine-tunie | tylko baza | tylko nowy | p (pary) |
|---|---|---|---|---|---|
| 1.00 | **24/40** | 18/40 | 9 | 3 | 0.146 |
| 0.50 | 2/40 | 3/40 | 1 | 2 | 1.000 |
| 0.32 | 0/40 | 0/40 | 0 | 0 | 1.000 |

**Oba kryteria niespełnione.** Utrzymanie: spadek 24 → 18 przy nominale, nieistotny
statystycznie, ale kierunkowo jednoznaczny. Zysk: brak przy obniżonym wzmocnieniu.

#### Realna szkoda to kolizyjność, nie skuteczność

| wzmocnienie | kroki kolizji/ep, baza | po fine-tunie | |
|---|---|---|---|
| 1.00 | 3.0 | 28.1 | **9.4×** |
| 0.50 | 13.1 | 32.8 | 2.5× |
| 0.32 (h = 4000) | 53.1 | 175.0 | **3.3×** |

To jest regresja dużo wyraźniejsza od zmiany skuteczności i **dyskwalifikuje ten
model do użycia na sprzęcie**. Interpretacja: polityka nauczyła się napierać
mocniej, żeby radzić sobie z możliwym niskim wzmocnieniem, i przy wzmocnieniu
nominalnym wjeżdża w tablicę. Jest to dokładnie ta klasa zachowania, którą
`collision_cost = 5.0` miał tłumić (6.18) — randomizacja ją przywróciła.

#### Błąd w kryterium i jego sprostowanie

Pierwotne kryterium mierzyło przy `h = 1500` także poziom `0.32`. To było
**nieosiągalne z definicji**: baza kończy sukcesem w 561 krokach przy wzmocnieniu
nominalnym, więc przy `0.32` ten sam manewr wymaga ok. 1753 kroków. Liniowość
potwierdzona niezależnie — model po fine-tunie przy `0.5` kończył w 1174 krokach
wobec przewidywanych 1122.

Pomiar powtórzono przy `h = 4000`. **Hipoteza o horyzoncie obalona**: przy `0.32`
nadal 0/25 dla obu modeli. Awaria przy niskim wzmocnieniu nie jest brakiem czasu,
tylko trwałym zacięciem — baza zacina się w 19 z 25 epizodów i nie wciska
**ani jednego** przycisku. Potwierdza to tezę z początku rozdziału: to nie jest
„to samo, tylko wolniej", tylko inna pętla sprzężenia.

#### Co jednak zadziałało

Skuteczność pełnej sekwencji przesłania efekt widoczny w postępie cząstkowym:

| pomiar | model | wciśnięte/ep | zacięcia |
|---|---|---|---|
| `h=4000`, gain 0.50 | baza | 1.08 | 2/25 |
| | po fine-tunie | **1.80** | 2/25 |
| `h=4000`, gain 0.32 | baza | 0.00 | **19/25** |
| | po fine-tunie | **0.12** | **10/25** |

Randomizacja **zmniejszyła zacinanie się o połowę** przy `0.32` (19 → 10) i
podniosła liczbę wciśniętych przycisków o ok. 70 % przy `0.5`. Mechanizm działa
w zamierzonym kierunku, tylko efekt jest za słaby, żeby domknąć sekwencję
pięciu przycisków, a koszt w kolizyjności go przewyższa.

#### Wnioski

1. **Model `gain_rnd` NIE zastępuje `ft_sc1_v23_long`.** Model na sprzęt pozostaje
   bez zmian.
2. **Randomizacja wzmocnienia jako taka nie jest obalona** — jej sygnatura jest
   widoczna w postępie cząstkowym i w zacięciach. Obalona jest ta konkretna
   konfiguracja: zakres `[0.3, 1.2]` przy budżecie 2.8M i niezmienionej
   `collision_cost`.
3. **Prawdopodobna przyczyna porażki: zakres za szeroki na ten budżet.**
   Sześć osi losowanych niezależnie w przedziale niemal czterokrotnym to bardzo
   szerokie zadanie; 2.8M kroków to ok. 18 % budżetu, za który powstała baza.
4. **Do sprawdzenia, gdyby wracać do tematu:** węższy zakres (np. `[0.6, 1.1]`),
   curriculum rozszerzające go w trakcie, oraz podniesienie `collision_cost`
   razem z randomizacją — bez tego polityka kupuje odporność napieraniem.
   To jednak **czwarta próba naprawy zachowania przez zmianę treningu** i
   obowiązuje zasada z 6.20: kolejne podejście wymaga uzasadnienia mocniejszego
   niż „spróbujmy innych liczb".
5. **Wniosek dla sim2real jest mimo wszystko pozytywny:** zmierzono, że polityka
   trenowana na jednym mechanizmie traci całą skuteczność przy wzmocnieniu 0.32
   i że nie da się tego nadrobić czasem. To jest wynik sam w sobie i argument za
   tym, żeby na sprzęcie **zmierzyć wzmocnienie mechanizmu przed uruchomieniem
   polityki**, a nie po.

Artefakty: `logs/board_6dof/gain_rnd/ppo_board_final.zip` (18.92M),
`best_model/best_model.zip`, CSV-e porównań w katalogu roboczym sesji.


### 6.31. Limity prędkości stawów z firmware Gen3 — najtwardsze ograniczenie transferu (2026-09-12)

#### Skąd liczby

Limitów na sprzęcie nie dało się zmierzyć samodzielnie, więc przyjęto oficjalne
repozytorium producenta jako źródło. To **założenie**, nie pomiar.

> **SPROSTOWANIE (2026-09-12, w trakcie rozdziału).** Pierwsza wersja tego
> rozdziału przyjmowała **1.3963 / 1.2218 rad/s** z PR #241, który zmieniał tagi
> `<velocity>` w `gen3_macro.xacro`. **Wartości wiążące są inne i tkwią
> w osobnym pliku**, `kortex_description/arms/gen3/6dof/config/joint_limits.yaml`:
>
> ```
> maximum_velocities:    0.8727 rad/s  × 6   (= 50 °/s, zgodne z kartą katalogową)
> maximum_accelerations: 1.0 (j1–j3), 10.0 (j4–j6) rad/s²
> ```
>
> Oraz `twist_limits.yaml` dla sterowania kartezjańskiego:
> ```
> maximum_linear_velocity: 0.5      maximum_angular_velocity: 1.74
> maximum_linear_acceleration: 0.4  maximum_angular_acceleration: 0.4
> ```
>
> Prawdziwy limit prędkości jest więc **1.6× ciaśniejszy**, jednakowy dla
> wszystkich sześciu stawów. Wszystkie liczby w sekcjach „Polityka żąda więcej"
> i „Krok 1/2" poniżej pochodzą ze **starego, zbyt luźnego założenia** i są
> **dolnym oszacowaniem** problemu. Pomiar na właściwych limitach niżej.

Dla porządku, źródłem pierwotnego (błędnego) założenia był PR #241
„Joint limits modifications", którego uzasadnienie brzmi: *„The new joint limits
reflect the ones in the robot's firmware. This way we avoid the mismatch between
the virtual representation and reality."*

#### Polityka żąda więcej, niż robot potrafi

Pomiar na modelu 15.91M, 8 epizodów, 6324 kroki:

| staw | mediana | p95 | max | limit firmware | % kroków ponad limitem |
|---|---|---|---|---|---|
| j1 | 0.053 | 0.380 | 0.560 | 1.3963 | 0.0 % |
| j2 | 0.125 | 0.666 | 2.072 | 1.3963 | 0.1 % |
| j3 | 0.292 | 1.287 | 3.322 | 1.3963 | 3.7 % |
| j4 | 0.524 | 1.819 | 12.300 | 1.2218 | 16.4 % |
| j5 | 0.342 | 1.458 | 3.635 | 1.2218 | 8.6 % |
| j6 | 1.165 | 2.471 | 10.092 | 1.2218 | **46.9 %** |

**W 59.2 % kroków co najmniej jeden staw przekracza możliwości sprzętu.**
Rozkład problemu jest wymowny: ramię mieści się prawie zawsze, **nadgarstek nie**.
To te same stawy, które realizują obrót, i zgadza się to z sim2sim, gdzie w Webots
obrót padał mocniej niż translacja (6.29).

Uwaga niezależna: Webots MASKOR miał limity `3.0` / `4.0` rad/s, czyli **2.1×
luźniejsze niż firmware**. Symulator walidacyjny kłamał na naszą korzyść.
Sprowadzone do wartości firmware'u (krok 3 poniżej).

#### Implementacja: poprawka wierności, nie kara

MuJoCo nie zna limitu prędkości, więc `ButtonBoardEnv._pre_action()` nakłada
saturację na `qvel` przed każdym krokiem fizyki. Modeluje to napęd, który
po prostu nie potrafi szybciej.

**To NIE podpada pod zakaz z 6.20.** Nagroda jest nietknięta, nic nie jest
randomizowane. Jest to ta sama klasa zmiany co sprowadzenie geometrii z Webotsa
(6.24): symulator zaczyna odwzorowywać ograniczenie, które na sprzęcie istnieje.

Parametr `joint_vel_limits` (6 wartości albo `None`, domyślnie `None`),
w `compare_models.py` flaga `--hw-limits`.

#### ⚠ NIESZCZELNA IMPLEMENTACJA LIMITU — wykryta 2026-09-13

Test mechanizmu kurikulum (6.32) wykazał, że opisana wyżej saturacja `qvel`
**przed** krokiem fizyki **nie egzekwowała limitu na nadgarstku**. Przy limicie
`0.8727` i szarpanej akcji obserwowane maksima prędkości:

| staw | j2 | j3 | j4 | j5 | j6 |
|---|---|---|---|---|---|
| max \|qvel\| [rad/s] | 0.887 | 1.055 | **2.430** | **2.263** | **2.524** |
| krotność limitu | 1.02 | 1.21 | **2.78** | **2.59** | **2.89** |

Przyczyna: stawy nadgarstka mają `armature 0` i `damping 0.01` (`j1` ma
`armature 5.0`), a robosuite z `lite_physics=True` całkuje w `step2`. Lekkie
ogniwo pod momentem OSC przyspieszało w jednym podkroku 2 ms ponad limit,
a pozycja przesuwała się z tą przekroczoną prędkością.

**Skutek dla wyników tego rozdziału.** Wszystkie pomiary i treningi Z NAŁOŻONYM
limitem odbyły się w obwiedni **luźniejszej niż firmware na nadgarstku**:
Krok 1 (27/40 → 1/40), Krok 2 (`hwlim`), scratch `hwlim_s1`, diagnostyka
`depress_ft` (docisk, przemiatanie horyzontu, wzmocnienia 1.00× / 0.60× / 0.69×).
Są to wyniki **optymistyczne** względem prawdziwego sprzętu — rzeczywista
degradacja na nadgarstku jest najpewniej co najmniej tak duża.

**Nieskażone** pozostają pomiary rozkładu prędkości polityki bez limitu
(81.2 % kroków ponad 0.8727, 88 % ponad limitem przyspieszeń), bo nie używały
saturacji.

Naprawa i jej weryfikacja: rozdz. 6.32.

#### Krok 1 — ile kosztują limity (model 15.91M)

Pary, n = 40, h = 1500, ten sam model, jedyna różnica to limity:

| | bez limitów | z limitami |
|---|---|---|
| sukcesy | **27/40** | **1/40** |
| wciśnięte/ep | 4.05 | 1.18 |
| kroki kolizji/ep | 16.2 | **75.5** |
| misuse/ep | 0.2 | 13.2 |

26 epizodów przegranych wyłącznie przez limity, 0 odwrotnie, **p = 2.98e-08**.

Drugi objaw jest groźniejszy od spadku skuteczności. **Kolizyjność rośnie
4.7×, a użycie ramienia zamiast palców 66×.** Polityka obcinana w prędkości
przewraca się na tablicę — na sprzęcie byłoby to uderzanie w omniboard.

#### Krok 2 — fine-tune pod limitami: WYNIK MIESZANY

`ppo_board_6dof_hwlim.yaml`, 3M kroków od 15.91M do 18.91M, 5 h.
Zmienna niezależna: wyłącznie `joint_vel_limits`.

| pomiar | baza | hwlim | tylko baza | tylko nowy | p (pary) |
|---|---|---|---|---|---|
| limity HW, h = 1500 | 1/40 | 5/40 | 1 | 5 | 0.22 |
| limity HW, h = 2000 | 3/40 | 5/40 | 3 | 5 | 0.73 |
| **bez limitów, h = 1500** | **27/40** | **6/40** | 22 | 1 | **5.7e-06** |

| pomiar | kolizje baza | kolizje hwlim | |
|---|---|---|---|
| limity HW, h = 1500 | 75.5 | **2.8** | **27×** |
| limity HW, h = 2000 | 127.2 | **6.7** | 19× |
| bez limitów, h = 1500 | 16.2 | 8.5 | 1.9× |

**Kryterium skuteczności NIESPEŁNIONE.** Założono > 40/100 przy h = 1500;
wyszło 12/100, nieistotnie wobec bazy. Własne kryterium stopu z nagłówka
configu („jeśli w ciągu 1.5M sukces nie przekroczy ~20 %, fine-tune nie
wystarcza") **zostało przekroczone w dół** po pełnych 3M.

**Kryterium kolizyjności SPEŁNIONE z dużym zapasem.** Założono < 20 kroków/ep;
wyszło **2.8**, czyli 27× lepiej od bazy i lepiej niż baza osiąga nawet
w warunkach nominalnych (16.2). To najsilniejsza poprawa kolizyjności w całym
projekcie. Misuse spadł z 13.2 na 0.1 kroku/ep, zacięcia z 10/40 na 4/40.

**Koszt: utrata nominału.** Bez limitów nowy model daje 6/40 wobec 27/40 bazy
(p = 5.7e-06). Model jest wyspecjalizowany pod obwiednię sprzętową i nie
zastępuje bazy w warunkach nieograniczonych.

**Horyzont nie jest wąskim gardłem.** Przy h = 2000 nowy model nadal daje 5/40,
a sukcesy przychodzą w 1130 krokach. Porażki to 15 epizodów z zerem wciśnięć —
to nie brak czasu, tylko nieumiejętność.

#### Krok 3 — Webots sprowadzony do firmware'u

`webots_ros2_spot/resource/moveit_joint_limits.yaml`: prędkości `3.0` → `1.3963`
(j1–j3) i `4.0` → `1.2218` (j4–j6). Przyspieszenia zostawione podniesione
(10.0 / 15.0), bo firmware ich nie podaje, a oryginalne 0.7 / 1.5 dławiły Servo.

Skutek uboczny: Webots będzie jeszcze wolniejszy niż zmierzone `0.32×`.
Jest to poprawne. Sim2sim w Webots przestaje być testem skuteczności, a zostaje
testem percepcji, mostu obserwacji i nadzorcy — czyli tym, po co go wybrano.

#### Pomiar na WŁAŚCIWYCH limitach (0.8727 rad/s)

Ten sam model 15.91M, te same 6324 kroki, limit `0.8727` dla wszystkich stawów:

| staw | mediana | p95 | max | % ponad 0.8727 | % ponad starym założeniem |
|---|---|---|---|---|---|
| j1 | 0.053 | 0.380 | 0.560 | 0.0 % | 0.0 % |
| j2 | 0.125 | 0.666 | 2.072 | 1.7 % | 0.1 % |
| j3 | 0.292 | 1.287 | 3.322 | 14.2 % | 3.7 % |
| j4 | 0.524 | 1.819 | 12.300 | 31.1 % | 16.4 % |
| j5 | 0.342 | 1.458 | 3.635 | 18.0 % | 8.6 % |
| j6 | 1.165 | 2.471 | 10.092 | **64.5 %** | 46.9 % |

**81.2 % kroków** przekracza limit prędkości, nie 59.2 %.

Przyspieszenia są jeszcze gorsze. Wobec `1.0` (j1–j3) i `10.0` (j4–j6) rad/s²:

| staw | mediana a | p95 | limit | % ponad |
|---|---|---|---|---|
| j1 | 0.153 | 1.40 | 1.0 | 7.4 % |
| j2 | 1.635 | 6.97 | 1.0 | 63.9 % |
| j3 | 4.847 | 21.99 | 1.0 | **76.9 %** |
| j4 | 9.037 | 40.43 | 10.0 | 47.3 % |
| j5 | 7.556 | 34.10 | 10.0 | 41.9 % |
| j6 | 12.298 | 58.06 | 10.0 | 56.0 % |

**88.0 % kroków** wychodzi poza obwiednię przyspieszeń. Mediana na `j3` jest
prawie **5× ponad limitem**.

**Świadoma decyzja: przyspieszeń NIE nakładamy w treningu.** Prędkość `0.8727`
zgadza się z kartą katalogową (50 °/s), więc jest niemal na pewno limitem
firmware'u. Wartości `1.0` / `10.0` pochodzą z tego samego pliku, ale równie
dobrze mogą być limitami **planera MoveIt** używanymi do parametryzacji czasowej,
a nie twardym ograniczeniem napędu. Nie ograniczamy symulatora liczbą, której
pochodzenia nie jesteśmy pewni — `joint_acc_limits` istnieje w `ButtonBoardEnv`,
ale domyślnie jest wyłączone. **Do zweryfikowania na sprzęcie.**

#### Scratch z limitami (etap 1) i diagnoza: co dokładnie się psuje

`ppo_board_6dof_hwlim_s1.yaml`, **od zera**, 8M kroków, kurikulum jak w 6.17
(chwytak swobodny, bez bramki palcowej, `collision_cost` 0.5,
`action_rate_cost` 0), plus `log_std_max` od początku. Wynik: **0/40**, zero
wciśnięć na wszystkich pięciu przyciskach, 36/40 epizodów zakończonych
zacięciem, gładkość 0.28 (akcja prawie stała).

Trzy pomiary diagnostyczne, wszystkie na `depress_ft` — modelu, który **bez
limitów** działa (80/100 w 6.17), żeby oddzielić „zadanie niewykonalne" od
„ten bieg się nie nauczył".

**1. Wykonalność docisku.** Ten sam model, 12 epizodów, protokół etapu 1:

| | bez limitów | z limitami |
|---|---|---|
| min. dystans do celu, mediana | 5.0 mm | 17.5 mm |
| max. głębokość wciśnięcia, mediana | 13.1 mm | **12.4 mm** |
| epizody z dotknięciem grzybka | 12/12 | **12/12** |
| epizody z przekroczeniem progu 12 mm | 11/12 | **8/12** |

**Docisk pod limitami DZIAŁA.** Hipoteza o fizycznej niewykonalności jest
obalona. Nie ma potrzeby modelowania płytki dociskowej ani modyfikacji chwytaka.

**2. Czy to brak czasu.** Przemiatanie horyzontu, 20 epizodów na punkt:

| limity | h = 1000 | h = 2000 | h = 3000 | h = 4000 |
|---|---|---|---|---|
| brak — sukcesy | 10/20 | 15/20 | 17/20 | **18/20** |
| brak — wciśnięte/ep | 3.70 | 4.60 | 4.70 | 4.80 |
| 0.8727 — sukcesy | 0/20 | 0/20 | 0/20 | **0/20** |
| 0.8727 — wciśnięte/ep | 0.55 | 0.70 | 0.75 | **0.75** |

**Hipoteza o horyzoncie OBALONA.** Czterokrotne wydłużenie epizodu nie daje nic,
liczba wciśnięć nasyca się na 0.75 z pięciu. Bez limitów ta sama polityka
dochodzi do 4.80.

> Uwaga metodologiczna: wzorzec wciśnięć per przycisk (`7, 2, 1, 2, 2`) wyglądał jak
> sygnatura kończącego się czasu i tak go początkowo odczytano. Był to błędny
> odczyt — to sygnatura **zatrzymania po pierwszym przycisku**. Rozstrzygnął
> dopiero pomiar, nie interpretacja.

**3. Gdzie się psuje.** Ramię wciska **pierwszy** przycisk w ok. 70 % epizodów,
po czym nie przechodzi do następnego. Przejście między gniazdami wymaga dużego
obrotu nadgarstka, a obrót jest jedyną osią realnie dławioną: zmierzone
wzmocnienie translacji pod limitami to **1.00×**, obrotu `+X` **0.60×**,
obrotu `+Y` **0.69×**.

Zadanie nie jest więc ani niewykonalne, ani wolniejsze — jest **rozspójnione**:
pojedynczy docisk zachowuje się prawie normalnie, a sekwencja pięciu przycisków
się rozpada.

#### Błąd metodyczny do zapamiętania

Trzynastogodzinny trening `hwlim_s1` został uruchomiony **przed** testem
wykonalności, który zajął dziesięć minut. Test pokazał, że zadanie jest
wykonalne, ale inaczej trudne, niż zakładano — a więc bieg był oparty na
niesprawdzonej przesłance.

**Reguła:** przed treningiem w zmienionej obwiedni (limity, geometria, mechanizm)
najpierw przepuścić przez nią **znany dobry model** i zmierzyć, co się psuje.
Dopiero potem projektować bieg.

To jest rozszerzenie zasady z 6.30 o skalowaniu horyzontu — obie należą do
domyślnego protokołu pomiaru, a nie do opisu pojedynczego rozdziału.

#### Wnioski

1. **Limity prędkości stawów są najtwardszym zidentyfikowanym ograniczeniem
   transferu**, twardszym od geometrii i od szumu percepcji. Kosztują 27/40 → 1/40
   przy modelu, który poza nimi jest sprawny.
2. **Fine-tune nie wystarcza.** 3M kroków dało 12/100. Zadanie w obwiedni
   sprzętowej jest jakościowo inne, nie trudniejszą wersją tego samego.
3. **Ale kierunek jest słuszny** — dowodzi tego kolizyjność. Model wytrenowany
   z limitami jest w tej obwiedni **bezpieczny** (2.8 kroku/ep), podczas gdy baza
   jest niebezpieczna (75.5). Gdyby wybierać dziś model na sprzęt, to mimo
   niższej skuteczności `hwlim` jest jedynym, którym wolno ruszyć robota.
   > **SPROSTOWANIE (6.32, 2026-09-13):** wniosek nieważny. Kolizyjność 2.8 była
   > artefaktem nieszczelnego limitu przy błędnych wartościach 1.3963 / 1.2218.
   > Pod naprawionym limitem 0.8727 `hwlim` ma 0/40 sukcesów i **60.3** kroku
   > kolizji/ep — więcej niż baza. Żaden model nie nadaje się dziś na sprzęt.
4. **Następny krok to scratch Z limitami od zera**, nie kolejny fine-tune.
   Baza 15.91M niesie 16M kroków nawyków wyuczonych poza obwiednią i to one
   są kotwicą. Budżet rzędu 15M, tak jak przy bazie.
5. **Do rozważenia równolegle, strukturalnie**: obniżyć `output_max` dla obrotu
   w OSC z 0.5 rad. Skoro nadgarstek przekracza limit w 47 % kroków, polityka
   jest zachęcana do żądań, których nigdy nie dostanie. To zmiana przestrzeni
   akcji, nie nagrody.
6. **Założenie do zweryfikowania na sprzęcie:** że limity z PR #241 są
   rzeczywiście egzekwowane przez firmware i że `twist_controller` z `ros2_kortex`
   nie ma dodatkowych ograniczeń. Cały ten rozdział stoi na tym założeniu.

Artefakty: `logs/board_6dof/hwlim/ppo_board_final.zip` (18.91M),
`training/configs/ppo_board_6dof_hwlim.yaml`.
### 6.32. Kurikulum po limicie prędkości i naprawa nieszczelnego limitu (2026-09-13)

#### Plan biegu

Diagnoza z 6.31 wskazała problem **odkrycia**, nie zdolności: scratch z limitem
od zera dojeżdżał do przycisku, ale nigdy nie dociskał, bo shaping głębokości
odpala się dopiero po kontakcie z grzybkiem. Zamiast kolejnego scratchu —
fine-tune z `depress_ft` (umie dociskać) z limitem zacieśnianym liniowo
**2.0 → 0.8727 rad/s**. Zadanie i kryterium docisku bez zmian: robot ma się
wyrównać z osią wciskania i docisnąć. Świadomie odrzucono modelowanie płytki
dociskowej i szukanie tolerancji kątowej grzybka — oba to obejście własnego
modelu, a nie rozwiązanie zadania.

Config: `training/configs/ppo_board_6dof_hwlim_curr.yaml`.

#### Mechanizm kurikulum

`JointVelLimitCurriculum` w `train_board.py` zmienia limit w ośmiu podprocesach
po każdym rolloucie. Dwie pułapki, obie obsłużone jawnie:

- **`vec_env.set_attr` byłby cichym no-opem.** W gymnasium 0.29 `Wrapper`
  (np. `Monitor`) ma `__getattr__`, ale nie ma `__setattr__` — atrybut trafiłby
  na `Monitor`, a fizyka zostałaby bez zmian. Dlatego `RobosuiteGymWrapper`
  dostał publiczne `set_joint_vel_limits` / `get_joint_vel_limits`, wołane przez
  `env_method`, a callback **odczytuje wartość z powrotem** ze wszystkich
  podprocesów i przerywa trening wyjątkiem przy rozjeździe.
- **Wznowienie.** Postęp liczony od `num_timesteps` w chwili startu biegu,
  nie od zera. Test przy liczniku 10M: kolejne limity `2.0 → 1.4364 → 0.8727`,
  końcowy odczyt z obu podprocesów `0.8727`.

Środowiska treningowe startują z limitem luźnym, **ewaluacja od początku liczy
się przy docelowym 0.8727** — `best_model` ma być najlepszy w obwiedni sprzętowej.

#### Usterka wykryta przy teście: limit nie trzymał na nadgarstku

Ten sam test sprawdzał wpływ na fizykę i wykazał, że dotychczasowa saturacja
`qvel` przed krokiem fizyki przepuszczała nadgarstek do **2.9× limitu**
(tabela w 6.31). Przyczyny:

| czynnik | wartość |
|---|---|
| podkroków fizyki na krok sterowania | 25 (`0.05 / 0.002`) |
| ścieżka całkowania | `lite_physics = True` → `sim.step1()` / `sim.step2()` |
| integrator | `mjINT_EULER` (półjawny) |
| `j1`: armature / damping | 5.0 / 0.1 |
| `j4–j6`: armature / damping | **0.0 / 0.01**, moment ±9 N·m |

Nadgarstek bez armatury przyspieszał w jednym podkroku 2 ms ponad limit,
a pozycja przesuwała się z przekroczoną prędkością.

#### Naprawa: limit egzekwowany po całkowaniu

Hak na `sim.step` **i** `sim.step2` (przy `lite_physics` robosuite woła `step2`
— hak na samo `step` byłby martwy), instalowany w `_initialize_sim`, bo
`hard_reset` tworzy nowy obiekt `sim` przy każdym resecie:

```
q_prev, v_prev = qpos, qvel        # przed całkowaniem
orig_step()
v = clip(qvel, -L, +L)             # (+ opcjonalnie clip przyspieszenia)
qvel = v
qpos = q_prev + v · dt
```

Przy integratorze Euler (`q_{t+1} = q_t + v_{t+1}·dt`) jest to **dokładnie** ruch
z prędkością nie większą niż limit — także w pozycji, a nie tylko w odczycie.
Stawy ramienia to zawiasy z `qposadr == dofadr == [0..5]`, więc indeksy pozycji
i prędkości się pokrywają.

#### Weryfikacja

Szarpana akcja przez 300 kroków. Sprawdzane trzy miary, bo sam odczyt `qvel`
dałoby się „naprawić" korektą bez zmiany ruchu:

| warunek | obs | każdy podkrok | z przyrostu pozycji |
|---|---|---|---|
| brak limitu | 6.687 | 7.226 | 6.837 |
| limit 2.0, epizod 1 | 2.0000 | 2.0000 | 2.0000 |
| limit 2.0, epizod 2 (nowy `sim`) | 2.0000 | 2.0000 | 2.0000 |
| limit 0.8727, epizod 1 | 0.8727 | 0.8727 | 0.8727 |
| limit 0.8727, epizod 2 (nowy `sim`) | 0.8727 | 0.8727 | 0.8727 |
| zmiana 2.0 → 0.8727 w locie | 0.8727 | 0.8727 | 0.8727 |

Stawy dochodzą **równo** do limitu (np. `[0.58, 0.87, 0.87, 0.87, 0.87, 0.87]`),
a nie zamarzają — hak ogranicza ruch, nie blokuje go.

#### Konsekwencja metodyczna

Bez testu wpływu na fizykę 6-godzinny bieg wystartowałby na obwiedni, której
nie egzekwowaliśmy, a wszystkie wnioski z 6.31 „z limitami" poszłyby do pracy
jako fakty o sprzęcie. **Każdy nowy mechanizm ograniczający (limit, saturacja,
randomizacja) trzeba weryfikować na skutku fizycznym, nie na odczycie
parametru.** To trzecia reguła protokołu, obok skalowania horyzontu (6.30)
i przepuszczenia znanego modelu przez nową obwiednię (6.31).

Przed startem biegu powtarzane są skażone pomiary z 6.31 na naprawionym limicie
(wyniki niżej).

#### Powtórka skażonych pomiarów na naprawionym limicie

**Wzmocnienia osi** (25 kroków stałej akcji od pozy home, chwytak zamknięty,
bez szumu):

| ruch | bez limitu | skażony limit | **naprawiony 0.8727** | stosunek |
|---|---|---|---|---|
| translacja `+Z` [m/krok] | 0.0129 | 0.0129 | **0.0129** | **1.00** |
| obrót `+X` [°/krok] | 4.150 | 2.475 | **2.216** | **0.53** |
| obrót `+Y` [°/krok] | 3.508 | 2.419 | **2.066** | **0.59** |
| obrót `+Z` [°/krok] | 5.160 | — | **2.475** | **0.48** |

**Wykonalność docisku `depress_ft`** (12 epizodów, protokół etapu 1, h = 600):

| | bez limitu | skażony limit | **naprawiony 0.8727** |
|---|---|---|---|
| min. dystans do celu, mediana | 5.0 mm | 17.5 mm | **25.2 mm** |
| max. głębokość, mediana | 13.1 mm | 12.4 mm | **12.3 mm** |
| epizody z dotknięciem grzybka | 12/12 | 12/12 | **12/12** |
| epizody z przekroczeniem 12 mm | 11/12 | 8/12 | **7/12** |

**Diagnoza z 6.31 przetrwała naprawę jakościowo**, liczby są nieco gorsze —
zgodnie z oczekiwaniem, bo skażony limit był luźniejszy na nadgarstku:
translacja nietknięta, obrót spada do ~0.5×, a docisk pod prawdziwym limitem
**nadal działa**. To spełnia regułę protokołu dla najtrudniejszego punktu
kurikulum (0.8727), więc bieg został uruchomiony przed dokończeniem pozostałych
powtórek, które służą dokumentacji i ewentualnemu dostrojeniu harmonogramu.

**Bieg uruchomiony 2026-09-13:** `ppo_board_6dof_hwlim_curr.yaml`, `--resume
logs/board_6dof/depress_ft/ppo_board_final.zip` (14.23M), `--timesteps 4000000`,
katalog `logs/board_6dof/hwlim_curr`, TensorBoard `ppo_board_6dof_hwlim_curr_0`.

**Weryfikacja startu biegu (TensorBoard, pierwsze iteracje).** Log standardowy
jest pusty, bo `conda run` buforuje wyjście — potwierdzenie z plików zdarzeń.

| iteracja | krok | limit (log) | limit (wzór) | `train/std` | `approx_kl` | `clip_fraction` |
|---|---|---|---|---|---|---|
| rollout 1 | 14 242 240 | 1.9926 | 1.9926 | — | — | — |
| 1 | 14 258 624 | 1.9852 | 1.9852 | 1.000 | **1035** | **1.000** |
| 2 | 14 275 008 | 1.978 | 1.9779 | 1.000 | 0.020 | 0.135 |
| 3 | 14 291 392 | 1.970 | 1.9705 | 1.000 | 0.018 | 0.104 |

Wzór: `limit = 2.0 − frac · (2.0 − 0.8727)`, `frac = (krok − 14 225 856) / 2 500 000`.
Kurikulum liczy postęp od licznika wznowienia, a nie od zera, zgodnie z testem.

**Clamp `log_std` działa od pierwszej iteracji** — `train/std = 1.0`, podczas gdy
`depress_ft` miał `σ` od 8.7 do 26.6.

**Skok KL w iteracji 1 jest artefaktem, nie rozbieżnością.** `LogStdClamp` działa
na końcu rolloutu, więc pierwszy rollout zebrała jeszcze polityka z eksplodowanym
`σ ≈ 15`. Trening porównuje te próbki z polityką o `σ = 1` — stosunek
prawdopodobieństw jest astronomiczny, obcinane jest wszystko, a `target_kl`
przerywa aktualizację na starcie. Od iteracji 2 rollouty pochodzą z `σ = 1`
i KL wraca do rzędu setnych. **Reguła:** przy wznawianiu modelu z eksplodowanym
`σ` pod `log_std_max` jednorazowy skok KL jest oczekiwany; sprawdzać, że wraca
do normy w następnym zapisie. Gdyby nie wrócił, polityka nie aktualizowałaby się
wcale, a trening wyglądałby z zewnątrz na zdrowy.

**Do obserwacji, bez interpretacji:** `rollout/ep_rew_mean` w pierwszych czterech
iteracjach (~65k kroków) spada `0.564 → 0.390 → 0.302 → 0.166`. Nakładają się
tu cztery zmiany naraz — zacieśniany limit, spadek `σ` z ~15 do 1, horyzont
1000 → 2000 i obecny szum zamiast szumu z warunków `depress_ft` — a nagroda
w tym środowisku słabo mówi o skuteczności (6.30). Ocena dopiero przy
checkpoincie +1.5M przez `compare_models`.

#### Powtórka Kroku 1 na naprawionym limicie

Pary n = 40, h = 1500, domyślny protokół `compare_models` (chwytak zamknięty,
bramka palcowa). Przebieg bez limitu powtórzony w tej samej sesji dał **identyczne
liczby** jak w 6.31 (27/40 i 6/40, kolizje 16.2 i 8.5) — bez limitu hak jest
nieaktywny, ziarna deterministyczne, więc to potwierdzenie powtarzalności po naprawie.

Kolumna „6.31" to pomiar przy **błędnych limitach 1.3963 / 1.2218 i nieszczelnej
saturacji** — skażony podwójnie.

| model | pomiar | bez limitu | 6.31 | **naprawiony 0.8727** |
|---|---|---|---|---|
| baza 15.91M | sukcesy | 27/40 | 1/40 | **0/40** |
| | wciśnięte/ep | 4.05 | 1.18 | **0.075** |
| | kroki kolizji/ep | 16.2 | 75.5 | **41.5** |
| | misuse/ep | 0.23 | 13.2 | **14.93** |
| `hwlim` 18.91M | sukcesy | 6/40 | 5/40 | **0/40** |
| | wciśnięte/ep | 1.68 | 1.58 | **0.225** |
| | kroki kolizji/ep | 8.5 | 2.8 | **60.3** |
| | misuse/ep | 0.05 | 0.1 | **1.35** |

| porównanie (pary) | tylko pierwszy | tylko drugi | p |
|---|---|---|---|
| baza: bez limitu vs limit | 27 | 0 | **1.5e-08** |
| `hwlim`: bez limitu vs limit | 6 | 0 | **0.031** |
| pod limitem: baza vs `hwlim` | 0 | 0 | 1 |

**Wnioski.**

1. **Pod prawdziwym limitem firmware żaden istniejący model nie wykonuje zadania**
   — 0/40 dla obu.
2. **SPROSTOWANIE wniosku z 6.31** („`hwlim` jest jedynym modelem, którym wolno ruszyć
   robota", 2.8 kroku kolizji/ep). Była to wyłącznie cecha nieszczelnego limitu.
   Pod naprawionym limitem `hwlim` zderza się z tablicą **częściej niż baza**
   (60.3 wobec 41.5 kroku/ep). **Na dziś żaden model nie nadaje się na sprzęt.**
3. Skażone pomiary były optymistyczne **w skuteczności i w bezpieczeństwie**,
   zgodnie z kierunkiem błędu przewidzianym w ostrzeżeniu w 6.31.
4. `hwlim` trenowano w obwiedni, w której nadgarstek mógł kręcić się do ~2.9× szybciej.
   Pod realnym limitem jego wyuczone ruchy się nie mieszczą. **Model trenowany
   w luźniejszej obwiedni nie przenosi się nawet do nieco ciaśniejszej** — to
   bezpośredni argument, że trening musi odbywać się w obwiedni prawdziwej, czyli
   za biegiem `hwlim_curr`.

Artefakty (trwałe, poza katalogiem roboczym): `logs/board_6dof/eval_2026-09-13/`
— `fix_nolim1500.csv`, `fix_hw1500.csv`, `krok1_pairs.py`.

#### `depress_ft` w punktach kurikulum (naprawiony limit)

Protokół etapu 1 (chwytak swobodny, bez bramki), `random_order`, h = 2000,
20 epizodów na punkt:

| limit [rad/s] | sukcesy | wciśnięte/ep |
|---|---|---|
| brak | 15/20 | 4.60 |
| **2.0 (start kurikulum)** | **2/20** | **1.85** |
| 1.5 | 0/20 | 0.70 |
| 1.2 | 0/20 | 0.50 |
| 0.8727 (cel) | 0/20 | 0.15 |

**Założenie startu kurikulum jest słabsze, niż przyjęto.** Start 2.0 miał być
punktem, w którym `depress_ft` zachowuje umiejętność i uczy się wykonywać ją
wolniej. Pod naprawionym limitem już przy 2.0 skuteczność spada 15 → 2/20,
a wciśnięcia 4.60 → 1.85; sukcesy znikają przed 1.5.

**Błąd kolejności.** Bieg uruchomiono po teście wykonalności docisku przy 0.8727,
a przed tą krzywą, z uzasadnieniem, że służy już tylko dostrojeniu harmonogramu.
Krzywa pokazuje, że wybór punktu startowego miał znaczenie. To naruszenie reguły
z 6.31 w wersji słabszej — model przepuszczono przez punkt docelowy obwiedni,
ale nie przez punkt startowy.

**Konsekwencja dla `hwlim_curr`.** Kurikulum startuje w obszarze już zdegradowanym,
a limit 1.5 (0/20 dla `depress_ft`) przypada po ~1.11M kroków. Nie przesądza to
wyniku — PPO uczy się w nowej obwiedni, a krzywa dotyczy zamrożonej polityki —
ale checkpoint +1.5M wypada przy limicie ~1.32, gdzie model startowy nie ma już
sukcesów. **Kryterium na tym checkpoincie:** wciśnięcia/ep przy bieżącym limicie
wyraźnie powyżej `depress_ft` przy 1.2–1.5 (0.50–0.70).

#### Rozkład prędkości stawów `depress_ft` bez limitu — wybór punktu startowego

Protokół etapu 1, h = 1000, 10 epizodów, 8 507 kroków, `|qvel|` z obserwacji:

| staw | mediana | p90 | p95 | p99 | max |
|---|---|---|---|---|---|
| j1 | 0.099 | 0.320 | 0.441 | 0.676 | 1.345 |
| j2 | 0.192 | 0.790 | 1.057 | 1.644 | 3.387 |
| j3 | 0.558 | 1.586 | 2.031 | 3.228 | 6.765 |
| j4 | 0.795 | 2.188 | 2.552 | 3.963 | 17.99 |
| j5 | 0.313 | 1.714 | 2.168 | 2.835 | 4.255 |
| j6 | 1.244 | 2.473 | 2.893 | 4.453 | 16.75 |

Odsetek kroków, w których limit obciąłby ruch:

| limit [rad/s] | ≥ 1 staw | j3 | j4 | j5 | j6 |
|---|---|---|---|---|---|
| 0.8727 | 87.1 % | 33.1 | 46.4 | 27.3 | 64.3 |
| 1.2 | 77.2 % | 19.7 | 33.4 | 18.7 | 51.7 |
| 1.5 | 63.6 % | 11.6 | 24.6 | 12.9 | 40.4 |
| **2.0** | **37.3 %** | 5.2 | 13.5 | 6.4 | 21.5 |
| 2.5 | 16.2 % | 2.6 | 5.4 | 2.6 | 9.5 |
| **3.0** | **6.9 %** | 1.4 | 2.5 | 0.7 | 4.3 |
| **4.0** | **2.2 %** | 0.5 | 1.0 | 0.1 | 1.4 |
| 5.0 | 0.9 % | 0.1 | 0.6 | 0.0 | 0.7 |

**Wniosek.** Limit 2.0 obcina 37 % kroków, co tłumaczy spadek 15 → 2/20 w punkcie
startowym kurikulum. Obcięcie ok. jednej trzeciej kroków wystarcza, żeby rozbić
sekwencję pięciu przycisków. Punkt startowy zostawiający zachowanie modelu prawie
nietknięte leży dopiero przy **3.0–4.0** (6.9 % i 2.2 % kroków). Oba punkty są
weryfikowane bezpośrednio na `depress_ft` przed ewentualnym nowym biegiem —
rozkład prędkości nie mówi, ile z tych obciętych kroków jest krytycznych.

**Weryfikacja kandydatów na start** (`depress_ft`, protokół etapu 1, h = 2000,
20 epizodów, limit egzekwowany po całkowaniu):

| limit [rad/s] | sukcesy | wciśnięte/ep | kroki sukcesu |
|---|---|---|---|
| brak | 15/20 | 4.60 | — |
| **4.0** | **14/20** | **4.30** | 845 |
| **3.0** | **12/20** | **4.15** | 864 |
| 2.0 (start `hwlim_curr`) | 2/20 | 1.85 | — |
| 1.5 | 0/20 | 0.70 | — |

**Urwisko leży między 3.0 a 2.0.** Przy 3.0 model obcina 6.9 % kroków i traci
3 z 15 sukcesów, przy 2.0 obcina 37 % i traci 13. Bieg `hwlim_curr` wystartował
tuż za urwiskiem. Czy mimo to dostosowuje się do obwiedni, rozstrzyga parowane
porównanie jego checkpointu z `depress_ft` przy tym samym limicie (w toku).

CSV: `logs/board_6dof/eval_2026-09-13/depress_start_candidates.csv`.

#### Czy `hwlim_curr` dostosowuje się do obwiedni — checkpoint 14.53M

Checkpoint `ppo_board_14525856_steps.zip` (+300k, frac 0.12) kontra `depress_ft`
przy **tym samym** limicie 1.8647 (wartość kurikulum w chwili zapisu), protokół
etapu 1, h = 2000, 20 epizodów na tych samych ziarnach:

| model | sukcesy | wciśnięte/ep |
|---|---|---|
| `depress_ft` | 0/20 | 1.30 |
| checkpoint 14.53M | 0/20 | 1.45 |

Pary po ziarnie: checkpoint lepszy 6, gorszy 5, remis 9, **test znaków p = 1**.

**Wynik niekonkluzywny, ale z jasną przyczyną.** Po 300k kroków brak poprawy
względem modelu startowego, ale też brak degradacji. 300k to wcześnie, lecz
istotniejsze jest to, że przy obecnym limicie model startowy ma **0/20 sukcesów**,
a epizody treningowe dobijają do horyzontu (`ep_len_mean` ~1890/2000). PPO nie
dostaje sygnału ukończenia, z którego mógłby się uczyć — to ten sam problem
odkrycia, który zabił scratch `hwlim_s1`, tylko przesunięty.

**Rekomendacja:** zatrzymać `hwlim_curr` i wystartować od limitu 3.0, gdzie
`depress_ft` kończy 12/20. Zacieśnianie wydłużone, bo urwisko 3.0 → 2.0 zajmuje
prawie połowę zakresu. Konfiguracja przygotowana, niezaakceptowana:
`training/configs/ppo_board_6dof_hwlim_curr3.yaml`.

CSV: `logs/board_6dof/eval_2026-09-13/curr_ckpt14525856_vs_depress_L1.8647.csv`.

#### Restart od limitu 3.0 — bieg `hwlim_curr3`

**`hwlim_curr` zatrzymany 2026-09-13 o 21:39** na
checkpoincie `ppo_board_14725856_steps.zip` (+500k kroków, limit ≈ 1.77).
Checkpointy zostają w `logs/board_6dof/hwlim_curr/` jako materiał porównawczy.

**`hwlim_curr3` uruchomiony o 21:39:** `ppo_board_6dof_hwlim_curr3.yaml`,
`--resume logs/board_6dof/depress_ft/ppo_board_final.zip` (14.23M),
`--timesteps 5000000`, katalog `logs/board_6dof/hwlim_curr3`, TensorBoard
`ppo_board_6dof_hwlim_curr3_0`. Względem `hwlim_curr` zmienione tylko: start
3.0 zamiast 2.0, zacieśnianie 4M zamiast 2.5M, budżet 5M zamiast 4M.

Limit w funkcji kroku: `limit = 3.0 − frac · 2.1273`, `frac = (krok − 14 225 856) / 4 000 000`.

**Plan punktów kontrolnych** (parowanie z `depress_ft` przy tym samym limicie):

| checkpoint | kroki dodatkowe | limit | `depress_ft` w pobliżu |
|---|---|---|---|
| 15 225 856 | +1.0M | ≈ 2.47 | między 3.0 (12/20) a 2.0 (2/20) |
| 16 125 856 | +1.9M | ≈ 1.99 | 2.0: 2/20, 1.85 wciśnięcia |

Kryterium: wciśnięcia/ep wyraźnie powyżej `depress_ft` przy tym samym limicie,
szczególnie w drugim punkcie. Brak różnicy przy ~2.0 oznacza, że samo kurikulum
nie wystarcza.

**Weryfikacja startu `hwlim_curr3`** (TensorBoard):

| krok | limit (log) | limit (wzór) | `approx_kl` | `clip_fraction` | `ep_len_mean` | `ep_rew_mean` |
|---|---|---|---|---|---|---|
| 14 242 240 | 2.991 | 2.9913 | — | — | 868 | 0.652 |
| 14 258 624 | 2.983 | 2.9826 | **1035** | 1.000 | 926 | 0.628 |
| 14 275 008 | 2.974 | 2.9739 | 0.022 | 0.195 | 983 | 0.565 |
| 14 291 392 | 2.965 | 2.9652 | 0.017 | 0.147 | 1043 | 0.510 |

Kurikulum zgodne ze wzorem, `train/std = 1.0`, skok KL w iteracji 1 wrócił do normy —
**drugie potwierdzenie** reguły o artefakcie clampa przy wznowieniu modelu
z eksplodowanym `σ`.

**Sygnał ukończenia jest.** `ep_len_mean` 868–1043 wobec ~1890 w `hwlim_curr`
przy limicie ~1.9 — epizody się kończą, co było celem restartu.

**Do obserwacji:** w pierwszych czterech zapisach (~65k kroków) długość epizodu
rośnie, a nagroda spada. Nakłada się na to spadek `σ` z ~15 do 1 i początek
zacieśniania. Trend sprawdzany przy +500k, ocena skuteczności na punktach kontrolnych.

**Trend przy +500k** (TensorBoard, `approx_kl` z najbliższego zapisu treningu):

| krok | limit | `ep_len_mean` | `ep_rew_mean` | `approx_kl` |
|---|---|---|---|---|
| 14 242 240 | 2.991 | 868 | 0.652 | — |
| 14 340 544 | 2.939 | 1201 | 0.423 | 0.019 |
| 14 438 848 | 2.887 | 1286 | 0.271 | 0.015 |
| 14 537 152 | 2.834 | 1308 | 0.281 | 0.027 |
| 14 635 456 | 2.782 | 1337 | 0.257 | 0.016 |
| 14 733 760 | 2.730 | **1324** | **0.358** | 0.022 |

Po spadku w pierwszych ~150k kroków (`σ` z ~15 do 1, początek zacieśniania)
**długość epizodu stabilizuje się w okolicy 1310–1340** i nie dąży do horyzontu
2000, choć limit schodzi z 2.99 do 2.73. Nagroda odbija z ~0.25 do 0.36. Sygnał
ukończenia jest zachowany — zachowanie jakościowo odmienne od `hwlim_curr`
(~1890 przy limicie ~1.9). Bieg kontynuowany do punktu kontrolnego.

**Punkt kontrolny 1 — checkpoint 15 225 856** (+1.0M, frac 0.25, limit 2.4682),
`ckpt_eval.py`, protokół etapu 1, h = 2000, 20 epizodów na tych samych ziarnach:

| model | sukcesy | wciśnięte/ep |
|---|---|---|
| `depress_ft` (model startowy) | 8/20 | 3.60 |
| checkpoint +1.0M | 5/20 | 2.75 |

| pary | lepszy checkpoint | lepszy `depress_ft` | remis | p |
|---|---|---|---|---|
| wciśnięcia | 4 | 9 | 7 | 0.267 (test znaków) |
| sukcesy | 3 | 6 | — | 0.508 |

Średnia różnica wciśnięć (checkpoint − start): **−0.85**.

**Kryterium niespełnione, kierunek przeciwny.** Różnica nie jest istotna, ale po
milionie kroków kurikulum polityka radzi sobie z obwiednią **gorzej** niż sam model
startowy przy tym samym limicie — mimo że przy 2.47 sygnał ukończenia był
(`depress_ft` 8/20, `ep_len_mean` ~1320).

**Decyzja: bieg dochodzi do punktu 2 bez zmian.** Kryterium zapisano przed
obejrzeniem danych i wskazano w nim punkt 2 (limit ≈1.99) jako rozstrzygający.
Przerwanie na podstawie nieistotnego wyniku w łagodniejszym punkcie byłoby
przesuwaniem bramki. Jeśli punkt 2 również nie pokaże zysku, kurikulum po limicie
uznaje się za obalone.

**Sprostowanie argumentu o `output_max`.** Wcześniej przestrzeń akcji obrotu opisano
jako jedenastokrotnie szerszą od wykonalnej (komenda OSC 10 rad/s wobec limitu
stawu 0.87). Porównanie było błędne — sam OSC realizuje tylko ułamek komendy.
Zmierzona utrata na obrocie to ~2× (0.48–0.59). Zmiana `output_max` pozostaje
kandydatem strukturalnym, ale z tym słabszym uzasadnieniem.

CSV: `logs/board_6dof/eval_2026-09-13/ckpt_15225856_vs_depress_L2.4682.csv`.

**Awaria: OOM 2026-09-14 o 02:10 — bieg `hwlim_curr3` padł.** Jądro zabiło
proces `python` (anon-rss 2.3 GB) oraz procesy Webex (`CiscoCollabHost`).
Bezpośredni wyzwalacz: automatyczna ocena punktu 2 wystartowała o 02:08 obok
treningu z 8 środowiskami i otwartego Webeksa, na 15 GB RAM.

Traceback z logu treningu precyzuje mechanizm: `EOFError` w
`SubprocVecEnv.step_wait`, wywołanym z `EvalCallback → evaluate_policy`. Padł
**podproces środowiska ewaluacyjnego** wbudowanej ewaluacji, a proces główny
treningu zginął na zerwanym potoku. Wbudowana ewaluacja (20 epizodów po 2000
kroków przy limicie 0.8727) startuje co 100k kroków — **na tej samej granicy co zapis
checkpointu**. Czuwanie wyzwalane pojawieniem się checkpointu uruchomiło więc
zewnętrzną ocenę dokładnie w chwili, gdy trening sam ewaluował, co zmaksymalizowało
nakładanie się pamięci. To błąd projektowy czuwania, nie przypadek.

Ostatni checkpoint `ppo_board_16125856_steps.zip` zapisał się o 02:07 i jest
**dokładnie punktem kontrolnym 2** (limit ≈ 1.99). Strata to ok. 3 minuty treningu,
a rozstrzygającą ocenę można wykonać bez wznawiania biegu.

**Pułapka przy wznowieniu.** `JointVelLimitCurriculum` liczy `frac` od `num_timesteps`
w chwili startu biegu. `--resume` z checkpointu 16.13M rozpocząłby zacieśnianie
**od nowa od 3.0** zamiast od ~1.99. Wznowienie w środku kurikulum wymaga parametru
początku, np. stałego kroku odniesienia 14 225 856 w konfiguracji.

**Reguła:** nie uruchamiać ocen równolegle z treningiem 8-środowiskowym przy otwartych
aplikacjach typu Webex — 15 GB RAM nie ma zapasu na trzeci proces z modelem PPO. Zewnętrzne oceny wyzwalać
**z opóźnieniem po checkpoincie** (po zakończeniu wbudowanej ewaluacji) albo po
zatrzymaniu treningu — nigdy na samo pojawienie się pliku checkpointu.

**Log jądra (02:09–02:15).** Presja pamięci zaczęła się o 02:09:13, minutę po starcie
zewnętrznej oceny; zabójcę OOM wywołał proces `python`. Jądro najpierw ubijało
procesy Webex (`oom_score_adj` 200), o 02:10:24 zabiło `python` z 2.3 GB i trening
padł. **W oknie 02:11–02:15 brak wpisów OOM jądra** — ponowne ubicie oceny o 02:11
było decyzją harnessu przy odzyskującym pamięć systemie, nie skutkiem tej oceny.

**Przyczyna głębsza: cykl referencji w haku limitu.** Proces z 2.3 GB wymagał
wyjaśnienia, więc sprawdzono narastanie pamięci: 120 twardych resetów
`ButtonBoardEnv` (horyzont 50), trzy warianty, każdy w osobnym procesie.

| wariant | RSS po resetach 0 / 20 / 40 / 60 / 80 / 100 / 119 [MB] |
|---|---|
| hak jak wyżej | 524 / **957** / 893 / 628 / **951** / 860 / 790 |
| bez haka | 508 / 578 / 578 / 519 / 533 / 566 / 578 |
| hak + `gc.collect()` po resecie | 504 / 563 / 563 / 563 / 593 / 563 / 563 |

Z hakiem pamięć rośnie **piłokształtnie** i opada dopiero przy przebiegu cyklicznego
GC; bez haka i z wymuszonym GC jest płaska. Mechanizm: domknięcie przechwytywało
metodę związaną `sim.step2`, która trzyma obiekt `sim`, a `sim` trzymał domknięcie —
cykl. Po twardym resecie stary `MjSim` z pamięcią C MuJoCo nie zwalniał się przez
licznik referencji, tylko czekał na cykliczny GC, wyzwalany liczbą alokacji obiektów
Pythona, a nie rozmiarem pamięci C.

W treningu 9 procesów środowisk przez 4.5 h mogło akumulować martwe symulacje między
przebiegami GC. Jest to **prawdopodobne** pochodzenie 2.3 GB w zabitym procesie,
ale nie zmierzone w warunkach treningu. Zgodne z tym jest, że ten sam układ procesów
przez 2 h biegu `hwlim_curr` nie padł.

**Naprawa:** hak woła implementację z klasy na bieżącym `self.sim`
(`type(sim).step2(self.sim)`) i nie przechwytuje metody związanej — domknięcie nie ma
referencji do obiektu `sim`, więc stary `MjSim` zwalnia się od razu po resecie.
**Weryfikacja poprawki (2026-09-14).**

*Dokładność limitu.* Test z 6.32 powtórzony po poprawce — wszystkie sześć warunków OK,
wartości **identyczne co do cyfry** z weryfikacją sprzed poprawki (np. per staw przy
0.8727: `[0.5818, 0.8727, 0.8727, 0.8727, 0.8727, 0.8727]`). Zmiana sposobu wywołania
całkowania nie zmieniła fizyki.

*Pamięć.* 600 twardych resetów, RSS co 50 resetów, nachylenie MNK od resetu 100,
każdy wariant w osobnym procesie:

| wariant | zakres RSS | max | nachylenie |
|---|---|---|---|
| bez haka (odniesienie) | 548–633 MB | 633 MB | +5.8 MB/100 resetów |
| **hak po poprawce** | **533–577 MB** | **577 MB** | **−1.6 MB/100 resetów** |
| hak przed poprawką (120 resetów) | 524–957 MB | 957 MB | piłokształtnie |

Poprawiony hak mieści się w pasmie szumu wariantu bez haka, a nachylenie jest zerowe
w granicach szumu. Wynik krótkiego testu po poprawce (+49 MB/100 przy 120 resetach)
był szumem alokatora — rozstrzygnął go dopiero dłuższy przebieg z odniesieniem.
**Wyciek usunięty, poprawka zweryfikowana w obu wymiarach.** Zapas pamięci na długi
trening wraca, ale reguła o nieuruchamianiu ocen obok treningu przy otwartym Webeksie
obowiązuje nadal.

**Reguła:** każdy hak instalowany na obiekcie symulacji trzeba sprawdzić testem pamięci
przez wiele twardych resetów, nie tylko testem poprawności fizyki.

#### Punkt kontrolny 2 — checkpoint 16 125 856 (limit 1.9895)

Oceniony po awarii OOM, na wolnej pamięci, bez wznawiania biegu — checkpoint zapisał
się o 02:07, trzy minuty przed awarią. Protokół etapu 1, h = 2000, 20 epizodów na tych
samych ziarnach:

| model | sukcesy | wciśnięte/ep |
|---|---|---|
| `depress_ft` (model startowy) | 0/20 | 1.15 |
| checkpoint +1.9M | 2/20 | **2.25** |

| pary | lepszy checkpoint | lepszy `depress_ft` | remis | p |
|---|---|---|---|---|
| wciśnięcia | **11** | **3** | 6 | **0.057** (test znaków) |
| sukcesy | 2 | 0 | — | 0.5 |

Średnia różnica wciśnięć (checkpoint − start): **+1.10**, czyli +96 %.

**Werdykt według kryterium zapisanego z góry: kurikulum NIE jest obalone.** Warunkiem
obalenia był „brak różnicy przy ~2.0". Różnica jest duża i spójna co do kierunku (11:3),
choć przy n = 20 statystycznie graniczna (p = 0.057, tuż powyżej 0.05).

**Obraz łączny z punktem 1** (limit 2.47: checkpoint gorszy, −0.85, pary 4:9). Polityka
oddała część skuteczności w luźnej obwiedni, a zyskała w ciasnej, poniżej urwiska, gdzie
model startowy traci sukcesy. To zamierzony efekt kurikulum — adaptacja do zacieśniającej
się obwiedni kosztem wydajności przy limicie, którego docelowo nie będzie.

**Potwierdzenie przed decyzją o wznowieniu:** ocena rozszerzona do n = 40 (ziarna 20–39).
Uwaga metodyczna: rozszerzenie próby po zobaczeniu granicznego wyniku to forma testowania
sekwencyjnego i lekko zawyża ryzyko wniosku fałszywie dodatniego. Wynikiem zarejestrowanym
z góry pozostaje n = 20, a n = 40 jest potwierdzeniem.

**Wznowienie wymaga poprawki kurikulum** — stałego kroku odniesienia `joint_vel_anneal_origin`
= 14 225 856, żeby limit kontynuował od ~1.99 zamiast startować od 3.0.

**Poprawka zrobiona.** `JointVelLimitCurriculum` przyjmuje `origin`; `_on_training_start`
ustawia `t0 = origin` i od razu nakłada limit właściwy dla **bieżącego** kroku, nadpisując
także wartość, z którą zbudowano środowiska treningowe. Bez `origin` zachowanie jest
identyczne jak dotąd. Test na `SubprocVecEnv` z odczytem z podprocesów:

| wariant | licznik startu | pierwszy limit | oczekiwany | odczyt z env |
|---|---|---|---|---|
| `origin` 10.0M, wznowienie przy 10.5M | 10 500 000 | 1.93635 | 1.93635 | = ostatni zapis |
| bez `origin` | 10 500 000 | 3.00000 | 3.00000 | = ostatni zapis |

Pierwsze uruchomienie testu zgłosiło błąd w obu wariantach mimo poprawnych liczb — test
porównywał limity zaokrąglone do 5 miejsc z pełną wartością z env przy tolerancji 1e-9.
Poprawiono porównanie i powtórzono test do czystego przejścia.

**Konfiguracja wznowienia przygotowana, nieuruchomiona:**
`training/configs/ppo_board_6dof_hwlim_curr3b.yaml` — harmonogram identyczny z `hwlim_curr3`,
`joint_vel_anneal_origin: 14225856`, nowy katalog `logs/board_6dof/hwlim_curr3b`, start z
`ppo_board_16125856_steps.zip`, `--timesteps 3100000`. Kontrola: limit przy wznowieniu
**1.9895** (frac 0.4750) — ciągły względem checkpointu. Checkpoint ma już `σ = 1.0`,
więc skok KL w pierwszej iteracji nie jest oczekiwany.

#### Potwierdzenie punktu 2 na n = 40 — przewaga NIE powtórzyła się

Ziarna 20–39 ocenione osobno i połączone z 0–19, ten sam protokół
(`ckpt_eval.py 16125856 20 20`, `combine_pairs.py`):

| próba | `depress_ft` sukcesy | wciśnięte/ep | checkpoint sukcesy | wciśnięte/ep | pary wciśnięć lepszy:gorszy (remis) | p | różnica |
|---|---|---|---|---|---|---|---|
| ziarna 0–19 (zarejestrowane) | 0/20 | 1.15 | 2/20 | 2.25 | 11:3 (6) | 0.057 | +1.10 |
| ziarna 20–39 | 3/20 | 1.95 | 1/20 | 1.85 | 8:8 (4) | 1.0 | −0.10 |
| **łącznie 0–39** | **3/40** | **1.55** | **3/40** | **2.05** | **19:11 (10)** | **0.20** | **+0.50** |

Sukcesy łącznie w parach: 3:3, p = 1.

**Wynik z n = 20 był w dużej części szumem.** Druga połowa ziaren nie pokazuje przewagi,
a łączny efekt maleje do +0.50 wciśnięcia bez istotności i bez różnicy w sukcesach.
To dokładnie ryzyko zaznaczone przy rozszerzaniu próby: graniczny wynik na małej próbie
regresuje do średniej.

**Werdykt skorygowany:** brak wiarygodnych dowodów, że kurikulum poprawiło zachowanie
w obwiedni firmware. Punkt 1 ujemnie (−0.85), punkt 2 przy n = 40 nieistotnie dodatnio
(+0.50, p = 0.20), sukcesy bez zmian. **Konfiguracja `hwlim_curr3b` nie zostaje uruchomiona.**

**Stan łączny prób treningu w obwiedni 0.8727:**

| próba | wynik w obwiedni firmware |
|---|---|
| fine-tune bazy `hwlim` | 0/40 (naprawiony limit) |
| scratch `hwlim_s1` | 0/40, zero wciśnięć (trenowany na nieszczelnym limicie) |
| kurikulum od 2.0 `hwlim_curr` | brak adaptacji przy 1.86 (p = 1) |
| kurikulum od 3.0 `hwlim_curr3` | brak wiarygodnej przewagi przy 1.99 (n = 40, p = 0.20) |

Żaden wariant nie przywrócił skuteczności w prawdziwej obwiedni w testowanych budżetach.

**Uwaga metodyczna do pracy:** wynik graniczny przy n = 20 omal nie uzasadnił wznowienia
kilkugodzinnego biegu. Decyzje kosztowne w obliczeniach wymagają potwierdzenia na
niezależnych ziarnach, a nie tylko spełnienia kryterium na próbie wstępnej.

CSV: `logs/board_6dof/eval_2026-09-13/ckpt_16125856_vs_depress_L1.9895_s20-39.csv`.

CSV: `logs/board_6dof/eval_2026-09-13/ckpt_16125856_vs_depress_L1.9895.csv`.

### 6.33. Siła nacisku E-stopu i nagrania z German Open (2026-09-14)

#### Model przycisku jest za MIĘKKI

Źródło: typowa specyfikacja przemysłowych E-stopów 22/30 mm —
**siła aktywacji 20–40 N** (celowo wymaga zdecydowanego nacisku). Jednostką jest N,
nie N/m; N·m dotyczy tylko momentu dokręcania pierścienia montażowego. To wartość
katalogowa, nie pomiar tablicy z uczelni — pomiar nadal jest w prośbie do laboratorium.

Nasz model (`my_assets/objects/xml/button.xml`):

| parametr | wartość |
|---|---|
| sztywność sprężyny | 500 N/m |
| próg aktywacji | 12 mm |
| tarcie (`frictionloss`) | 1 N |
| **siła do aktywacji** | **≈ 7 N** (500 × 0.012 + 1) |

Prawdziwy przycisk wymaga **3–6× większej siły**. Liniowa sprężyna o sile 20–40 N przy
12 mm to 1 700–3 300 N/m. Zastrzeżenie: E-stop jest mechanizmem zatrzaskowym (siła rośnie
do progu, potem przeskok), więc liniowa sprężyna jest przybliżeniem. Skok do zatrzasku
pozostaje nieznany.

**Sprostowanie wcześniejszego przypuszczenia.** W 6.31–6.32 rozważano, że model grzybka
może być za twardy i utrudniać docisk pod limitem. Dane wskazują odwrotnie: na sprzęcie
docisk będzie **trudniejszy** niż w symulacji. Model przycisku trzeba poprawić przed
dalszym treningiem pod sprzęt — ta sama klasa poprawki wierności co geometria (6.24)
i limity prędkości (6.31).

#### German Open — wciskanie zamkniętym chwytakiem

Zrzuty z nagrania zespołu (Instagram `rrl_alert`, #germanopen #fhaachen), 2026-09-14:

- robot wciska przyciski **zamkniętym chwytakiem**, tak jak w naszym sformułowaniu zadania;
  taśma między otwartymi palcami dotyczyła innego turnieju (Korea);
- tablica na ścianie ze skośnymi gniazdami, jak w naszym modelu;
- ramię dojeżdża **wyciągnięte poziomo, z chwytakiem skierowanym w tablicę**.

**Różnica wobec naszego zadania: poza startowa.** Nasz reset ustawia chwytak pionowo w dół
(`eef_align` 89.9°, 6.27), więc przed pierwszym dociskiem polityka obraca nadgarstek o ~65–90°.
Obrót to jedyna oś realnie dławiona limitem firmware (0.48–0.59×, 6.32). Z nagrania nie da się
zmierzyć orientacji, ale kierunek różnicy jest wyraźny. To kandydat do sprawdzenia, nie wniosek.

#### Otwarte pytania przed dalszym treningiem

1. Czy obecny układ (OSC `kp` 150, `output_max` 0.05) w ogóle wytwarza 20–40 N na grzybku —
   pomiar maksymalnej siły kontaktu na grzybku. **Uwaga:** czujnik `button_force` z `button.xml`
   **nie trafia do skompilowanego modelu** — środowisko ma tylko `gripper0_right_force_ee`
   i `gripper0_right_torque_ee`. Siła jest więc liczona z kontaktów MuJoCo (`mj_contactForce`,
   suma sił normalnych na geometrii `btn{i}_cap_collision`). Pierwsza wersja pomiaru zakończyła
   się na braku czujnika, zanim cokolwiek zmierzyła.
2. Jak zmienia się skuteczność znanego modelu po podniesieniu sztywności do 1 700–3 300 N/m
   (reguła z 6.31: najpierw znany model przez nową obwiednię).
3. Czy poza startowa z chwytakiem skierowanym w tablicę zmniejsza koszt limitu prędkości.

#### Pytanie 1 — siła nacisku w symulacji (pomiar z kontaktów)

`depress_ft`, protokół etapu 1, h = 1000, 10 epizodów. Siła normalna z `mj_contactForce`,
sumowana po kontaktach na `btn{i}_cap_collision` z pominięciem innych geometrii przycisków:

| wielkość | bez limitu | limit 0.8727 |
|---|---|---|
| siła w chwili aktywacji 12 mm, mediana | 6.4 N (10/10 epizodów) | 4.9 N (3/10) |
| siła przy ograniczniku skoku 15 mm | 7.2 N (1/10) | nieosiągnięty |
| max siła na grzybku w epizodzie, mediana | 24.1 N | 18.0 N |
| max siła, p90 / max | 42.8 / 43.3 N | 75.8 / 90.9 N |
| epizody z siłą ≥ 20 N / ≥ 40 N | 7/10 / 2/10 | 4/10 / 4/10 |
| czujnik chwytaka `force_ee`, mediana max | 148.8 N | 139.4 N |

**Metoda działa.** Siła aktywacji 6.4 N zgadza się z modelem (500 N/m × 12 mm = 6 N, plus tarcie).

**Siły 20–90 N to impulsy uderzeniowe, nie docisk.** Maksima występują, gdy grzybek nie
jest przy ograniczniku; ogranicznik osiągnięto raz, przy 7.2 N. Polityka dociska dokładnie
tyle, ile wymaga miękki model (~6 N), a duże wartości pochodzą ze zderzeń. Pod limitem
impulsy są silniejsze (p90 75.8 N) przy mniejszej liczbie aktywacji (3/10) — spowolniony
nadgarstek częściej uderza w grzybek, niż go przepycha. Czujnik chwytaka (140–150 N)
jest zdominowany przez bezwładność i nie mierzy nacisku na przycisk.

**Odpowiedź częściowa.** Symulacja potrafi chwilowo wytworzyć 20–40 N, ale nie wiadomo,
czy sterownik utrzyma taki nacisk quasi-statycznie przez 12 mm skoku. Rozstrzyga pytanie 2
— znany model na sztywniejszym przycisku. Do środowiska dodano parametr `button_stiffness`
(domyślnie `None`, bez zmiany zachowania).

**Parametr `button_stiffness`** (`ButtonBoardEnv`, `compare_models --button-stiffness`)
nadpisuje `jnt_stiffness` stawów `btn{i}_button_slide` po kompilacji modelu, przy każdej
inicjalizacji `sim` (twardy reset tworzy nowy obiekt). Weryfikacja fizycznego skutku —
siła sprężyny `qfrc_passive` przy 12 mm, na wszystkich pięciu przyciskach, po pierwszym
i drugim resecie:

| `button_stiffness` | sztywność w modelu | siła sprężyny @12 mm | oczekiwana |
|---|---|---|---|
| `None` | 500 N/m | −6.0 N | −6.0 N |
| 1700 | 1700 N/m | −20.4 N | −20.4 N |
| 3300 | 3300 N/m | −39.6 N | −39.6 N |

Tłumienie (20 N·s/m), tarcie (1 N), skok (15 mm) i próg (12 mm) bez zmian. Zmiana dotyczy
modelu obiektu zadania, nie robota ani chwytaka.

CSV: `logs/board_6dof/eval_2026-09-14/press_force.csv`.

#### Karta katalogowa E-stopu i pochodzenie progu 12 mm

Dane z karty katalogowej przycisku bezpieczeństwa (2026-09-14):

| parametr | karta | nasz model |
|---|---|---|
| skok roboczy (actuating stroke) | **5 mm** | 15 mm (`range`) |
| droga do rozwarcia styku (positive break travel) | 2 mm | — |
| rozwarcie styków NO / NC | 3 mm / 3 mm | — |
| typowa siła aktywacji | **25 N** | ≈ 6 N przy 12 mm |
| aktywacja | zatrzask przy pełnym skoku | próg 12 mm |
| trwałość mechaniczna | 100 000 cykli | — |

Typowy przemysłowy E-stop 22/30 mm ma skok 4–6 mm i blokuje się dopiero po wciśnięciu
do końca.

**Skąd 12 mm.** Z pierwszego commita projektu (2026-07-07): `button.xml` ze skokiem 15 mm
i sprężyną 500 N/m oraz `ACTIVATION_DEPTH = 0.012`. Wartości były arbitralnym wyborem
projektowym symulacji i nigdy nie zostały zmierzone. Rozdział 6.10 odnotował to w lipcu
(„12 mm było arbitralnym wyborem projektowym symulacji, realna głębokość aktywacji Omniboardu
nie jest znana"), a opis „6 N — realistyczna dla E-Stopa" w rozdz. 4.3 nie miał źródła.

**Model odbiega od karty w obu kierunkach:**

- **siła:** 6 N wobec 25 N — model ~4× za miękki;
- **głębokość:** 12 mm wobec 5 mm skoku — model wymaga 2.4× głębszego docisku,
  niż fizycznie istnieje.

Liniowa sprężyna dająca 25 N przy 5 mm to **5000 N/m** (przybliżenie, mechanizm jest
zatrzaskowy).

**Konsekwencja dla dotychczasowych wyników.** Część trudności 6DOF dotyczyła samego dojścia
do 12 mm: plateau 9–11 mm i brak gradientu między 7.6 a 12 mm (6.10, 6.16). Na prawdziwym
przycisku takiej głębokości nie ma. Zadanie w symulacji było **trudniejsze głębokościowo
i łatwiejsze siłowo** niż rzeczywistość.

**Konsekwencja dla pomiarów w toku.** Testy sztywności 1700 / 3300 N/m zachowują próg 12 mm,
więc nie odwzorowują karty. Pozostają informatywne dla pytania, czy sterownik utrzymuje nacisk
20–40 N. Wierny model to skok 5 mm, aktywacja przy ~5 mm (zatrzask; styk elektryczny
~2–3 mm), 25 N, k ≈ 5000 N/m. Zmiana skoku wymaga nadpisania `jnt_range` obok
`button_stiffness` i **unieważnia porównywalność** z dotychczasowymi wynikami — decyzja
do podjęcia.

#### Pytanie 2 — model na sprzęt na sztywnym przycisku (bez limitu prędkości)

`compare_models --button-stiffness`, `ft_sc1_v23_long`, protokół sprzętowy (chwytak zamknięty,
bramka palcowa), próg 12 mm, h = 1500, n = 20:

| sztywność | siła @12 mm | sukcesy | wciśnięcia łącznie (btn0–4) | kroki kolizji/ep |
|---|---|---|---|---|
| 500 N/m | 6 N | 13/20 | 81 | 3.0 |
| 1700 N/m | 20.4 N | **0/20** | 2 | 41.5 |
| 3300 N/m | 39.6 N | **0/20** | 0 | 2.5 |

**Sama siła przycisku, bez żadnego limitu prędkości, wyłącza model na sprzęt.** Przy sile
rzędu realnego E-stopu skuteczność spada z 13/20 do 0/20.

**Interpretacja ostrożna.** Polityka nauczyła się dociskać z siłą ~6 N, bo tyle wymagał
model (pomiar z kontaktów: aktywacja przy 6.4 N). Przy 1700 N/m napiera i uderza
(41.5 kroku kolizji), przy 3300 N/m praktycznie nie próbuje (2.5). Wynik pokazuje, że
**wytrenowana polityka nie dociska z siłą 20 N**, ale nie rozstrzyga, czy sterownik OSC
**potrafi** utrzymać taki nacisk. Rozstrzyga to test zdolności sterownika (w toku):
polityka doprowadza chwytak do kontaktu, potem stała komenda docisku i pomiar siły ustalonej.

Zastrzeżenie: próg 12 mm nie odpowiada karcie (skok 5 mm), więc 1700 N/m × 12 mm to
jednocześnie 20 N i 2.4× za głęboki docisk.

CSV: `logs/board_6dof/eval_2026-09-14/stiffness_base_k{500,1700,3300}.csv`.

#### Pytanie 2 — `depress_ft` na sztywnym przycisku i zdolność sterownika

`depress_ft`, protokół etapu 1, bez limitu prędkości, h = 2000, n = 20, próg 12 mm:

| sztywność | siła @12 mm | sukcesy | wciśnięte/ep | aktywacje | siła w chwili aktywacji (mediana) |
|---|---|---|---|---|---|
| 500 N/m | 6.0 N | 15/20 | 4.60 | 92 | 6.0 N |
| 1700 N/m | 20.4 N | 0/20 | 1.05 | **22** | **19.9 N** |
| 3300 N/m | 39.6 N | 0/20 | 0.05 | 1 | 39.5 N |

**Sterownik potrafi docisnąć ~20 N.** 22 aktywacje przy 1700 N/m, każda przy ~19.9 N,
oznaczają nacisk utrzymany przez całe 12 mm skoku — nie impulsy uderzeniowe. Przy 3300 N/m
jedna aktywacja przy 39.5 N: 40 N jest osiągalne, ale rzadko przy tej polityce. Wartość
z karty katalogowej (25 N) mieści się w przedziale wykazanym w symulacji.

**Test „stała komenda docisku po kontakcie" jest nieważny jako pomiar zdolności.**
`controller_force.py`: po kontakcie `depress_ft` przejmowała stała komenda wzdłuż osi
przycisku na prawie sztywnym grzybku (1e5 N/m). Mediana siły ustalonej wyszła 0.0 N,
bo kontakt był utrzymany tylko w 23–37 % z ostatnich 40 kroków (maksima 24–32 N) —
ślepe pchanie od przypadkowego punktu kontaktu zsuwa chwytak z wypukłego grzybka.
Wynik nie mówi nic o tym, ile sterownik utrzyma; rozstrzygający jest pomiar aktywacji wyżej.

**Werdykt.** Załamanie przy realnej sile to ograniczenie **wyuczonej polityki**, nie
sterownika. Obie polityki — etapu 1 i model na sprzęt — nauczyły się dociskać z siłą
~6 N, bo tyle wymagał arbitralny model przycisku. **Brak realistycznej siły przycisku
jest luką sim2real niezależną od limitów prędkości** i co najmniej równie istotną:
model na sprzęt traci całą skuteczność przy 20 N nawet bez limitu.

**Kierunek:** przycisk według karty (skok 5 mm, aktywacja ~5 mm, 25 N, k ≈ 5000 N/m),
dotrenowanie na nowym przycisku najpierw bez limitu prędkości (jedna zmienna naraz),
potem z limitem 0.8727. Zmiana modelu przycisku wymaga osobnej decyzji, bo
unieważnia porównywalność z dotychczasowymi wynikami.

CSV: `logs/board_6dof/eval_2026-09-14/stiffness_depress.csv`, `controller_force.csv`.

### 6.34. Nieliniowy model E-stopu i trening docelowy na sprzęt (2026-09-14)

**Model przycisku.** Liniowa sprężyna (500 N/m, ~6–7 N przy 12 mm) była błędem założeń:
przemysłowy E-stop nie jest sprężyną. Opór rośnie do punktu rozwarcia styków, potem
gwałtownie spada, a przycisk zatrzaskuje się przy pełnym skoku. Nowy parametr
`button_estop_profile` w `ButtonBoardEnv` (domyślnie `None` = stary model, bez zmian):

- siła przeciwna wciskaniu rośnie liniowo `f_start → f_peak` do `x_peak`,
- na odcinku `snap_width` spada do `f_after` i dalej jest stała,
- skok przycięty do `x_stroke`, przy `latch: true` grzybek zostaje na dole do resetu,
- siła wchodzi przez `qfrc_applied` w każdym substepie (hak `_limited_integration`),
  `jnt_stiffness = 0`.

Weryfikacja (`logs/board_6dof/eval_2026-09-14/verify_estop.py`, wszystko OK):
siła na 5 przyciskach równa krzywej, rampa quasi-statyczna 33 N zatrzymuje grzybek na
3.18 mm (oczekiwane 3.15), 37 N zatrzaskuje, reset zwalnia zatrzask, 40 twardych resetów
bez wzrostu RSS. Regresja: bez profilu obs i reward identyczne bit w bit (domyślny, k=1700,
limit 0.8727).

Dwie pułapki, obie w kodzie:

- miękki limit stawu MuJoCo (solref 0.02) przy grzybku 36 g ustępował 8 mm pod siłą
  wstępną 15 N — oba końce skoku są ogranicznikiem kinematycznym (clamp po całkowaniu);
- przy dt = 2 ms obciążenie przyłożone skokowo przeskakuje szczyt ~9 % wcześniej
  (32 N wobec 35 N) przez przeregulowanie dyskretne. Przy narastającym docisku próg jest dokładny.

**Trening docelowy.** Zamiast dalszych testów diagnostycznych —
trening w pełnej obwiedni sprzętowej: limit 0.8727 rad/s na wszystkich stawach oraz
E-stop **10 → 20 N do 4 mm, spadek do 5 N, skok 6 mm, zatrzask = wciśnięcie**
(`activation_depth` 5.9 mm). 20 N z zapasem względem przycisku z zawodów. Poza startowa
poza zakresem — obsługuje ją supervisor. Uzasadnienie wykonalności: zespół wcisnął
przyciski na RoboCup na prawdziwym Gen3 zamkniętym chwytakiem.

Config `training/configs/ppo_board_6dof_estop_hw.yaml`: fine-tune z `ft_sc1_v23_long`
(15.91M), +6M, h = 1500, reward v2.3 bez zmian, `log_std_max` 0.0, `target_kl` 0.03.
Katalog `logs/board_6dof/estop_hw`. Start 2026-09-14, 285 fps (~6 h).

**Sprostowanie — fałszywe „zapominanie” (pułapka pomiarowa).** Pierwszy bieg (`estop_hw`)
pokazał `ep_len_mean` 752 → 1500 i `ep_rew_mean` 0.38 → −1.66 w ~180k kroków. Zinterpretowano to jako
zapominanie i uruchomiono trening ponownie z ostrożniejszą aktualizacją (`estop_hw_lr`: lr 3e-5, target_kl 0.01).
Przesłanka była fałszywa. SB3 zapisuje w zipie modelu bufor 100 ostatnich epizodów
(`ep_info_buffer`), a `--resume` go wczytuje — pierwsze wartości `rollout/ep_*` pochodziły
ze starego treningu `ft_sc1_v23_long` (śr. długość 678 przy h = 1000, reward 0.62) i były
stopniowo wypierane przez nowe epizody. Dowody:

- długości epizodów identyczne co do kroku w obu biegach przez 4 iteracje mimo innego lr
  (rewardy już różne) — nowe epizody miały zawsze 1500 kroków, niezależnie od polityki;
- ewaluacja przy 16.01M: 20/20 epizodów do horyzontu;
- env odtworzony jak w treningu: model bazowy 0/5 wciśnięć w epizodach 0–2
  (deterministycznie i stochastycznie), `eval_2026-09-14/first_episode_check.py`.

**Model bazowy w obwiedni docelowej (limit 0.8727 + E-stop 20 N) startuje od zera** — nie
było czego zapominać. Po wznowieniu `rollout/ep_*` są niewiarygodne przez ~100 × horyzont
kroków; wnioski tylko z `eval/`.

**Etap A — curriculum siły E-stopu, bez limitu prędkości** (decyzja 2026-09-14). Obie ściany
są osobno śmiertelne dla modelu bazowego (sam limit: 27/40 → 0/40; sam przycisk 20 N:
13/20 → 0/20), więc jedna zmienna naraz. `EstopForceCurriculum` w `train_board.py`
interpoluje liczbowe klucze profilu od `button_estop_profile_start` do `button_estop_profile`
przez `button_estop_anneal_steps`, z odczytem zwrotnym ze wszystkich podprocesów (metody
`set_estop_profile`/`get_estop_profile` na wrapperze, nie `set_attr`). Ewaluacja od początku
na celu. Przy `--resume` czyszczony jest `ep_info_buffer`.

Weryfikacja przed startem: zmiana profilu w locie daje siłę @2 mm 2.50 / 8.75 / 15.00 N
dla frac 0 / 0.5 / 1 (oczekiwane identyczne); krótki bieg `train_board` — profil startowy
dociera do env, curriculum loguje `curriculum/estop_*`.

Config `ppo_board_6dof_estop_curr.yaml`: z `ft_sc1_v23_long`, f_start/f_peak/f_after
0/5/2 N → 10/20/5 N przez **4M**, potem 2M na celu (razem 6M), h = 1500, lr 1e-4,
target_kl 0.03, bez limitu. Katalog `logs/board_6dof/estop_curr`. Pierwsze 4 iteracje:
ep_len 455–598 (epizody kończone sukcesem), ep_rew ~0.59, approx_kl 0.012–0.019, 280 fps.
Biegi `estop_hw` i `estop_hw_lr` przerwane (nieważne, patrz sprostowanie).

**Wynik etapu A — curriculum siły okazało się zbędne.** Ewaluacja od początku na celu
(20 N, bez limitu, h = 1500, n = 20): 16.01M **19/20**, 16.11M 17/20, 16.21M 13/20, 16.31M 16/20,
16.41M 15/20, 16.51M 15/20, 16.61M 15/20, 16.71M reward −2.72 ± 8.78. Model po 100k krokach
(praktycznie bazowy) wciska przycisk 20 N przy skoku 6 mm. Dawne 0/20 przy 20 N dotyczyło
progu 12 mm (1700 N/m × 12 mm) — przeszkodą była głębokość, nie siła. W `estop_hw` ścianą
był więc limit 0.8727, nie przycisk. Trend w dół prawdopodobnie od treningu na miększym
przycisku niż ewaluacja (n = 20, w granicach szumu). Etap A przerwany przy 16.71M, `best_model`
= 16.01M.

**Etap B — curriculum limitu na przycisku 20 N** (start 2026-09-14 ~13:55). Config
`ppo_board_6dof_estop_lim.yaml`: `--resume logs/board_6dof/estop_curr/best_model/best_model.zip`,
limit 3.0 → 0.8727 liniowo przez 4M, +2M na 0.8727 (razem 6M), E-stop 20 N / 6 mm stały,
h = 2000, lr 1e-4, target_kl 0.03, ewaluacja od początku na 0.8727 + 20 N. Katalog
`logs/board_6dof/estop_lim`. Start zweryfikowany w logu: limit 3.0 we wszystkich env.
Wcześniejsze curricula limitu (`hwlim_curr`, `hwlim_curr3`) nie pomogły, ale szły na progu
12 mm — tamten wynik nie musi się przenosić.

**Przebieg etapu B do 19.71M (stan po 9 h 44 min).** Rollouty treningowe przy bieżącym
limicie (TensorBoard; sukces szacowany z długości epizodu: kończy go tylko sukces, h = 2000,
~600 kroków na sukces — szacunek zgrubny):

| krok | limit | śr. długość | szac. sukcesy | ep_rew |
|---|---|---|---|---|
| 16.03M | 2.99 | 905 | ~78 % | 0.33 |
| 16.81M | 2.57 | 1104 | ~64 % | −0.03 |
| 17.50M | 2.21 | 1436 | ~40 % | −0.81 |
| 17.89M | 2.00 | 1497 | ~36 % | −1.15 |
| 18.21M | 1.83 | 1676 | ~23 % | −1.98 |
| 18.53M | 1.66 | 1754 | ~18 % | −1.26 |
| 18.80M | 1.52 | 1853 | ~10 % | −1.87 |
| 19.12M | 1.34 | 1983 | ~1 % | −2.82 |
| 19.39M | 1.21 | **2000** | **0 %** | −2.46 |
| 19.71M | 1.03 | 2000 | 0 % | −2.67 |

Ewaluacja na docelowym 0.8727 + 20 N: **0/20 we wszystkich 37 punktach** (16.11M–19.71M).
Plateau ~35 % przy 2.2–1.9 było przejściowe. Poniżej ~1.9 skuteczność spada monotonicznie
do zera przy ~1.2 i nie wraca. Kryterium zapisane przy 2.0 („przy ~1.5 długość 1800–2000 =
curriculum nie wystarcza”) spełnione: 1.52 → 1853, 1.21 → 2000. **Curriculum limitu obalone
po raz trzeci**, tym razem na przycisku 6 mm — przyczyną nie była głębokość przycisku.
Uczenie stabilne przez cały bieg (approx_kl 0.01–0.03, std ~0.98): to granica zadania
w tej obwiedni, nie problem optymalizacji.

Wyniki: _decyzja o przerwaniu po konsultacji._

### 6.35. Skala obrotu OSC pod limit prędkości stawów (2026-09-14/15)

**Dlaczego.** Trzy podejścia pod limit 0.8727 (fine-tune, scratch, trzy curricula) dały zero,
a jedyną osią dławioną przez limit jest obrót (translacja 1.00x, obrót ~0.5x, 6.31–6.32).
`output_max` obrotu OSC_POSE = 0.5 rad: akcja 1.0 zadaje obrót celu o 0.5 rad w jednym
kroku 0.05 s. Limit obcina każdy staw osobno, co zmienia **kierunek** ruchu, nie tylko tempo.
Do tego szum eksploracji PPO (std ~1.0 w jednostkach akcji) sam w sobie zadaje obroty rzędu
0.5 rad/krok — polityka prawie nigdy nie widzi wykonalnego, małego obrotu. Mniejszy
`output_max` skaluje komendę i szum. Hipoteza, nie pewnik. Pomysł był zapisany 12–13.09
i odłożony po sprostowaniu „11x” (realna strata ~2x) — błąd kolejności.

**Implementacja.** `envs/controller_scale.py::with_osc_rot_output_max` (kopia configu
kontrolera z ±rot_max na częściach OSC_POSE), klucz YAML `osc_rot_output_max`, flaga
`compare_models --rot-max`. Dodatkowo `compare_models --estop-config <yaml>` bierze profil
E-stopu i próg z configu treningu.

**Pomiar** (`eval_2026-09-14/measure_rot_scale.py`, `rot_scale.csv`). Dla każdego kandydata
osobny env zbudowany ścieżką treningu, reset, `best_model` etapu A przez losowe 20–200
kroków, potem 6 kroków komendy testowej, **bez limitu** — ile prędkości stawów zada
sterownik. Szczyt |qvel| ramienia ze wszystkich substepów, 30 prób na tryb:

| rot_max [rad] | obrót: p50 / p95 [rad/s] | > 0.8727 | obrót/krok | obrót + transl. ±1: p95 | > 0.8727 |
|---|---|---|---|---|---|
| 0.50 | 1.67 / 2.29 | 100 % | 4.17° | 2.38 | 100 % |
| 0.20 | 0.90 / 1.65 | 57 % | 1.93° | 3.22 | 80 % |
| 0.12 | 0.79 / 1.47 | 40 % | 1.25° | 4.27 | 80 % |
| 0.08 | 0.76 / 1.35 | 30 % | 0.77° | 4.24 | 73 % |
| 0.05 | 0.68 / 1.45 | 33 % | 0.53° | 3.32 | 90 % |
| 0.03 | 0.65 / 1.18 | 20 % | 0.39° | 6.86 | 90 % |

Wersja 1 pomiaru (przywracanie stanu sim) była **nieważna** — wszystkie kandydaty
identyczne co do cyfry, bo OSC liczył cel z nieaktualnego stanu po `set_state`. Stąd
w wersji 2 kontrola, że obrót/krok maleje ze skalą (4.17° → 0.39°).

Wnioski:

- skala obrotu działa: 0.5 → 100 % prób ponad limitem, 0.2 → 57 %, 0.12 → 40 %;
- poniżej ~0.1 zysk zanika — zostaje dno ~20–33 % z innych przyczyn (prędkość
  odziedziczona po ruchu polityki przed testem, kontakty z tablicą);
- **translacja nasycona ±1 (0.05 m/krok) przekracza limit w 73–90 % prób niezależnie od
  skali obrotu** — to drugi kandydat, jeśli sama skala obrotu nie wystarczy (jedna zmienna
  naraz, dlatego teraz nie ruszana).

Wybór: **0.1 rad** — między zmierzonymi 0.12 (40 %) i 0.08 (30 %). Analitycznie OSC przy
kp 150 i tłumieniu krytycznym zadaje prędkość obrotu ≈ (kp/kd)·Δθ ≈ 6.1·0.1 ≈ 0.61 rad/s
wobec limitu 0.8727 — zapas na odwzorowanie na kilka stawów. Obrót 90° to ~4–5 s, przy
h = 2000 (100 s) bez problemu.

**Sim2real:** most musi dostać tę samą skalę (`policy_bridge.py --rot-max`). Stare modele
(0.5) i nowe (0.1) nie są wymienne.

**Test startu (reguła 2)** — `best_model` etapu A (trenowany przy 0.5) w skali 0.1, E-stop
20 N / 6 mm, h = 2000, n = 20 (`eval_2026-09-15/start_rot0.1_{nolim,hw}.csv`):

| warunki | sukcesy | wciśnięcia/ep | kolizje kroki/ep |
|---|---|---|---|
| skala 0.5, bez limitu (eval etapu A, h = 1500) | 19/20 | — | — |
| skala 0.1, bez limitu | 1/20 | 1.10 | 80.5 |
| skala 0.1, limit 0.8727 | 0/20 | 0.25 | 152.6 |

Stara polityka w nowej skali jest rozstrojona (obraca się 5x słabiej), ale sygnał nie jest
zerowy. Dlatego dwa etapy, jedna zmienna naraz, połączone skryptem
`logs/board_6dof/rot01_chain.sh` (start 2026-09-15 00:21):

- **C1** `ppo_board_6dof_rot01_nolim.yaml`: z `best_model` A, skala 0.1, **bez limitu**
  w treningu, 3M, h = 2000. Ewaluacja od początku w pełnej obwiedni (0.1 + 0.8727 + 20 N).
  Brak limitu w treningu zrealizowany przez `joint_vel_limits_start` 100 rad/s z anneal 1e12
  kroków (szczyty stawów < 10 rad/s, więc obcięcie nie działa), żeby ewaluacja mogła mieć
  limit docelowy — ten sam mechanizm co w 6.32, z odczytem zwrotnym.
- **C2** `ppo_board_6dof_rot01_hw.yaml`: z `best_model` C1, limit 0.8727 w treningu, 4M.
  Startuje tylko, jeśli C1 zapisał `ppo_board_final.zip` i `best_model`.

Pierwsze iteracje C1: ep_len ~1900 (prawie bez sukcesów, zgodnie z testem startu),
ep_rew −2.75 → −1.82, approx_kl ~0.02, ~285 fps.

**Wynik C1** (00:21–08:04, 16.01M → 19.01M). Rollouty treningowe bez limitu (sukces szacowany
z długości epizodu, h = 2000): ~10 % na starcie → ~18 % przy 17.2M → ~35 % przy 18.1M →
**~40 % przy 19.0M** — polityka dostraja się do skali 0.1, ale daleko od 19/20 etapu A przy 0.5.
Ewaluacja w obwiedni sprzętowej (0.1 + 0.8727 + 20 N, n = 20): **0/20 w 27 z 30 punktów**,
1/20 przy 17.91M, 18.01M i 18.31M. Skala obrotu 0.1 **nie** uczyniła limitu nieszkodliwym dla
polityki w tym stadium.

**Błąd w łańcuchu.** C2 startuje z `best_model` C1, a `EvalCallback` wybiera go po średnim
rewardzie ewaluacji. Przy 0 sukcesów to w praktyce szum: najlepszy reward (−0.54) padł przy
**17.11M**, gdy rollouty bez limitu miały ~18 %, a nie z końca C1 (~40 %). C2 wystartował więc
ze słabszego modelu (TensorBoard C2 zaczyna od kroku 17.127M). Reguła: przy zerowej
skuteczności ewaluacji `best_model` nie jest „najlepszym modelem” — start następnego etapu
brać z modelu końcowego albo wybierać po sukcesach.

**C2 po 1 h 37 min** (17.11M → 17.78M): rollouty z limitem ~0–1 % sukcesu (ep_len 1991–2000),
ewaluacja 0/20 we wszystkich 6 punktach. **Zatrzymany 2026-09-15 ~09:50 przy 17.78M**
— przejście do skali translacji (6.36).

### 6.36. Skala translacji OSC pod limit prędkości stawów (2026-09-15)

**Dlaczego.** Po C1 skala obrotu 0.1 nie wystarczyła (ewaluacja w obwiedni sprzętowej 0/20
w 27/30 punktów), a pomiar z 6.35 pokazał, że nasycona translacja ±1 (0.05 m/krok)
przekracza limit w 73–90 % prób niezależnie od skali obrotu. Jedna zmienna naraz: obrót
zostaje 0.1, zmieniana tylko translacja.

**Implementacja.** `with_osc_output_max(ctrl_cfg, pos_max, rot_max)` w
`envs/controller_scale.py`, klucz YAML `osc_pos_output_max`, `compare_models --pos-max`,
most `policy_bridge.py --pos-max` (POS_SCALE = 0.065 · pos_max / 0.05 — kalibracja Webotsa
z 6.29 była przy 0.05; Servo liniowo proporcjonalnie, niekalibrowane).

**Pomiar** (`eval_2026-09-15/measure_pos_scale.py`, `pos_scale.csv`) — metoda jak 6.35 v2,
skala obrotu 0.1, stany z modelu końcowego C1, 30 prób na tryb, bez limitu. Nowy tryb
**zero** (akcja 0) mierzy dno: prędkość odziedziczoną po ruchu polityki i od kontaktów.

| pos_max [m] | zero: > limit | transl ±1 (1 oś): > limit | przes./krok | transl ±1 (3 osie) + obrót ±1: p95 | > limit |
|---|---|---|---|---|---|
| 0.050 | 17 % | 37 % | 8.52 mm | 3.76 | **70 %** |
| 0.030 | 27 % | 30 % | 4.64 mm | 3.23 | **70 %** |
| 0.020 | 27 % | 30 % | 3.22 mm | 4.37 | **37 %** |
| 0.015 | 33 % | 37 % | 2.00 mm | 3.06 | 30 % |
| 0.010 | 23 % | 27 % | 1.84 mm | 3.73 | 33 % |
| 0.007 | 23 % | 27 % | 1.11 mm | 2.21 | 37 % |

Kontrola ważności: przesunięcie/krok maleje ze skalą (8.52 → 1.11 mm).

Wnioski:

- nasycona komenda spada z 70 % do poziomu dna przy **0.02**; mniejsze skale nic nie dodają;
- **dno ~17–33 % prób ponad limitem przy zerowej komendzie** — stawy nadgarstka (armature 0,
  damping 0.01) rozpędzają się od kontaktów i od ruchu sprzed testu. Tego nie usunie żadna skala;
  polityka musi nauczyć się ruchu, który tego unika, albo limit będzie ją nadal obcinał
  w ~1/4 sytuacji. Ogony p95 2–4 rad/s także przy zerze wskazują na kontakty.

Wybór: **0.02 m** — najmniejsza zmierzona skala, przy której nasycona komenda schodzi do dna,
z zachowaniem największej prędkości (3.2 mm/krok na jednej osi, ~64 mm/s).

**Test startu** — model końcowy C1 (trenowany przy translacji 0.05, obrocie 0.1) w skali
translacji 0.02, obrót 0.1, E-stop 20 N / 6 mm, h = 2000, n = 20
(`eval_2026-09-15/start_pos002_{nolim,hw}.csv`):

| warunki | sukcesy | wciśnięcia/ep | kolizje kroki/ep | stuck |
|---|---|---|---|---|
| bez limitu | 0/20 | 0.55 | 5.2 | 13 |
| limit 0.8727 | 0/20 | 0.15 | 99.0 | 12 |

Reguła decyzji zapisana przed testem: jeśli z limitem ≥ połowa wciśnięć bez limitu → trening
bezpośrednio w obwiedni sprzętowej; inaczej dwa etapy. 0.15 / 0.55 = 27 % → **dwa etapy**.
Limit nadal mocno szkodzi starej polityce (kolizje 5 → 99), choć ta jest rozstrojona o 2.5x
w translacji, więc to nie rozstrzyga hipotezy.

**Łańcuch** `logs/board_6dof/pos002_chain.sh` (start 2026-09-15 10:13):

- **D1** `ppo_board_6dof_pos002_nolim.yaml`: z **modelu końcowego** C1, translacja 0.02,
  obrót 0.1, bez limitu w treningu (jak C1), ewaluacja od początku na 0.8727, 3M, h = 2000;
- **D2** `ppo_board_6dof_pos002_hw.yaml`: z **modelu końcowego** D1 (poprawka błędu z 6.35),
  limit 0.8727, 4M. Startuje tylko, jeśli D1 zapisał `ppo_board_final.zip`.

**D1 po 4 h (19.03M → 20.61M, 1.6M kroków):** rollouty treningowe **bez limitu** — ep_len 2000
przez cały bieg (~0 % sukcesów), ep_rew ~−1.0 bez trendu; ewaluacja w obwiedni sprzętowej 0/20
we wszystkich 15 punktach. Dla porównania C1 (translacja 0.05) doszedł do ~40 % bez limitu.

**Czas biegu.** SB3 `time/fps` spadł z 294 do ~110, ale rollout nie zwolnił: iteracja stała
~64 s (257 fps) przez cały bieg. 15 ewaluacji po ~620 s = 2.33 h z 4.02 h (58 %) — 20 epizodów
× 2000 kroków bez sukcesów na jednym env (~72 kroki/s). Poprawka na kolejne biegi: ewaluacja
na kilku procesach albo rzadziej.

**Diagnoza: sufit siły OSC?** Siła docisku OSC ∝ kp · Λ · (odległość celu), a cel jest najwyżej
`output_max` od chwytaka — translacja 0.02 zamiast 0.05 obcina sufit siły ~2.5x (szacunek:
~40 N → ~16 N, poniżej szczytu 20 N). Test: model końcowy C1, translacja 0.02, obrót 0.1,
bez limitu, h = 2000, n = 20, te same ziarna (`start_pos002_soft5N.csv`):

| przycisk | sukcesy | wciśnięcia/ep | kolizje kroki/ep | stuck |
|---|---|---|---|---|
| E-stop 20 N | 0/20 | 0.55 | 5.2 | 13 |
| miękki 5 N (jak start etapu A) | 0/20 | 1.05 | 56.6 | 12 |

Siła odpowiada za część (wciśnięć 2x więcej na miękkim), ale **nie jest główną blokadą** —
nawet na miękkim przycisku bez limitu 0/20 i 12/20 zacięć. Polityka przy translacji 0.02
nie wykonuje zadania z powodu spowolnienia/rozstrojenia, a fine-tune przez 1.6M tego nie
odbudował. **Zmniejszanie skal akcji jako fine-tune: obrót 0.1 — polityka się dostraja (~40 %
bez limitu), ale bez zysku w obwiedni sprzętowej; translacja 0.02 — zadanie się rozpada.**

Wyniki: _decyzja o D1/D2 po konsultacji._

### 6.37. Limity prędkości według instrukcji Gen3 (User Guide R07) — sprostowanie 6.31 (2026-09-15)

Źródło: Kinova, *Gen3 Ultra lightweight robot User Guide*, R07
(https://www.kinovarobotics.com/uploads/User-Guide-Gen3-R07.pdf).
Kod drivera: `Kinovarobotics/ros2_kortex`, `kortex_driver/src/hardware_interface.cpp` (gałąź main).

**Limity stawów 6 DoF (s. 98–99):**

| tabela | kiedy obowiązuje | j1–j3 (duże) | j4–j6 (małe) |
|---|---|---|---|
| 46 — joint speed, limity ogólne | sterowanie wysokiego poziomu | **1.39 rad/s** (79.64 °/s) | **1.22 rad/s** (69.91 °/s) |
| 47 — joint speed | **tylko admitancja i sterowanie siłą** | 0.8727 rad/s (50 °/s) | 0.8727 rad/s |
| 48 — przyspieszenie, twarde | — | 5.2 rad/s² | 10.0 rad/s² |
| 49 — przyspieszenie | angular joystick, joint trajectory | 1.0 rad/s² | 10.0 rad/s² |

Tryby a stosowane limity (s. 99): Cartesian trajectory i **Cartesian joystick (twist) —
pozycja i prędkość stawów, bez przyspieszenia**; angular trajectory/joystick — także przyspieszenie.

**Zachowanie na limicie (s. 100):**

- tryby kątowe: prędkość stawu „max out at speed limit” (nasycenie per staw);
- **wszystkie tryby kartezjańskie: prędkości wszystkich stawów skalowane proporcjonalnie**, tak że
  żaden staw nie przekracza limitu **i zachowany jest zadany kierunek ruchu**;
- Cartesian joystick: normy prędkości narzędzia ograniczone do **0.5 m/s** i **0.8727 rad/s
  (50 °/s)** — komenda przeskalowana proporcjonalnie, kierunek zachowany.

**Tory sterowania w ros2_kortex:**

- kontrolery stawowe (`joint_trajectory_controller`) → `LOW_LEVEL_SERVOING`, driver wysyła pozycje
  wprost co cykl (`set_position`, bez ograniczania). Instrukcja (s. 92, 105): w trybie niskiego
  poziomu ochrony biblioteki sterowania **nie są stosowane**. Ograniczeniem jest fizyka aktuatora
  (maks. bez obciążenia 13 RPM = 1.36 rad/s duże, 25 RPM = 2.62 rad/s małe, s. 20) i monitory
  bezpieczeństwa (s. 123: duże ostrzeżenie 100 °/s, błąd 120 °/s; małe 180/200 °/s → **fault**,
  robot staje);
- `twist_controller` → `SINGLE_LEVEL_SERVOING` + `SendTwistCommand` = Cartesian joystick
  wysokiego poziomu: limity z tabeli 46 ze **skalowaniem proporcjonalnym** i kapy narzędzia
  0.5 m/s / 0.8727 rad/s;
- trajektorie wysokiego poziomu naruszające limity są **odrzucane**, nie przycinane (s. 102–103).

**Konsekwencje dla dotychczasowej pracy:**

1. **0.8727 rad/s dla stawów to limit admitancji/sterowania siłą, nie ogólny.** Wartości z PR #241
   (1.3963 / 1.2218) były zgodne z tabelą 46. Sprostowanie z 6.31 („PR #241 1.6x za luźny, właściwe
   0.8727 z joint_limits.yaml”) było **błędne** — `joint_limits.yaml` w ros2_kortex podaje wartość
   konserwatywną (tę samą co admitancja), używaną przez planer MoveIt.
2. **Forma limitu w symulacji była niewłaściwa dla trybu kartezjańskiego.** Hak `_limited_integration`
   przycina każdy staw osobno, co zmienia kierunek ruchu. Kinova w trybie twist skaluje wszystkie
   stawy proporcjonalnie i zachowuje kierunek.
3. Wszystkie wyniki „pod limitem 0.8727” (6.31–6.36: hwlim, hwlim_s1, hwlim_curr, hwlim_curr3,
   estop_hw, etap B, C1/C2, D1) liczone były w obwiedni **surowszej niż sprzęt** — co do wartości
   (1.6x ramię, 1.4x nadgarstek) i co do formy. Skale akcji z 6.35–6.36 (obrót 0.1, translacja 0.02)
   były obejściem tego modelu.
4. Otwarte: który tor zostanie użyty na robocie. Most (IK + JointTrajectory, także MoveIt Servo →
   JTC) idzie przez `LOW_LEVEL_SERVOING` — bez limitów Kinovy, z ryzykiem faultu przy szybkich
   ruchach. Tor twist (`twist_controller`) daje dokładnie opisane skalowanie i jest bezpieczniejszy.

**Implementacja limitu wg instrukcji** (2026-09-15; D1 zatrzymany przy 20.73M).
`ButtonBoardEnv`: `joint_vel_limit_mode` = `"clip"` (dotychczasowy, domyślny — stare wyniki
odtwarzalne) albo `"scale"` (proporcjonalnie, kierunek zachowany) oraz `eef_twist_limits`
= (lin m/s, ang rad/s). W haku `_limited_integration` po każdym podkroku: twist narzędzia
t = J·v (`mj_jacSite` na miejscu TCP), części liniowa i kątowa przeskalowane osobno do kapów,
powrót do stawów tłumionymi najmniejszymi kwadratami, potem skalowanie stawów do limitu,
q = q_prev + v·dt. Kinova skaluje komendę, a symulacja zrealizowaną prędkość — przybliżenie.
`compare_models --kinova-limits` = [1.39, 1.39, 1.39, 1.22, 1.22, 1.22] + tryb `scale` +
(0.5 m/s, 0.8727 rad/s). YAML: `joint_vel_limit_mode`, `eef_twist_limits`.
Weryfikacja: `eval_2026-09-15/verify_kinova_limits.py`.

**Weryfikacja fizyczna** (model A, E-stop 20 N, 3 epizody × 600 kroków z twardymi resetami,
ostatni podkrok każdego kroku sterowania, 1800 próbek):

| warunek | wynik | wymaganie |
|---|---|---|
| max \|v_i\| / lim_i po limicie | 1.000000 | ≤ 1 |
| min cos(v, v przed skalowaniem stawów) | 1.000000000000 | = 1 (kierunek zachowany) |
| max \|v narzędzia\| / max \|ω\| | 0.5000 m/s / 0.8727 rad/s | ≤ 0.5 / ≤ 0.8727 |
| max \|q − (q_prev + v·dt)\| | 0 | = 0 |

Skalowanie stawów aktywne w 17.3 % kroków, kapy narzędzia w **70.2 %**. Surowa prędkość
przekraczała limit stawu w 17.8 % kroków, a przycięcie per staw zmieniłoby kierunek ruchu
(cos < 0.999) tylko w 7.5 % — zniekształcenie kierunku nie było głównym mechanizmem szkody;
dominuje ograniczenie tempa, głównie przez kapy narzędzia. Regresja trybu domyślnego
(`clip`, k = 1700, limit 0.8727): obserwacje i nagrody identyczne bit w bit.

**Model A w obwiedni zgodnej z instrukcją** (E-stop 20 N / 6 mm, h = 2000, n = 20, te same ziarna,
`eval_2026-09-15/A_{nolim,kinova}.csv`):

| warunki | sukcesy | wciśnięcia/ep | czas sukcesu | kolizje kroki/ep |
|---|---|---|---|---|
| bez limitu | 15/20 | 3.80 | 21.2 s | 5.3 |
| limity wg instrukcji (tryb twist) | 1/20 | 1.15 | 24.6 s | 20.6 |
| dla porównania: 0.8727 per staw (`estop_hw`, eval 16.01M) | 0/20 | — | — | — |

Obwiednia zgodna ze sprzętem nadal odbiera modelowi większość skuteczności, ale w przeciwieństwie
do modelu 0.8727 per staw sygnał jest wyraźny (1.15 wciśnięcia/ep, 0 zacięć), co daje punkt
startowy do dotrenowania w tej obwiedni.

### 6.38. Dotrenowanie w obwiedni zgodnej z instrukcją Gen3 (2026-09-15)

**Uzasadnienie.** Model A (E-stop 20 N / 6 mm, bez limitu 15/20 przy h = 2000) w obwiedni
zgodnej z instrukcją (6.37) zachowuje wyraźny sygnał: 1/20 sukcesów, 1.15 wciśnięcia/ep, 0 zacięć.
Poprzednie punkty startowe w obwiedni 0.8727 per staw dawały 0–0.25 wciśnięcia/ep.

**Konfiguracja** `training/configs/ppo_board_6dof_kinova_ft.yaml`:

- start: `logs/board_6dof/estop_curr/best_model/best_model.zip` (16.01M);
- limity od kroku 0, bez kurikulum: stawy [1.39, 1.39, 1.39, 1.22, 1.22, 1.22] rad/s w trybie
  `scale`, kapy narzędzia 0.5 m/s i 0.8727 rad/s; domyślne skale OSC (0.05 m, 0.5 rad);
- E-stop 20 N / 6 mm, h = 2000, lr 1e-4, target_kl 0.03, `log_std_max` 0.0, 8M kroków;
- ewaluacja w tej samej obwiedni, 20 epizodów na **2 procesach co 200k** kroków (klucz
  `n_eval_envs` w `train_board.py`) — skrócenie narzutu ewaluacji opisanego w 6.36;
- bez kryterium przerwania: przełom z `LogStdClamp` (6.25) wymagał wielu milionów kroków,
  więc ocena trendu na podstawie ~1.5M kroków byłaby przedwczesna.

Start zweryfikowany w logu (`[limity] ... tryb=scale, eef_twist=[0.5, 0.8727]; ewaluacja: 2 env co
200000`). Pierwsze iteracje: ep_len ~1980–2000, ep_rew −1.86 → −1.68, approx_kl ~0.02, ~255 fps.

**Przebieg.** Bieg prowadzony w trzech częściach (przerwy na wyłączenie maszyny), wznawiany
z checkpointów 17 210 624 i 19 210 624; zatrzymany na **23 410 624** (z planowanych 24.01M),
bo trend był już rozstrzygnięty. Logi części: `train_part{1,2,3}.log`, kopie historii ewaluacji
`eval/evaluations_part{1,2,3}.npz` (`EvalCallback` nadpisuje plik przy każdym wznowieniu).

**Ewaluacja w obwiedni sprzętowej** (limity wg 6.37, E-stop 20 N / 6 mm, h = 2000, 20 epizodów
co 200k kroków, 35 punktów pomiarowych):

| faza | punkty | sukcesy łącznie | najlepszy punkt | ep_rew średnio |
|---|---|---|---|---|
| 16.21–17.21M | 6 | 1/120 | 1/20 | −1.23 |
| **17.41–19.01M** | 9 | **27/180** | **8/20 (17.41M)** | −1.28 |
| 19.41–23.21M | 20 | 13/400 | 2/20 | −1.28 |

Kolejne najlepsze punkty: 17.81M 5/20, 18.01M 4/20, 18.41M 3/20.

**Wynik.** Dotrenowanie w obwiedni zgodnej z instrukcją **przywraca sukcesy tam, gdzie wszystkie
warianty z limitem 0.8727 per staw dawały zero** — z 1/20 na starcie (model A, 6.37) do 8/20
w szczycie. Szczyt wypada ok. 1.4–2.0M kroków po starcie, po czym skuteczność opada do
~0.7/20 średnio i już nie wraca. Jest to ten sam wzorzec co w 6.25 (sufit ok. 16M, dalszy
trening degraduje politykę), tyle że w nowej obwiedni.

Uwaga do wyboru modelu: `EvalCallback` zapisuje `best_model` po **średnim rewardzie**, a nie po
liczbie sukcesów — przy tak zaszumionej ewaluacji wskazał 19.81M (rew −0.44), a nie 17.41M
(8/20). Model na sprzęt wybierany jest osobnym pomiarem na parach (n = 40, te same ziarna) —
kandydaci: 17.41M, 17.81M, model końcowy 23.41M oraz model A jako odniesienie.

**Pomiar rozstrzygający** (obwiednia sprzętowa: limity wg 6.37 + E-stop 20 N / 6 mm, h = 2000,
n = 40, te same ziarna dla wszystkich modeli; `logs/board_6dof/eval_2026-09-16/cand_*.csv`,
analiza `paired_candidates.py`):

| model | sukcesy | wciśnięcia/ep | czas sukcesu | kolizje kroki/ep | stuck |
|---|---|---|---|---|---|
| **checkpoint 17.41M** | **10/40 (25 %)** | 2.20 | 61.5 s | **65.8** | 0 |
| **checkpoint 17.81M** | **7/40 (18 %)** | 1.70 | 55.3 s | **10.8** | 1 |
| model końcowy 23.41M | 0/40 | 0.42 | — | 17.6 | 1 |
| A (punkt startowy) | 1/40 | 1.15 | 24.6 s | 24.8 | 2 |

Testy znaków na parach (sukcesy | wciśnięcia):

| para | sukcesy | p | wciśnięcia | p |
|---|---|---|---|---|
| 17.41M vs 23.41M | 10:0 | **0.00195** | 26:4 | **5.9e-05** |
| 17.41M vs A | 10:1 | **0.0117** | 19:10 | 0.136 |
| 17.81M vs 23.41M | 7:0 | **0.0156** | 19:4 | **0.0026** |
| 17.81M vs A | 7:1 | 0.0703 | 17:10 | 0.248 |
| 17.41M vs 17.81M | 8:5 | 0.581 | 16:14 | 0.856 |

**Wnioski.**

1. **Dotrenowanie w obwiedni zgodnej z instrukcją daje pierwsze polityki działające pod
   limitami sprzętowymi**: 25 % i 18 % skuteczności wobec 2 % modelu startowego
   (17.41M vs A: p = 0.0117). Wszystkie warianty z limitem 0.8727 per staw dawały 0.
2. **Degradacja po szczycie jest istotna statystycznie**: model końcowy przegrywa z obydwoma
   szczytami (10:0 i 7:0, p ≤ 0.016) i nie różni się od modelu startowego. Potwierdza to regułę
   z 6.25 — po osiągnięciu sufitu dalszy trening szkodzi.
3. **Oba szczyty są nieodróżnialne pod względem skuteczności** (8:5, p = 0.58), ale różnią się
   **kolizyjnością 6x**: 65.8 wobec 10.8 kroku/epizod. Kryterium bezpieczeństwa z 6.31
   (poniżej 20 kroków kolizji/ep) spełnia tylko **17.81M**, dlatego to on jest kandydatem na
   sprzęt, mimo niższej skuteczności.
4. Skuteczność w obwiedni sprzętowej (18–25 %) pozostaje daleko poniżej 76 % osiąganych bez
   limitów, a czas sukcesu rośnie z ~21 s do ~55–61 s. Transfer jest możliwy, ale kosztowny.

### 6.39. Próba przebicia sufitu w obwiedni sprzętowej — mniejszy `learning_rate` (2026-09-24)

**Uzasadnienie.** W 6.38 szczyt skuteczności (8/20 w ewaluacji, 10/40 w pomiarze na parach)
pojawił się ok. 1.5M kroków po starcie, po czym polityka degradowała się aż do 0/40 przy 23.41M.
Wzorzec zgodny z 6.25: po osiągnięciu sufitu dalszy trening szkodzi. Hipoteza sprawdzana tutaj:
wolniejsza aktualizacja pozwoli utrzymać i przesunąć szczyt zamiast go stracić.

**Konfiguracja** `training/configs/ppo_board_6dof_kinova_ft_lr.yaml`:

- start: `logs/board_6dof/kinova_ft/checkpoints/ppo_board_17810624_steps.zip` — kandydat na
  sprzęt z 6.38 (7/40, kolizje 10.8 kroku/ep);
- **jedyna zmienna: `learning_rate` 1e-4 → 3e-5**;
- bez zmian: limity wg instrukcji (stawy 1.39/1.22 rad/s w trybie `scale`, narzędzie 0.5 m/s
  i 0.8727 rad/s), E-stop 20 N / 6 mm, h = 2000, `target_kl` 0.03, `log_std_max` 0.0,
  ewaluacja 20 epizodów na 2 procesach co 200k kroków;
- 6M kroków (do ~23.8M), katalog `logs/board_6dof/kinova_ft_lr`.

Start zweryfikowany w logu: limity i tryb `scale` dotarły do środowisk, `learning_rate` 3e-5
wczytany z configu, `std` 0.975–0.978, approx_kl ~0.016, ~205 fps.

**Wynik: hipoteza potwierdzona — sufit z 6.38 przebity.** Bieg przeszedł pełne 6M kroków
(17.82M → 23.82M, ~12 h) bez degradacji. Ewaluacja w obwiedni sprzętowej (20 epizodów co 200k,
30 punktów):

| faza | punkty | sukcesy łącznie | najlepszy punkt |
|---|---|---|---|
| 18.0–19.8M | 10 | 51/200 (26 %) | 8/20 |
| 20.0–21.8M | 10 | 72/200 (36 %) | 12/20 |
| **22.0–23.8M** | 10 | **128/200 (64 %)** | **17/20 (22.01M i 23.61M)** |
| cały bieg | 30 | 251/600 (42 %) | — |

Porównanie z 6.38 (ten sam start, `learning_rate` 1e-4): tam szczyt 8/20 pojawił się raz,
~1.5M kroków po starcie, po czym skuteczność spadła do 0–2/20. Tutaj rośnie przez cały bieg.

Sygnały w treningu potwierdzają różnicę: szacowany odsetek sukcesów w rolloutach 0 % → ~46–49 %,
średnia długość epizodu 1998 → ~1310–1360 kroków, ep_rew −1.03 → ~−0.1, approx_kl stabilne
0.016–0.019. Kluczowa różnica jakościowa: **`std` malało 0.96 → 0.84** (polityka coraz
pewniejsza), podczas gdy w 6.38 rosło do 0.99 przy clampie 1.0, co towarzyszyło degradacji.

**Trend nie wygasł na koniec budżetu** — dwa ostatnie tysiące epizodów dają 13–17/20, więc sufit
w tej obwiedni nie został jeszcze osiągnięty. Wybór modelu i kolizyjność rozstrzyga pomiar na
parach (n = 40) w `logs/board_6dof/eval_2026-09-24/`: model końcowy 23.82M, checkpointy 22.01M
i 23.61M oraz poprzedni kandydat na sprzęt 17.81M jako odniesienie.

**Pomiar rozstrzygający** (obwiednia sprzętowa: limity wg 6.37 + E-stop 20 N / 6 mm, h = 2000,
n = 40, te same ziarna; `logs/board_6dof/eval_2026-09-24/`):

| model | sukcesy | wciśnięcia/ep | czas sukcesu | kolizje kroki/ep | stuck |
|---|---|---|---|---|---|
| **model końcowy 23.82M** | **32/40 (80 %)** | 4.03 | 42.5 s | **10.6** | 0 |
| checkpoint 22.01M | 29/40 (72 %) | 3.90 | 44.3 s | 12.3 | 0 |
| checkpoint 23.61M | 27/40 (68 %) | 3.50 | 32.5 s | 50.2 | 1 |
| poprzedni kandydat 17.81M (6.38) | 7/40 (18 %) | 1.70 | 55.3 s | 10.8 | 1 |

Testy znaków na parach: model końcowy vs 17.81M **1:26, p = 4.2e-07** (wciśnięcia 3:26,
p = 1.5e-05); 22.01M vs 17.81M 0:22, p = 4.8e-07; 23.61M vs 17.81M 1:21, p = 1.1e-05.
Trzy modele z tego biegu są między sobą nieodróżnialne (p = 0.27–0.79).

**Wniosek — zadanie rozwiązane w obwiedni sprzętowej.** Model końcowy osiąga **80 % przy
10.6 kroku kolizji na epizod**, czyli spełnia jednocześnie kryterium skuteczności i
bezpieczeństwa z 6.31 (> 40 %, < 20 kroków kolizji), których żaden wcześniejszy wariant nie
spełniał. Wciska średnio 4.03 z 5 przycisków, bez zacięć, w 42.5 s. Dla porównania model bez
żadnych limitów miał 76 % (h = 1500, miękki przycisk) — czyli **koszt obwiedni sprzętowej
zniknął**, a jedyną zmianą, która to umożliwiła, była poprawka modelu limitu (6.37) i
wolniejsze tempo uczenia (6.39).

**MODEL NA SPRZĘT: `logs/board_6dof/kinova_ft_lr/ppo_board_final.zip`** (23.82M).
Most uruchamiać z domyślnymi skalami OSC (`--pos-max 0.05 --rot-max 0.5`) i torem twist
(`twist_controller`), bo tylko tam firmware skaluje prędkości stawów proporcjonalnie (6.37).

Ponieważ trend na koniec biegu nadal rósł, przedłużenie treningu pozostaje otwarte.

### 6.40. Przedłużenie biegu w obwiedni sprzętowej, +6M (2026-09-25)

**Uzasadnienie.** Trend ewaluacji na koniec 6.39 nie wygasł (ostatnie punkty 13–17/20), a model
końcowy osiągnął 80 % w pomiarze na parach. Sprawdzany jest sam czas uczenia: czy dłuższy bieg
przy niezmienionych warunkach podnosi wynik dalej, czy trafia na sufit.

**Konfiguracja** `training/configs/ppo_board_6dof_kinova_ft_lr2.yaml`: start z
`logs/board_6dof/kinova_ft_lr/ppo_board_final.zip` (23.82M), **wszystkie parametry bez zmian**
wobec 6.39 (lr 3e-5, limity wg instrukcji, E-stop 20 N / 6 mm, h = 2000, `target_kl` 0.03,
`log_std_max` 0.0, ewaluacja 20 epizodów na 2 procesach co 200k), +6M kroków (do ~29.8M),
katalog `logs/board_6dof/kinova_ft_lr2`.

Start zweryfikowany w logu. Pierwsze iteracje potwierdzają poziom z końca 6.39: ep_len ~1120–1190
(wobec ~2000 na starcie 6.39), **ep_rew dodatni po raz pierwszy w tej obwiedni** (0.11–0.15),
`std` 0.808, approx_kl 0.020–0.022, ~230 fps.

**Wynik: dalszy wzrost, bez degradacji.** Pełne 6M kroków (23.82M → 29.82M, ~11 h). Ewaluacja
w obwiedni sprzętowej (20 epizodów co 200k, 30 punktów): **451/600 (75 %)** wobec 251/600 (42 %)
w 6.39. Rozkład w czasie:

| faza | sukcesy | najlepszy punkt |
|---|---|---|
| 24.0–25.8M | 121/200 (61 %) | 16/20 |
| 26.0–27.8M | 155/200 (78 %) | 18/20 |
| **28.0–29.8M** | **175/200 (88 %)** | **20/20 (28.02M i 28.62M)** |

Rollouty treningowe: ep_len 1174 → **609** kroków (szacunkowo ~99 % ukończonych epizodów),
ep_rew 0.19 → **0.686**, `std` 0.81 → **0.688** (dalszy spadek, bez śladu rozjeżdżania się),
approx_kl stabilne 0.021–0.026. Ostatnie cztery punkty ewaluacji (17, 15, 16, 15) mogą już
wskazywać plateau w okolicy 80–90 %.

**Pomiar rozstrzygający** (obwiednia sprzętowa, h = 2000, n = 40, te same ziarna;
`logs/board_6dof/eval_2026-09-25/`):

| model | sukcesy | wciśnięcia/ep | czas sukcesu | kolizje kroki/ep (mediana) | epizody bez kolizji | stuck |
|---|---|---|---|---|---|---|
| **model końcowy 29.82M** | 35/40 (88 %) | 4.55 | **23.4 s** | **1.0 (0.0)** | **21/40** | 3 |
| checkpoint 28.02M | 35/40 (88 %) | 4.53 | 24.8 s | 2.0 (0.5) | 20/40 | 1 |
| checkpoint 28.62M | **37/40 (92 %)** | 4.75 | 30.0 s | 3.8 (1.0) | 17/40 | 1 |
| poprzedni model na sprzęt 23.82M (6.39) | 32/40 (80 %) | 4.03 | 42.5 s | 10.6 (2.5) | 11/40 | 0 |

Testy znaków na parach wobec modelu z 6.39:

| miara | 28.02M | 28.62M | 29.82M |
|---|---|---|---|
| sukcesy | 3:6, p = 0.51 | 2:7, p = 0.18 | 4:7, p = 0.55 |
| kolizje | 8:23, **p = 0.011** | 12:21, p = 0.16 | 7:27, **p = 0.00082** |
| czas epizodu | 8:30, **p = 0.00047** | 8:31, **p = 0.00029** | 9:30, **p = 0.0011** |

**Wniosek.** Wzrost skuteczności 80 % → 88–92 % **nie jest istotny statystycznie** przy n = 40
(p = 0.18–0.55) — wymagałby ok. 100 epizodów. Istotnie poprawiły się natomiast dwie pozostałe
miary: **czas zadania skrócił się prawie dwukrotnie** (42.5 s → 23–30 s, p ≤ 0.001 dla wszystkich
trzech modeli) i **kolizyjność spadła ~10x** (10.6 → 1.0 kroku/epizod, p = 0.0008 dla modelu
końcowego; epizodów całkowicie bez kolizji 11/40 → 21/40). Trzy modele z tego biegu są między
sobą nieodróżnialne (p = 0.63–1.0).

**MODEL NA SPRZĘT: `logs/board_6dof/kinova_ft_lr2/ppo_board_final.zip`** (29.82M) — 35/40 (88 %)
przy najniższej kolizyjności (mediana 0 kroków) i najkrótszym czasie (23.4 s). Zastrzeżenie:
3 epizody zakończone zacięciem wobec 0 w modelu z 6.39; alternatywą o zbliżonych parametrach
i 1 zacięciu jest checkpoint 28.02M. Most: domyślne skale OSC (`--pos-max 0.05 --rot-max 0.5`),
tor twist (6.37).

**Potwierdzenie na 100 epizodach** (te same warunki i ziarna; `logs/board_6dof/eval_2026-09-25/n100/`):

| model | sukcesy (95 % CI Wilsona) | wciśnięcia/ep | czas sukcesu | kolizje kroki/ep (mediana) | epizody bez kolizji | stuck |
|---|---|---|---|---|---|---|
| checkpoint 28.62M | **94/100** [87.5–97.2 %] | 4.81 | 28.1 s | 3.6 (1.0) | 45/100 | 3 |
| **checkpoint 28.02M** | **92/100** [85.0–95.9 %] | 4.72 | **23.9 s** | **2.3 (1.0)** | **49/100** | 2 |
| model końcowy 29.82M | 87/100 [79.0–92.2 %] | 4.51 | 22.4 s | 5.0 (1.0) | 48/100 | 4 |
| poprzedni model 23.82M (6.39) | 74/100 [64.6–81.6 %] | 3.85 | 39.5 s | 23.7 (3.5) | 28/100 | 1 |

Testy znaków wobec modelu z 6.39 — wszystkie różnice istotne:

| miara | 28.02M | 28.62M | 29.82M |
|---|---|---|---|
| sukcesy | 4:22, **p = 5.3e-04** | 4:24, **p = 1.8e-04** | 6:19, **p = 0.015** |
| wciśnięcia | 4:25, **p = 1.0e-04** | 4:25, **p = 1.0e-04** | 6:20, **p = 9.4e-03** |
| kolizje | 20:62, **p = 3.7e-06** | 24:60, **p = 1.1e-04** | 21:65, **p = 2.2e-06** |
| czas epizodu | 15:81, **p = 4.0e-12** | 17:81, **p = 3.6e-11** | 17:76, **p = 4.5e-10** |

Modele z 6.40 nie różnią się między sobą istotnie (p = 0.12–1.0).

**Poprawka do wyniku n = 40.** Przy 40 epizodach najlepszy wyglądał model końcowy (kolizje
1.0 kroku/ep, mediana 0); przy 100 epizodach jego kolizyjność wynosi 5.0, a skuteczność 87 % —
najsłabszą z trzech. Kolejny przypadek reguły z 6.32: wynik na 20–40 ziarnach nie replikuje się
i nie może rozstrzygać wyboru modelu.

**MODEL NA SPRZĘT (ostatecznie): `logs/board_6dof/kinova_ft_lr2/checkpoints/ppo_board_28023552_steps.zip`**
— 92/100 [85–96 %], 4.72 wciśnięcia/ep, 23.9 s, 2.3 kroku kolizji/ep (mediana 1, połowa epizodów
bez kolizji), 2 zacięcia. Checkpoint 28.62M ma nominalnie wyższą skuteczność (94 %), ale różnica
jest nieistotna (2:4, p = 0.69), przy o 18 % dłuższym czasie i wyższej kolizyjności.

**Wynik dla pracy.** W obwiedni sprzętowej (limity prędkości wg instrukcji Gen3, E-stop 20 N
z progiem 6 mm, h = 2000) polityka osiąga **92 % skuteczności przy 2.3 kroku kolizji na epizod
i czasie 23.9 s**. Dla porównania punkt wyjścia tej ścieżki (model A, 6.37) miał w tych samych
warunkach 1/20, a wszystkie warianty liczone przy błędnym modelu limitu (6.31–6.36) — zero.

**Nagrania** (`docs/video/`, model 28.02M, te same warunki i ziarna co tabela n = 100; 1280×720,
20 fps = czas rzeczywisty przy `control_freq` 20 Hz):

- `model_hw_successes.mp4` — cztery kolejne sukcesy, ziarna 1262 / 1253 / 1258 / 1244
  (211 / 213 / 226 / 231 kroków, 0–1 kroku kolizji), 44 s;
- `model_hw_failure.mp4` — ziarno 1292, 3/5 przycisków, epizod zakończony zacięciem
  (jedno z 2 na 100), 100 s.

Liczby kroków zgadzają się co do jednego z CSV ewaluacji, co potwierdza parowanie ziaren między
`watch_board.py` a `compare_models.py`.

**`watch_board.py` dostał flagi obwiedni sprzętowej** (`--kinova-limits`, `--hw-limits`,
`--estop-config`, `--button-stiffness`, `--pos-max`, `--rot-max`, `--no-finger-gate`) oraz
`--seeds`, `--fps`, `--width`, `--height`. Stałe limitów są importowane z `compare_models.py`,
żeby nie istniały w dwóch miejscach (ta sama klasa błędu co 6.22/6.24). **Bez tych flag nagranie
pokazuje INNE zadanie niż pomiar** — miękki przycisk i brak limitów prędkości. Polecenie użyte do
nagrań jest w nagłówku `watch_board.py`.

Domyślny model w `ros2_bridge/policy_bridge.py` przestawiony z `ft_sc1_v23_long` (15.91M, uczony
bez limitów) na model na sprzęt 28.02M.

### 6.41. Test mostu ROS 2 w Webots dla modelu na sprzęt (2026-10-01)

Pierwsze uruchomienie modelu 28.02M na moście. Stos: Webots + `spot_launch.py` + `moveit_launch.py`,
Servo z `servo_launch.py`. Skrypty i logi: `logs/board_6dof/eval_2026-10-01/`.

#### Warstwa B1 (obserwacja + polityka) — POTWIERDZONA dla nowego modelu

| | wzorzec robosuite | most w Webots |
|---|---|---|
| `a[0:3]` | `[-1.0, -0.431, -1.0]` | `[-1.0, -0.43, -1.0]` |
| `\|a\|` średnie | 0.899 | 0.899 |
| nasycenie | 71 % | 71 % |
| dystans / align | 0.045 / 89.9° | 0.045 / 89.9° |

Wektor obserwacji zgodny **co do 0.17 mm w każdym bloku** (`b1_reference.py`, `b1_diff.py`,
`--dump-obs` w moście), 0 kroków z NaN. Warunek: wzorzec musi dostać te same stałe chwytaka co
most (`GRIPPER_*_MED`) — chwytak w robosuite drga (qvel do 78 rad/s), więc jego chwilowej wartości
nie da się porównywać krok do kroku. Bez podstawienia akcja zmienia się z `\|a\|` 0.899 na 0.804.

Sprostowanie oczekiwania: model uczony w limitach Gen3 **nie** komenderuje łagodniej. Nasycenie
to te same 71 %, a `\|a\|` wzrosło z 0.785 (ft_sc1_v23_long) na 0.899. Polityka żąda maksimum
i pozostawia skalowanie limiterowi.

#### Warstwa B2 (pętla zamknięta) — ZREALIZOWANY RUCH NIE ZALEŻY OD AMPLITUDY

Miara po obu stronach identyczna: `dp` = przyrost pozycji EEF, `dR` = kąt geodezyjny orientacji,
mediana na krok. Wzorzec robosuite z tego samego stanu startowego (`b2_robosuite_trace.py`):
**7.92 mm i 2.35°/krok**, align 89.9° → 20.7°, 3/5 przycisków w 300 krokach.

| bieg | droga | zmienna | `dp` | `dR` | align po 300 |
|---|---|---|---|---|---|
| C | Servo | horyzont 10 ms, 1.0 m/s | 0.15 | 0.03 | 83.4° |
| A | Servo | + 5 podkroków | 0.33 | 0.03 | 83.4° |
| B | Servo | + tempo 0.158 m/s / 0.82 rad/s | 0.20 | 0.04 | 79.7° |
| D | Servo | `publish_period` 0.05 (param set) | 0.25 | 0.06 | 78.9° |
| — | IK | `POS_SCALE` 0.065, horyzont 0.02 s | 36.9 na starcie, potem 0 | 8.14 | 33.1°, blokada stawu |
| E | IK | `POS_SCALE` 0.0139 (÷4.66) | 15–25 na starcie, potem 0 | — | 60.7°, blokada |
| **F** | IK | **horyzont 0.05 s = okres sterowania** | **1.48 śr.** | **0.45 śr.** | **23.6°** |

Obalone pomiarem, po kolei: amplituda komendy (zmniejszenie 4.66x **nie zmniejszyło** ruchu —
15–25 mm/krok przy zadanych 13.9), liczba podkroków (2.2x), dławienie kolizyjne
(`collision_velocity_scale` = 1.0 przez cały bieg), `publish_period` ustawiany na żywo
(zrzut komend pokazuje `time_from_start` 10 ms mimo raportowanych 0.05 — Servo czyta ten
parametr raz, przy starcie).

**Przyczyna wspólna: horyzont punktu trajektorii krótszy od okresu sterowania.** IK wysyłał
`time_from_start` 0.02 s, Servo 0.01 s, a komendy idą co 0.05 s. Kontroler dostaje cel
nieosiągalny w zadanym czasie, jedzie z maksymalną prędkością i zostaje **wywłaszczony** następną
komendą. Zrealizowany ruch przestaje zależeć od amplitudy — zależy od tego, ile kontroler zdąży.
To tłumaczy dwa pozornie sprzeczne objawy jednym mechanizmem: IK pędzi 4.7x za szybko i ucieka
ramieniem na 0.24 m do blokady stawu, Servo pełza 50x za wolno i staje na singularności.
Servo publikuje przy tym punkty **bez prędkości** (`velocities: []`), czyli kontroler nie dostaje
nawet informacji, jak szybko ma jechać.

**Bieg F potwierdza tezę jakościowo, nie ilościowo.** Horyzont 0.05 s plus skale dobrane tak, by
ZADANA delta równała się tej, którą robosuite REALIZUJE (9.3 mm, 2.76° przy `\|a\|`=1): średnie
`dp` rośnie 0.28 → **1.48 mm** (5.3x), `dR` 0.04 → **0.45°** (11x), kroki bez ruchu spadają
78 % → 33 %, a **align dochodzi do 23.6 %** wobec 20.7° w robosuite — manewr obrotu nadgarstka
wykonuje się po raz pierwszy. Ramię przestaje uciekać. Zostaje luka tempa 5.4x i jedna trzecia
kroków stojących (podejrzenie: nieudane `compute_ik`, nieinstrumentowane).

#### Test osi: znak i kierunek realizacji akcji (`--axis-test`)

Luka metodologiczna: **B1 porównuje sam wektor akcji, nie jego interpretację.** Zgodność co do
0.001 nie mówi nic o tym, czy `a[0] = -1` znaczy w Webots ten sam kierunek co w robosuite.
Test: stała akcja ±1 na każdej z 12 osi przez 20 kroków, pomiar przesunięcia punktu chwytu
i kąta geodezyjnego orientacji. Skrypty: `--axis-test` w moście, `axis_robosuite.py`.

**Wszystkie 12 osi zgodne co do znaku i osi dominującej.** Odwrócenia ramki nie ma.
Wyszły natomiast trzy rozbieżności, każda istotna:

| | most | robosuite |
|---|---|---|
| translacja na oś | 4.6–5.0 mm/krok, **izotropowa** | 1.7 / 6.7 / 12.9 mm/krok (X / Y / Z) |
| +X od pozy home | 97 mm swobodnie | **33.9 mm — opór tablicy** |
| przesunięcie chwytaka przy obrocie ±RX | **14.9 mm** przy 27.8° | **350 mm** przy 45.1° |

1. **W Webots nie ma przeszkody.** Przyciski nie mają fizyki (6.24), ale konsekwencja jest
   szersza: ramię przejeżdża przez tablicę na wylot. Wszystkie pomiary tempa z 6.41 robione są
   w scenie bez przeszkody, której polityka uczyła się unikać.
2. **Mechanizm Webotsa jest izotropowy, OSC nie.** Jedna stała `POS_SCALE` nie może trafić
   w trzy różne wzmocnienia osi — to ogranicza dokładność kalibracji z góry.
3. **Obrót realizuje się wokół innego punktu.** Po normalizacji na kąt most daje ~15 mm
   przesunięcia chwytaka tam, gdzie robosuite daje ~215 mm (**14x mniej**). W robosuite obrót
   nadgarstka zamiata chwytak po łuku o promieniu rzędu `GRIP_OFFSET`; na moście chwytak obraca
   się niemal w miejscu. To dotyczy **głównego kanału tej polityki** — zadanie jest rozwiązywane
   obrotem nadgarstka (align 89.9° → 20.7°), a nie dojazdem. Hipoteza: różny punkt obrotu
   (`GRIP_OFFSET` wzdłuż osi Z pozy docelowej) albo niezdolność OSC do utrzymania pozycji przy
   skalowaniu prędkości stawów. NIEROZSTRZYGNIĘTE.

Obrót na moście idzie też 0.57x wolniej (1.35–1.44 wobec 2.25–2.48 °/krok). Próba nadrobienia
tego mnożnikiem `ROT_SCALE` ×1.7 **pogorszyła wynik** (mediana `dp` 7.24 → 0.38, kroki stojące
19 % → 31 %), więc nie jest to brakująca stała.

#### Kalibracja skali przy poprawnym horyzoncie

Po ustawieniu horyzontu 0.05 s most realizuje ~19 % zadanej komendy (OSC w robosuite ~26 %).
Sweep `POS_SCALE`, po 2 powtórzenia: **0.0279 trafia w tempo robosuite** — mediana `dp`
7.24 i 7.40 mm wobec 7.92, powtórzenia zgodne co do 2 %. Przy 0.0186 jedno powtórzenie
zdegenerowało: ramię zaklinowało się w pozie, z której `compute_ik` zwraca **NO_IK_SOLUTION
w 170/300 kroków** — most przestaje wtedy wysyłać cokolwiek i układ nie ma jak wyjść ze stanu
absorbującego. W pozostałych biegach 0/300 błędów IK.

**Rozrzut między biegami.** Ta sama konfiguracja, trzy powtórzenia pod rząd: średnie `dp`
2.80 / 2.87 / 2.39 mm (±10 %). Ale pojedyncze biegi tej samej konfiguracji puszczane w innych
momentach dały 1.48 i 4.99. **Porównywać warianty wolno tylko w jednej serii.** Wcześniejszy
wniosek „horyzont daje 5.3x" jest zawyżony; uczciwie: przesuwa most z 0.28 na ~2.6 mm, czyli
rząd wielkości, i tego rozrzut nie unieważnia. Kroki, w których IK zwraca rozwiązanie, a ramię
nie drga: 19–43 % zależnie od biegu — to kontroler, nie kinematyka.

#### Zmiany w narzędziach

`policy_bridge.py`: `--dump-obs`, kolumny `dp`/`dR` z medianami w podsumowaniu, `--ik-horizon`,
`--exec-pos-scale`/`--exec-rot-scale` (kalibracja mechanizmu — świadomie ODDZIELONE od
`--pos-max`/`--rot-max`, które mówią, czym trenowano model), `--servo-substeps`,
`--servo-vel-lin`/`--servo-vel-rot` (knoby wprost w m/s i rad/s). Domyślny model przestawiony
na 28.02M. `TIME_FROM_START` 0.02 zostaje domyślne do czasu rozstrzygnięcia luki tempa.

Pułapka środowiskowa: `/joint_states` podaje stawy w kolejności `1,2,4,5,3,6` (most przestawia
po nazwach). Druga: `set -u` wywraca `source /opt/ros/humble/setup.bash`.

### 6.42. Geometria sceny i poza startowa: korpus Spota, kamera, odległość postoju (2026-10-02/04)

Kampania wywołana trzema obserwacjami użytkownika, z których **żadnej nie dało się zobaczyć
w dotychczasowych metrykach**. Wynik końcowy: **100/100** w scenie wierniejszej niż ta,
w której mierzono 92/100 z 6.40.

#### Co było nie tak ze sceną

**1. Korpus Spota i kamera nie istniały w treningu.** Zmierzone z `protos/Spot.proto`
(suma AABB 16 pudełek `BODY_BO` z uwzględnieniem obrotów sześciu z nich) i z `Kinect.proto`
(wariant `foot FALSE` → geometria kolizyjna to listwa sensora 0.28 × 0.038 × 0.064, nie klocek
0.084 ze stojaka). Montaż z TF: `base_link → gen3_base_link` = [0.256, 0, 0.112], rotacja
jednostkowa. W ramce podstawy ramienia korpus zajmuje X −0.729…+0.266, Y ±0.139,
Z −0.202…+0.002; kamera X +0.209…+0.273, Y ±0.140, Z −0.026…+0.012.

Koszt tej luki (model 28.02M, n=40, te same ziarna):

| scena | sukcesy | kolizje kroki/ep | kontakt ze Spotem |
|---|---|---|---|
| bez Spota (tak uczono model) | 35/40 (88 %) | 2.0 | — |
| + korpus | 21/40 (52 %) | 37.0 | 293 kroku/ep, 40/40 ep. |
| + korpus + kamera | 20/40 (50 %) | 89.5 | 446 kroku/ep, 40/40 ep. |

**2. Kamera nadgarstkowa nie widziała tablicy.** Oś narzędzia w pozie startowej to
[0.002, 0, −1] — chwytak pionowo w dół. Kąty do przycisków 48.8–120.6° przy połowie FOV 32.5°,
czyli **0/5 w kadrze, górne przyciski za kamerą**. Percepcja na sprzęcie (ArUco → nadzorca →
`target_relative_pos`) nie miała z czego wystartować; w symulacji niewidoczne, bo env podaje
cel z informacji uprzywilejowanej.

**3. Dolne przyciski.** Z bryłą Spota btn3 spadał z 38/40 na 21/40 — dolne gniazda (z = 0.538)
leżą 8–9 cm **poniżej górnej krawędzi platformy** (0.622), więc dojazd wymagał nurkowania
tuż nad listwą kamery.

#### Dlaczego kara nie wystarczyła, a geometria tak

Dwa etapy dokręcania `spot_collision_cost` (0.13 → 5.0, czyli zrównanie z karą za tablicę):

| model | sukcesy | kolizje | kontakt ze Spotem |
|---|---|---|---|
| 28.02M (przed) | 50 % | 89.5 | 446.5 — 39/40 ep. |
| etap 1, +2M (kara 0.13) | 65 % | 50.1 | 151.7 — 38/40 ep. |
| etap 1, +4M | 55 % | 15.0 | 260.1 — 39/40 ep. |
| etap 1b, 38.92M (kara 5.0) | 50 % | 42.1 | 75.5 — 15/40 ep. |

Kara obniżyła kontakt 5.9x, ale kosztem skuteczności, a gładkość pogarszała się przez całą
kampanię (1.247 → 1.68). **Odsunięcie Spota o 24 cm dało kontakt 0.0 i kolizje 0.2 od razu** —
to, czego kara nie potrafiła przez 9M kroków.

Pomiar dostępu wg odległości postoju (manipulowalność `sqrt(det(J Jᵀ))` w pozie wciskania,
najgorszy przycisk; zasięg Gen3 6DOF ~0.90 m):

| `base_x_offset` | dystans bazy | manipulowalność | zapas limitów | kąt btn0 |
|---|---|---|---|---|
| −0.10 (dotychczas) | 0.523 m | — | — | 64.1° (w dół) |
| −0.18 | 0.603 m | 0.0234 | 0.050 rad | — |
| −0.26 | 0.683 m | 0.0357 | 0.192 rad | 21.1° |
| **−0.34** | 0.763 m | **0.0502** | **0.389 rad** | **18.0°** |

**Dostęp ROŚNIE z odległością.** Z bliska ramię musi się składać i pracuje blisko osobliwości.
Wcześniejsze przypuszczenie, że 87 % zasięgu musi być złe, zostało obalone pomiarem.

#### Poza startowa: stabilność jako twarde kryterium

Pozy w pełni poziome (align ≈ 0, 5/5 w kadrze) **istnieją, ale OSC ich nie utrzymuje** — dryf
0.35–2.69 rad w 30 krokach zerowej akcji, wszystkie w gałęzi z `j1 ≈ −3.04` (podstawa obrócona
o 180°). Kryterium stabilności dodane do wyszukiwania pozy; bez niego bieg startowałby od
upadku ramienia.

**Asymetria z przechyłu podstawy.** Pierwsza wybrana poza miała `j1 = −0.4` — na granicy
narzuconej optymalizatorowi. Skutek po 2M kroków: btn0 13/40, btn1 15/40, btn2 14/40,
btn3 8/40, **btn4 0/40**, przy czym btn3 i btn4 leżą lustrzanie. Sukces wymaga kompletu, więc
jedno gniazdo zerowało całą skuteczność mimo czterech wciśnięć w 6/40 epizodów.
Po ustawieniu `j1 = 0` (asymetria kątów 0.01°) **btn4 wrócił do 39/40 po 2M kroków**.

Kryterium kadru zluzowane świadomie: jeden znacznik ArUco daje pozę 6D, a układ gniazd
omniboarda jest znany, więc jedna detekcja tablicy wystarcza do wyliczenia wszystkich pięciu
(tak działa `detect_dex_board.py`). Nie trzeba 5/5 w kadrze.

#### Wynik

`init_qpos: [0.0, 1.4692, -2.2410, 3.1403, -2.0200, 3.1416]`, `base_x_offset: -0.34`.
Zweryfikowane przy pełnym szumie: align 8.4° (było 89.9), dryf 0.0171 rad, kontakt przy
starcie 0/4, 3/5 przycisków w kadrze, dystans do celu 0.165 m.

**MODEL: `logs/board_6dof/spot_e2b/checkpoints/ppo_board_50223552_steps.zip`** — n=100,
pełna scena sprzętowa (korpus + kamera + limity wg instrukcji + E-stop 20 N/6 mm, h = 2000):

| | +8M (50.22M) | +4M (46.22M) |
|---|---|---|
| sukcesy | **100/100** [96.3–100 %] | 99/100 |
| czas sukcesu | **7.4 s** | 13.0 s |
| epizody z kolizją | 7/100 | 31/100 |
| kroki kolizji/ep | **0.2** | 0.9 |
| kontakt ze Spotem | 2/100 ep., 0.0 kroku | 0/100 ep., 0.0 kroku |
| wciśnięcia per przycisk | 100/100 każdy | 99–100/100 |
| zacięcia | 0 | 0 |

**ZASTRZEŻENIE: to INNA scena niż 92/100 z 6.40** (inny montaż, inna poza). Tych liczb nie
wolno zestawiać jako postępu polityki. Właściwe porównanie to **20/40 → 100/100** tej samej
polityki w scenie z korpusem Spota. Zysk pochodzi w dużej mierze z geometrii, nie z uczenia,
a zadanie stało się naraz łatwiejsze i bardziej realistyczne.

#### Zmiany w narzędziach i dwie usterki tej samej klasy

`ButtonBoardEnv`: `spot_body`, `spot_front_cam`, `spot_collision_cost`, `init_qpos`.
`compare_models`/`watch_board`: `--spot-body`, `--spot-front-cam`, `--base-x-offset`,
`--init-qpos`, `--action-ema`.

**Geomy bez atrybutu `group` trafiają do grupy 0 (kolizyjnej), której renderer robosuite NIE
RYSUJE.** Bryła Spota działała fizycznie, ale była niewidoczna na zrzutach — a tak samo
**fizyczna ściana za tablicą od 2026-08-05**. Obie naprawione (`group="1"`); czysto wizualne.

`compare_models` **w ogóle nie miał `base_x_offset`** — każda ocena szła z domyślnym −0.10.
Bez poprawki model uczony na −0.34 byłby mierzony w innej scenie. To ta sama klasa błędu co
6.22/6.24: parametr istnieje w środowisku, ale narzędzie go nie przekazuje.

#### Filtr akcji: bang-bang jest nośny (zamknięte)

`--action-ema` w `compare_models`, model 28.02M, n=40, obwiednia sprzętowa:

| α | sukcesy | czas | kolizje kroki/ep | `‖Δa‖` |
|---|---|---|---|---|
| bez filtru | 35/40 (88 %) | 24.8 s | 2.0 | 1.344 |
| 0.5 | 31/40 (78 %) | 40.9 s | 12.9 | 0.609 |
| 0.3 | 18/40 (45 %) | 52.4 s | **111.4** | 0.340 |
| 0.2 | 8/40 (20 %) | 64.7 s | 95.0 | 0.247 |

**Gładkości nie da się dołożyć po treningu.** Przy ‖Δa‖ 0.34 kolizyjność rośnie 56x — polityka
hamuje przed tablicą właśnie przeskokiem komendy. Etap gładkości (`action_rate_cost` w górę)
NIE został uruchomiony; gładkość modelu to nadal 1.317.

#### Otwarte

`j5` siedzi na granicy −2.02 (limit −2.10) narzuconej optymalizatorowi — ten sam rodzaj
ograniczenia, który przy `j1` dał asymetrię. Zwolnić przy następnej iteracji.
Trening zatrzymany na 52.23M z 54.22M (plateau nagrody 1.05 przez 10 punktów + ryzyko OOM
przy dwóch ocenach n=100 obok treningu 8-env).

### 6.44. Twarde limity przyspieszeń Gen3 — najtwardsze ograniczenie transferu (2026-10-05/06)

#### Źródło, zweryfikowane u źródła

Instrukcja Gen3 R07, s. 99–100, **sekcja Gen3 6 DoF** (tabele 45–50):

| tabela | limit | dotyczy |
|---|---|---|
| 48 — **twarde** | j1–3 **5.2 rad/s²** (297.94 °/s²), j4–6 10.0 | **zawsze** |
| 49 | j1–3 **1.0 rad/s²**, j4–6 10.0 | **tylko** angular joystick i joint trajectory |

Tabela trybów (s. 100): **Cartesian joystick, czyli nasz tor twist, ma nakładane wyłącznie limity
pozycji i prędkości — przyspieszeń NIE.** Zachowanie przy limicie: „joint acceleration will max out
at acceleration limit" — robot **przycina, nie faultuje**; skutkiem jest opóźnienie wobec zadanej
trajektorii, czyli problem wierności, nie bezpieczeństwa.

**⚠ Mierząc zgodność używać 5.2/10.0, NIE 1.0/10.0.** Pomiar przeciwko 1.0 zawyża naruszenia:
dla tego samego modelu 94.9 % wobec 72.3 %.

#### Dwie usterki pomiarowe znalezione po drodze

**Kolejność w haku limitów.** Clip przyspieszeń był **pierwszy**, a kapy twist i limit prędkości
zmieniały prędkość **po nim** — i potrafiły zmienić ją o więcej, niż przyspieszenie dopuszcza.
Zmierzone: j1 **33.9 rad/s²** przy limicie 5.2, czyli sześciokrotnie. Clip przeniesiony **na koniec**
(bezpiecznie także dla pozostałych limitów: `v_prev` i `v` są oba w obwiedni, a punkt pomiędzy nimi
też). Po poprawce **0.00 %** przekroczeń we wszystkich konfiguracjach, maksima dokładnie 5.2/10.0,
zweryfikowane także na 200 krokach **losowych** akcji.

**Licznik naruszeń bez tolerancji.** Porównanie `> 5.2` na wartościach **równych** 5.2 liczyło
nasycenia jako naruszenia (59.8 % przy idealnie działającym limicie). Dodana tolerancja 0.1 %.

#### Koszt limitu i co dał trening (n=40, pełna obwiednia, te same ziarna)

| | sukcesy | czas | kolizje kroki/ep (mediana) |
|---|---|---|---|
| **bez limitu** (58.12M, n=100) | 100/100 | 5.5 s | 0.4 |
| z limitem, **bez przetrenowania** | 38/40 (95 %) | 25.0 s | 67.2 |
| + 1.5M treningu | 39/40 | 31.9 s | 52.9 |
| + 3M | 33/40 | 27.8 s | 36.0 |
| + 6.8M | 37/40 | 26.4 s | 32.3 |
| **+ 8M (koniec etapu 4)** | **39/40 (98 %)** | **18.8 s** | **18.7 (12)** |

Pary, model przed i po treningu, oba z limitem: kolizje **30:10, p = 0.0022**, mediana 38 → 16.
Czas i skuteczność bez zmian. **Trening działa**, ale poziom docelowy (< 5) pozostaje odległy.

**⚠ SPROSTOWANIE do 6.43.** Wynik **100/100 w 5.5 s opierał się na przyspieszeniach do 15–27 rad/s²**
(p90–p99), czyli na ruchach, których prawdziwy Gen3 **nie wykona** — tabela 48 to granica możliwości
aktuatorów, nie nastawa. Uczciwa liczba na sprzęt to **39/40 przy 18.8 s i 18.7 kroku kolizji**.

#### Momenty — sprawdzone, czyste

Tabela 50 (39 N·m dla j1–3, 9 N·m dla j4–6): **0 % przekroczeń** w obu modelach, bo model robota
w robosuite ma te limity wpisane i aktuatory się na nich nasycają. Ale model uczony z limitem
przyspieszeń pracuje **znacznie bliżej ściany**: p99 na barku 26.3 i 31.1 N·m wobec 4.7 i 20.8 bez
limitu, maksima dobijają do 39.0. Na sprzęcie oznacza to brak zapasu na tarcie, luzy i różnice masy.

### 6.45. Kara za zbyt szybki dojazd — WYNIK NEGATYWNY (2026-10-06)

**Hipoteza.** Polityka hamowała przed tablicą gwałtownym przeskokiem komendy; limit przyspieszeń
ten hamulec obcina. Istniejące człony nie adresują tego: `collision_cost` i `contact_speed_cost`
odpalają **po** kontakcie, `action_rate_cost` karze szarpanie **wszędzie**. Dodany człon karze
składową prędkości **w stronę celu** ponad `v_dop = dystans / tau` — „miej tyle prędkości, żeby
zdążyć się zatrzymać". Cofanie i ruch boczny bez kary (żeby nie dławić obrotu nadgarstka).
Geometria **prawdziwa** (`site_xpos`), nie obserwacja z biasem percepcji.

**Kalibracja z pomiaru, nie na oko:** przy koszcie 1.0 kara wynosiłaby 0.005 nagrody (nic).
tau 0.20 → 5.3 % kroków z nadmiarem, 0.30 → 11.1 %, 0.45 → 19.1 %; mediana nadmiaru ~0.11 m/s.
Wybrane tau 0.30 i koszt 50 → **16 % nagrody epizodu**, zweryfikowane (+0.9615 → +0.8019).

**Wynik: brak efektu.** 8M kroków, n=40, pary wobec końca etapu 4:

| | kolizje | misuse | czas | sukcesy |
|---|---|---|---|---|
| e5 +4M | 20:20, p=1 | 7:6, p=1 | 20:20, p=1 | 3:1, p=0.63 |
| e5 +8M | 21:19, p=0.88 | 7:3, p=0.34 | 21:19, p=0.88 | 2:1, p=1 |

Żadna miara istotna. **Człon do wycofania** (`approach_speed_cost` zostaje w env, domyślnie 0.0).

#### Lekcja metodologiczna: średnia kontra mediana

Kolizyjność ma **ciężki ogon** — średnia jest zdominowana przez pojedyncze złe epizody. Średnie
w tej kampanii skakały 18.7 → 12.8 → 20.9, a mediany szły gładko 12 → 10 → 9. Porównywanie
checkpointów po średnich dało **dwa błędne wnioski**: „krzywa się wypłaszczyła" przy +6.8M etapu 4
(a ostatnie 1.2M zdjęło −13.6) oraz „kara nie działa" przy +2M etapu 3 (a bieg dowiózł poprawę).
**Reguła: dla miar o ciężkim ogonie porównywać medianę i test na parach, nigdy samą średnią.**

#### Polityka NIE zinternalizowała obwiedni — nauczyła się na niej polegać

Test: ten sam model **bez** ogranicznika. Jeśli trzyma się poniżej 5.2 sam z siebie — nauczył się
obwiedni; jeśli nadal przekracza — polegał na ograniczniku.

| model | bez ogranicznika | z ogranicznikiem | mediana j1–j3 (bez) |
|---|---|---|---|
| przed etapem 4 (58.12M) | **62.0 %** kroków ponad 5.2 | 0.0 % | 2.28 / 2.16 / 3.37 |
| **po etapie 5 (74.12M)** | **74.8 %** | 0.0 % | **3.46 / 3.20 / 4.26** |

**Po 16M kroków treningu WEWNĄTRZ limitu polityka żąda przyspieszeń ponad limit CZĘŚCIEJ niż
przedtem** (74.8 % wobec 62.0 %), a mediany wzrosły o połowę. Ogranicznik stał się częścią obiektu
sterowania: polityka komenderuje mocniej, bo i tak zostanie przycięta.

**Konsekwencja dla sprzętu.** Ramię nie przekroczy limitów, bo nie może — w symulacji przycina hak,
na sprzęcie firmware („acceleration will max out at acceleration limit"). Wynik 38/40 **pozostaje
ważny**, ale z zerowym zapasem: polityka pracuje na nasyceniu przez trzy czwarte kroków i jest
dostrojona do **naszej konkretnej semantyki przycinania** (clip prędkości ku `v_prev` w każdym
podkroku + korekta pozycji). Firmware Kinovy ogranicza po swojemu, prawdopodobnie na poziomie
momentów i z własnym filtrowaniem — każda różnica zmieni zrealizowany ruch, a polityka nie ma
marginesu, żeby to wchłonąć.

**Wniosek ogólny: trenowanie wewnątrz twardej obwiedni nauczyło politykę EKSPLOATOWAĆ nasycenie,
a nie go unikać.** Obie kary, które miały temu zapobiec, zawiodły lub zadziałały słabo:
`action_rate_cost` (6.43) dał −23 % ‖Δa‖, `approach_speed_cost` (6.45) nie dał nic.
Do sprawdzenia: randomizacja semantyki/wartości ogranicznika w treningu, tak jak randomizuje się
geometrię — żeby polityka nie mogła dostroić się do jednej konkretnej implementacji.

#### Nagrania

`docs/video/model_e5_successes.mp4` (ziarna 1234/1248/1257, 222/178/109 kroków, 25.5 s) oraz
`docs/video/model_e5_typical.mp4` (ziarno 1240, 320 kroków, **9 kroków kolizji — mediana**).
Oba w pełnej obwiedni (`--acc-limits`). Liczby kroków zgodne co do jednego z CSV ewaluacji.
**`watch_board` nie miał `--acc-limits`** — bez tej poprawki nagrania pokazywałyby ruchy,
których robot nie wykona (ta sama klasa błędu co brakujący `base_x_offset`, 6.42).

#### Stan na koniec kampanii

**Model: `logs/board_6dof/spot_e5/checkpoints/ppo_board_74123552_steps.zip`** — n=40, pełna
obwiednia sprzętowa (korpus Spota + kamera + limity prędkości **i przyspieszeń** + E-stop, h=2000):
**38/40 (95 %), 17.5 s, kolizje 20.9 kroku/ep (mediana 9), misuse 0.2, ‖Δa‖ 0.998, 0 zacięć.**
Alternatywa: koniec etapu 4 (66.12M) — 39/40, 18.8 s, kolizje 18.7, ale misuse 2.9. Różnice
nieistotne; wybrany e5 ze względu na **misuse 0.2 wobec 2.9**, czyli tryb grożący kamerze nadgarstkowej.

### 6.46. Kara za żądanie ponad limit i randomizacja obwiedni (2026-10-06/07)

**Punkt wyjścia (6.45).** Polityka nauczyła się *eksploatować* nasycenie ogranicznika:
po 16M kroków treningu wewnątrz obwiedni żądała przyspieszeń ponad limit w **74.8 %** kroków,
czyli częściej niż przed treningiem w obwiedni (62.0 %). Model e5: 38/40, 17.5 s,
kolizje 20.9 kroku/ep (mediana 9).

Sprawdzone dwa pomysły, każdy osobno i oba razem:

* **Wariant A — kara za żądanie.** Istniejące kary widziały tylko ruch **zrealizowany** (już
  przycięty), więc nadmiar żądania był dla nich niewidoczny. Nowy człon czyta `_acc_demand`,
  czyli wartość **przed** przycięciem — jedyne miejsce w pętli, gdzie ona istnieje
  (`envs/button_board.py`, hak limitów). Dwa składniki: `acc_demand_cost` karze nadmiar,
  `acc_margin_bonus` nagradza zapas — żeby gradient istniał także **tam, gdzie polityka jest
  już zgodna**, a nie tylko na pograniczu.
* **Wariant B — randomizacja obwiedni** (`joint_acc_limits_noise: [0.6, 1.4]`): limit losowany
  per epizod, żeby polityka nie mogła dostroić się do jednej konkretnej wartości i semantyki
  przycinania (wniosek z 6.45 o zerowym marginesie na różnicę wobec firmware).

**Kalibracja A z pomiaru.** Pierwsza wersja — kwadratowa i nieograniczona — dawała
**−274 nagrody na epizod** (274× nagroda zadania). Przyczyna: `_acc_demand` to maksimum po
podkrokach, a impulsy kontaktu z przyciskiem dają chwilowe żądania rzędu dziesiątek `g`.
Wersja finalna: liniowa i **ograniczona do 3× limitu**,
`nad = clip((żądanie − lim)/lim, 0, 3)`, `zapas = max(lim − żądanie, 0)/lim`.
Koszt 0.1 → ok. 0.27 nagrody epizodu, premia 0.2 → ok. 0.12. Premia **celowo mniejsza** od kary:
jest naliczana za krok, więc przy jej przewadze polityka opłacałoby się przedłużać epizody.

**Wyniki** (n=40, pełna obwiednia sprzętowa, h=2000, `--acc-limits`):

| bieg | sukcesy | czas | kolizje śr. (mediana) | misuse | ‖Δa‖ | żądania ponad limit |
|---|---|---|---|---|---|---|
| e5 — punkt wyjścia (74.12M) | 38/40 (95 %) | 17.5 s | 20.9 (9) | 0.2 | 0.998 | 74.8 % |
| **A — e6a (78.12M)** | **39/40 (98 %)** | **15.2 s** | **8.6 (4)** | 0.6 | 1.073 | **70.8 %** |
| A+B — e6ab (86.12M) | 40/40 (100 %) | 14.2 s | 5.2 | 0.1 | 1.039 | **78.1 %** |

Wariant B **sam** nie ma oceny: bieg zatrzymany na 12 % (`spot_e6b/ppo_board_74623552_steps.zip`)
decyzją o nieblokowaniu laptopa na kolejne godziny.

**Testy na parach.** Kolizyjność e6a wobec e5: **p = 0.047** — poprawa istotna, i to jedyna
istotna zmiana w całej kampanii po etapie 3. **⚠ Jej przypisanie karze zostało podważone
w 6.48:** kara liczy tętnienie kontrolera, nie zachowanie polityki, więc poprawa pochodzi albo
z samych 4M dodatkowych kroków, albo z działania tego członu jako niekierunkowego regularyzatora.
Nie wiadomo, i bieg kontrolny (te same 4M bez kary) nie został wykonany. Natomiast e6ab wobec e6a: **p = 0.75** —
dodanie randomizacji nie dało nic ponad samą karę, mimo ładniejszych liczb surowych
(40/40, kolizje 5.2). Lekcja z 6.45 o medianie obowiązuje: kolizyjność ma ciężki ogon.

**Kryterium nie zostało spełnione.** Zapisane przed biegami: spadek odsetka żądań ponad limit.
Faktycznie 74.8 → 70.8 → **78.1 %**, czyli A obniżył marginalnie, a A+B podniósł powyżej punktu
wyjścia. Wartość kampanii leży więc w kolizyjności (20.9 → 8.6), nie w tym, co było jej celem.
Dlaczego kara nie ruszyła tej metryki — patrz **6.47**, gdzie samo postawienie problemu okazało
się błędne.

#### Ogranicznik tempa komendy (`action_rate_limit`) — brak taniego obszaru

Skoro kara nie wymusza gładkości, sprawdzony ogranicznik **twardy**: przycięcie przyrostu
komendy między krokami, nałożone na gotowy model e6ab bez douczania (n=8, pełna obwiednia):

| limit | sukcesy | kolizje kroku/ep | ‖Δa‖ |
|---|---|---|---|
| brak | 8/8 | 3.1 | 1.037 |
| 0.50 | 8/8 | 7.9 | 1.043 |
| 0.25 | 7/8 | 19.2 | 0.988 |
| 0.10 | 6/8 | 62.9 | 0.719 |

Przy 0.50 **‖Δa‖ się nie zmienia** — limit jest per składowa, a norma jest zdominowana przez
sumę po sześciu osiach, więc taki limit jeszcze nie wiąże. Od 0.25 wiąże i natychmiast psuje:
kolizje rosną 6× i 20×, sukcesy spadają. **Nie ma obszaru, w którym ogranicznik dokłada
gładkość tanio.**

#### Filtr EMA po treningu — gładkości nie da się dołożyć po fakcie

Ten sam wniosek drugą metodą, na modelu 28.02M z 6.40 (`--action-ema`, n=40, obwiednia sprzętowa):

| α | sukcesy | kolizje kroku/ep | ‖Δa‖ | czas sukcesu |
|---|---|---|---|---|
| brak | 35/40 (88 %) | 2.0 | 1.344 | 24.8 s |
| 0.5 | 31/40 (78 %) | 12.9 | 0.609 | 40.9 s |
| 0.3 | 18/40 (45 %) | 111.4 | 0.340 | 52.4 s |
| 0.2 | 8/40 (20 %) | 95.0 | 0.247 | 64.7 s |

Filtr obniża ‖Δa‖ dokładnie tak, jak obiecuje — i równie dokładnie niszczy zadanie, bo polityka
jest **sprzężeniem zwrotnym**: wygładzona komenda nie dojeżdża tam, gdzie polityka ją wysłała,
a kolejna decyzja zapada już na podstawie rozjechanego stanu. **Gładkość musi wejść do treningu
(jak `action_rate_cost` w 6.43), nie do toru wykonawczego.** To ta sama klasa błędu co
„nałożymy limity dopiero na sprzęcie" z 6.31.

### 6.47. Sprostowanie: „żądanie ponad limit" nie było patologią. Sygnał nasycenia w obserwacji (2026-10-07)

**Trzy etapy ścigały nie-problem.** Metryka „odsetek kroków z żądaniem przyspieszenia ponad
limit" (62 % → 74.8 % → 70.8 % → 78.1 %) była w 6.44–6.46 traktowana jako patologia transferu.
To był **błąd w postawieniu problemu**, wskazany przez użytkownika:

> skoro ogranicznik jest w pętli, żądanie ponad limit **nic nie daje i nic nie kosztuje**.

Ruch po przycięciu jest **identyczny** niezależnie od tego, o ile polityka poprosiła powyżej
limitu. Ten wymiar wyjścia nie wpływa więc na nic, co polityka obserwuje lub za co dostaje
nagrodę — gradient jest w nim **dokładnie zerowy**, a wartość **dryfuje**. Wzrost 62 → 78 % nie
jest „nauczeniem się eksploatacji nasycenia" (jak zapisano w 6.45), tylko błądzeniem losowym po
kierunku, który nie ma zwrotu. I dlatego żadna kara go nie ruszyła: polityka nie „odmawiała"
zgodności — **nie miała czego optymalizować**. Zdanie z 6.45 o „polityce komenderującej mocniej,
bo i tak zostanie przycięta" jest nieuprawnioną interpretacją tej samej liczby.

**Ale wniosek jest odwrotny do porzucenia tematu.** Właśnie dlatego, że żądanie ponad limit nic
nie daje, **zgodność jest darmowa**: polityka komenderująca na limicie dostaje ten sam ruch co
komenderująca 3× powyżej, więc nie traci ani skuteczności, ani czasu. W odróżnieniu od gładkości
(6.43, cena: −23 % ‖Δa‖ za czas) i od samych limitów przyspieszeń (6.44, cena: 5.5 s → 17.5 s)
**tu nie ma kompromisu.** A zysk jest realny i nie jest kosmetyczny: jeśli polityka trzyma się
wewnątrz obwiedni, to **przestaje mieć znaczenie, jak firmware Kinovy przycina**, bo przycinanie
nigdy się nie włącza. To usuwa całą klasę ryzyka transferu zidentyfikowaną w 6.45 („zerowy
margines na różnicę semantyki przycinania"), a nie tylko ją mierzy.

**Czego brakowało: polityka nie widzi, że została przycięta.** W obserwacji ma prędkości stawów,
ale nie ma żadnego sygnału „twoja komenda nie przeszła". Kara z 6.46 wymagała od niej powiązania
własnego wyjścia z nagrodą przez samą korelację, bez przesłanki w wejściu. Stąd nowy sensor:

```python
@sensor(modality="object")
def joint_acc_saturation(obs_cache):   # 6 wymiarów
    nad = np.clip((self._acc_demand - lim) / lim, 0.0, 1.0)
```

0.0 = polityka mieści się w obwiedni; 1.0 = żądanie dwukrotnie ponad limit. Zerowy, gdy limit
przyspieszeń wyłączony — wtedy nie ma przycinania.

**Zmiana wymiaru obserwacji 120 → 132** (sensor wchodzi raz samodzielnie i raz w agregacie
`object-state`). Modele sprzed 2026-10-07 mają wejście 120 i **nie wczytają się**, dlatego
`obs_acc_saturation` jest **domyślnie wyłączone** — cała historia ewaluacji pozostaje wykonywalna.
To ta sama pułapka co modele 7DOF/6DOF (obs 128 vs 120).

**Wznowienie przez przeszczep wag.** Model e6a (obs 120) nie wczyta się do sieci o 132 wejściach,
więc zbudowany został `spot_e6a/ppo_board_78123552_obs132.zip`: te same wagi, kolumny pierwszej
warstwy odpowiadające nowym wejściom (47:53 i 113:119) **wyzerowane**. Polityka startuje
zachowaniem identycznym — zweryfikowane na losowych obserwacjach, **max |różnica akcji| = 3.0·10⁻⁷**.
Zmienną niezależną jest więc wyłącznie obecność sygnału; kary zostają na wartościach z wariantu A
(0.1 / 0.2), bez randomizacji (B pogorszył metrykę: 70.8 → 78.1 %).

**Kryterium, zapisane przed biegiem.** Spadek żądań ponad limit **przy zachowanej skuteczności** —
bo zgodność jest darmowa, więc utrata skuteczności znaczyłaby, że żądanie ponad limit **jednak coś
polityce daje**, czyli nasz ogranicznik nie jest neutralny. To byłoby odkrycie ważniejsze od samego
wyniku. Jeśli żądania nie drgną mimo sygnału w obserwacji, następnym krokiem jest **podkręcenie
kary wielokrotnie** — przy braku kompromisu nie ma czym ryzykować, a ostrożna kalibracja do 16 %
nagrody (6.45, 6.46) była nieuzasadniona i gubiła sygnał w szumie.

**Protokół pomiaru poprawiony.** Skrypt `zadanie_acc.py` mierzył żądanie przy ograniczniku
**wyłączonym** (żądanie = zrealizowany przyrost prędkości). Dla etapu 7 to nie przechodzi: przy
wyłączonym limicie sensor nasycenia jest stale zerowy, więc polityka dostawałaby wejście, którego
nie widziała w treningu. Nowy `zadanie_acc_on.py` mierzy przy **włączonym** ograniczniku, czytając
`_acc_demand` wprost — czyli dokładnie tę liczbę, którą karze `acc_demand_cost` i którą widzi
sensor. Protokół pasuje do warunków wdrożenia i jest ten sam dla obu modeli, ale **liczb z obu
skryptów nie wolno zestawiać** (74.8 % / 70.8 % / 78.1 % pochodzą ze starego protokołu).

#### Wynik: NEGATYWNY, bieg zatrzymany na 6.8M z 8M

Bieg (`ppo_board_6dof_spot_e7.yaml`, katalog `logs/board_6dof/spot_e7`) przebiegał stabilnie
(`train/std` 0.586 bez eksplozji, `approx_kl` 0.019–0.026, `explained_variance` 0.5–0.8),
ale karana wielkość nie drgnęła. Pomiar nowym protokołem (ogranicznik włączony, statystyka
**per epizod**, n = 8 ziaren):

| model | mediana żądania j1–j3 | `nad` (dokładnie to, co karze kara) | kroki na sufcie 3.0 |
|---|---|---|---|
| e5 — **bez kary** | 8.59 / 11.00 / 17.66 | **1.405** | 5.2 % |
| e6a | 7.18 / 13.99 / 19.57 | 1.720 | 16.3 % |
| e6ab | 9.92 / 14.22 / 18.54 | 1.528 | 7.6 % |
| e7 @1M | 10.31 / 13.43 / 20.17 | 1.617 | 10.4 % |
| e7 @3.2M | 8.64 / 11.16 / 15.54 | 1.398 | 6.4 % |
| e7 @6.5M | 6.50 / 12.09 / 18.93 | 1.503 | 7.4 % |

Model **bez kary** (e5) ma `nad` najniższe z całej stawki. Sygnał w obserwacji nie zmienił nic
po 6.5M kroków. **Przyczynę — i to, że cały pomiar był wadliwy — wyjaśnia 6.48.**

#### Dwie własne pomyłki pomiarowe po drodze, obie warte zapisania

**(1) Mediana po wspólnej puli kroków.** Pierwszy pomiar dał e6a 21.57/26.93/47.61 wobec
e7 5.94/11.84/18.54 i wyglądał na potwierdzenie hipotezy (spadek 3.6× przy zachowanej
skuteczności). Był artefaktem: oba te modele mają 7/8, czyli jeden epizod zacięty na 2000
krokach, co stanowi **ponad połowę wspólnej puli** — medianę wyznaczał więc ten jeden epizod
szarpania, nie polityka. Rozrzut median epizodowych j3 dla e6a: **13.9–112.9**, dla pozostałych
modeli 10–27. Po przejściu na statystykę per epizod wszystkie biegi wpadły w jedno pasmo.
To ta sama klasa błędu co „średnia zamiast mediany" z 6.45, tylko o poziom głębiej: tam ciężki
ogon był po epizodach, tu po krokach w obrębie puli. **Reguła: agregować najpierw w obrębie
epizodu, potem po epizodach — nigdy jedną medianą po wszystkim.**

**(2) „Kara siedziała na swoim sufcie".** Drugie wyjaśnienie, równie szybko postawione i równie
błędne: przy żądaniu 21 wobec limitu 5.2 `nad = clip((żąd−lim)/lim, 0, 3)` miało być stałą 3.0,
czyli znów zerowym gradientem. Pomiar: sufit wiąże w **5–16 %** kroków, nie w 100 %. Kara miała
gradient; nie działała z innego powodu (6.48).

### 6.48. Skala czasu, w której mierzymy przyspieszenie — i czego to NIE tłumaczy (2026-10-07)

**Obserwacja wyjściowa.** Przy `a = 0`, czyli komendzie „stój", ramię faktycznie stoi
(`|qvel|` mediana 0.02–0.09 rad/s, p99 ≤ 0.49), a mimo to `_acc_demand` raportuje:

| | j1 | j2 | j3 | j4 | j5 | j6 |
|---|---|---|---|---|---|---|
| **podkrok 2 ms** (`_acc_demand`: kara 6.46 i sensor 6.47) | 0.00 | 12.62 | 40.49 | 3.27 | **235.64** | 53.85 |
| **krok sterowania 50 ms** (`zadanie_acc.py`, 6.45) | 0.00 | 0.22 | 0.68 | 0.05 | **3.57** | 0.86 |

Różnica ~60×. `_acc_demand` nie mierzy „ile polityka żąda", tylko **ile fizyka zrobiłaby
w ciągu 2 ms przy momentach z OSC** — a to dla stawów o znikomej bezwładności jest ogromne
(j5 ma `armature 0`, więc resztkowy błąd kompensacji grawitacji daje setki rad/s²).
Dlatego `a = 0` dawało `nad` **1.797**, czyli **więcej niż każdy wytrenowany model**
(e5 1.405, e6a 1.720, e7 1.40–1.62). **Kara z wariantu A i sensor z etapu 7 karmią się
tętnieniem kontrolera, nie zachowaniem polityki** — stąd oba wyniki negatywne, i to
z przyczyny, która nie dałaby się naprawić podkręceniem kary.

#### Hipoteza o artefakcie kosztu limitu — OBALONA własnym testem

Postawiłem dalej idącą tezę: jeśli budżet 5.2 rad/s² jest przycinany co 2 ms, to zjada go
tętnienie, a na ruch makroskopowy zostaje resztka — czyli spowolnienie 5.5 s → 17.5 s z 6.44
byłoby artefaktem implementacji, a nie ceną ograniczenia sprzętowego. Test: ogranicznik
przepisany tak, by referencją było **własne poprzednie polecenie** (`joint_acc_limit_ref="cmd"`),
odporne na tętnienie. Model e3 (100/100 w 5.5 s, uczony bez limitu), te same ziarna, n = 8:

| obwiednia | sukcesy | czas | kroków 50 ms ponad limit | przysp. 50 ms mediana | p99 |
|---|---|---|---|---|---|
| brak | 8/8 | **5.4 s** | 63.2 % | 2.54/2.22/3.47/3.78/4.06/1.87 | ~20 |
| `qvel` (6.44) | 8/8 | **33.1 s** | 0.0 % | 1.78/3.00/3.70/4.04/3.35/3.19 | 5.20/5.20/5.20/10.0/10.0/10.0 |
| `cmd` (nowy) | 8/8 | **33.1 s** | 0.0 % | identycznie | identycznie |

**Wyniki identyczne co do cyfry**, bo w haku `v_prev` czytane jest **przed** `fn()`, czyli jest
to dokładnie nasza poprzednia komenda — ogranicznik był referowany do komendy od początku,
a mój wariant jest no-opem. Pozostaje w env jako udokumentowana opcja (domyślnie `"qvel"`).

**Wniosek: koszt limitu 5.2 rad/s² jest prawdziwy.** Dowód niezależny od implementacji:
p99 zrealizowanych przyspieszeń w skali 50 ms siedzi **dokładnie na limicie** (5.20/5.20/5.20/
10.0/10.0/10.0), a 0.0 % kroków go przekracza — budżet idzie w realny ruch, nie w szum.
Odwrotnie niż bez limitu, gdzie mediany makroskopowe (2.2–4.1) **mieszczą się** w 5.2,
a narusza dopiero ogon (p99 ≈ 20, 63 % kroków z co najmniej jednym stawem ponad).
Obraz „model przekracza limit w 81–88 % kroków" (6.31, 6.44) pochodził ze skali podkroku
i jest tą samą pomyłką co kara: **typowy ruch e3 mieści się w obwiedni, łamią ją szczyty.**

#### Czy ktoś miał ten problem — przegląd literatury

Szukane: (a) mierzenie przyspieszenia różnicą skończoną prędkości symulatora, (b) kara za
komendę, która i tak zostaje przycięta, (c) koszt twardych limitów prędkości/przyspieszeń
w RL dla manipulatorów.

1. **Dokumentacja MuJoCo, „Numerical integration"** — wprost o pomiarze:
   *„mjData.qacc holds the velocity difference (v+ − v)/h rather than the continuous-time
   acceleration"*, *„the same state yields a different qacc under a different timestep; as
   h → 0 it converges to the continuous acceleration"*, a dla jednokrokowych integratorów
   (Euler — **nasz**, bo `base.xml` nie ustawia `integrator`): *„finite-differenced accelerations
   (v_{t+h} − v_t)/h will not correspond to the continuous-time acceleration mjData.qacc"*.
   Czyli wielkość liczona tak, jak liczy ją nasz hak, **zależy od kroku całkowania** i nie jest
   przyspieszeniem fizycznym. To jest nasz błąd pomiarowy, nazwany w dokumentacji silnika.
   <https://mujoco.readthedocs.io/en/stable/computation/index.html> ·
   `armature` jako regularyzator bezwładności: <https://mujoco.readthedocs.io/en/stable/XMLreference.html>
2. **Fujita, Maeda, „Clipped Action Policy Gradient", ICML 2018** — dokładnie problem z 6.47:
   *„when policy gradient methods are applied to such tasks, out-of-bound actions need to be
   clipped before execution, while policies are usually optimized as if the actions are not
   clipped"*; agent *„receives the same reward for any sampled action that falls outside the
   bounds"*. To jest — w literaturze i od 2018 r. — ta sama obserwacja, którą dostałem jako
   korektę: komenda ponad limit nic nie daje i nic nie kosztuje, więc gradient jest zerowy.
   Praca podaje też wprost nasz wariant A jako znane obejście (*„penalize the norm of actions
   to prevent the policy from going too far out of the bounds"*) oraz własne rozwiązanie:
   estymator gradientu **świadomy przycinania** (nieobciążony, mniejsza wariancja).
   <https://arxiv.org/abs/1802.07564>
3. **robosuite — `LinearInterpolator` z `ramp_ratio`** (`robosuite/utils/traj_utils.py:25`,
   podłączany w `controllers/parts/arm/osc.py` jako `interpolator_pos`/`interpolator_ori`):
   `total_steps = ceil(ramp_ratio * controller_freq / policy_freq)`, domyślnie 0.2. To **własny
   mechanizm frameworka** do tego, czego próbujemy: rozciągnięcia celu OSC na krok sterowania,
   czyli ograniczenia przyspieszenia **zadanej trajektorii** przez konstrukcję, zamiast
   przycinania scałkowanej prędkości po fakcie. Dokumentacja wiąże go wprost z wykonalnością
   na sprzęcie. **Sprawdzony w 6.49:** do gotowego modelu dołożyć się nie da (0/8), ale dla
   stawów dużych obniża p99 z ~20 do 3.3–6.7 bez żadnego przycinania.
   <https://robosuite.ai/docs/simulation/controller.html>
4. **„Non-Prehensile Throwing: A Reinforcement Learning Perspective"** — ta sama architektura
   częstotliwości co u nas (polityka 20 Hz, symulacja 120 Hz, kontroler sprzętowy 500 Hz)
   i kary za **przyspieszenie i szarpnięcie** jako regularyzacja *„to keep the motion within
   the robot's physical limits"*. Potwierdza, że kara na przyspieszenie jest standardem — ale
   mierzona w skali polityki, nie podkroku. <https://www.alphaxiv.org/abs/2609.00771>
5. **Aljalbout, Frank, Karl, van der Smagt, „On the Role of the Action Space in Robot
   Manipulation Learning and Sim-to-Real Transfer"** (arXiv 2312.03673, 2023/24) — 250 agentów,
   13 przestrzeni sterowania, wnioski o tym, które przestrzenie dają polityki spełniające
   ograniczenia prędkości/przyspieszenia/szarpnięcia przy transferze. Nasza OSC_POSE jest
   jedną z porównywanych. <https://arxiv.org/abs/2312.03673>
6. **„Generating Realistic Arm Movements in Reinforcement Learning: A Quantitative Comparison
   of Reward Terms and Task Requirements"** (arXiv 2402.13949) — ilościowe porównanie członów
   nagrody wymuszających realistyczny, gładki ruch ramienia; przydatne do kalibracji wag
   zamiast strzelania (nasze 0.1/0.2 brane „na oko" dwukrotnie okazały się nietrafione).
   <https://arxiv.org/pdf/2402.13949>

**Czego NIE znalazłem:** opisu dokładnie naszej pomyłki, czyli kary i obserwacji liczonych
w skali podkroku fizyki przy polityce działającej 25× rzadziej. Najbliżej jest dokumentacja
MuJoCo (zależność różnicy skończonej od `h`) i CAPG (kara za przyciętą komendę).
Pierwszy wynik wyszukiwania sugerował opis tętnienia prędkości w MJX przy ciasnych limitach
długości cięgien — **sprawdziłem pełny tekst wskazanej pracy i tego tam nie ma**, więc nie
cytuję (snippet wyszukiwarki nie był pokryty treścią).

#### Co z tego wynika dla następnego kroku

Kary i sygnału nasycenia **nie da się naprawić przez wzmocnienie** — trzeba je przeliczyć na
skalę kroku sterowania (50 ms), bo tylko tam wielkość ma sens fizyczny. Tańszy kandydat niż
dalsze kary: `LinearInterpolator` z `ramp_ratio = 1.0` na celu OSC (punkt 3), który ogranicza
przyspieszenie zadanej trajektorii z konstrukcji — **sprawdzony w 6.49, wymaga treningu
od początku.** Punkt odniesienia do porównania: e3 bez limitu 5.4 s, e3 z limitem 33.1 s.

### 6.49. Interpolator OSC jako obwiednia zamiast przycinania — nie da się dołożyć po treningu (2026-10-07)

**Skąd pomysł.** Z przeglądu literatury (6.48, punkt 3): robosuite ma własny `LinearInterpolator`
(`utils/traj_utils.py:25`), podłączany do OSC przez `interpolation: "linear"` i `ramp_ratio`
w konfiguracji części `right`. Przy `controller_freq = 1/timestep = 500 Hz` i `policy_freq = 20 Hz`
daje `total_steps = ceil(ramp_ratio · 25)`, więc `ramp_ratio = 1.0` rozciąga cel OSC na **cały**
krok sterowania. Ogranicza to przyspieszenie **zadanej trajektorii z konstrukcji**, w odróżnieniu
od naszego haka, który przycina scałkowaną prędkość po fakcie. Dokumentacja robosuite wiąże ten
mechanizm wprost z wykonalnością tych samych komend na sprzęcie.

**Pomiar.** Model e3 (100/100 w 5.5 s, uczony **bez** interpolatora), te same ziarna, n = 8:

| wariant | sukcesy | czas | kroków 50 ms ponad limit | j1/j2/j3 mediana (p99) | j4/j5/j6 mediana (p99) |
|---|---|---|---|---|---|
| bez limitu, bez interp. | **8/8** | **5.4 s** | 63.2 % | 2.54/2.22/3.47 (20.8/20.0/21.2) | 3.78/4.06/1.87 (18.6/21.0/19.2) |
| bez limitu, `ramp 0.5` | **0/8** | 100.0 s | 78.0 % | 0.49/0.17/1.14 (4.8/3.5/6.8) | 16.90/6.32/17.37 (43.7/21.8/47.6) |
| bez limitu, `ramp 1.0` | **0/8** | 100.0 s | 55.2 % | 0.04/0.04/1.09 (**6.3/3.3/6.7**) | 8.71/3.67/6.17 (43.5/17.2/44.2) |
| limit, bez interp. | **8/8** | **33.1 s** | 0.0 % | 1.78/3.00/3.70 (5.2/5.2/5.2) | 4.04/3.35/3.19 (10.0/10.0/10.0) |
| limit + `ramp 1.0` | **0/8** | 100.0 s | 0.0 % | 0.00/0.01/1.30 (3.6/3.1/5.2) | 4.07/1.56/4.00 (10.0/9.9/10.0) |

Dwa punkty bez interpolatora wyszły **identycznie co do cyfry** jak w 6.48 (5.4 s i 33.1 s) —
pomiar jest powtarzalny.

**Wynik: interpolatora nie da się dołożyć do wytrenowanej polityki.** Oba `ramp_ratio` dają
**0/8** i pełny horyzont 2000 kroków. Mechanizm jest ten sam co przy dławieniu wzmocnień
w Webots (6.29) i przy filtrze EMA (6.46): cel osiągany dopiero po części kroku to efektywnie
słabsze wzmocnienie, a polityka jest sprzężeniem zwrotnym — kolejna decyzja zapada już na
podstawie stanu, do którego komenda nie dotarła. **Trzecie potwierdzenie tej samej reguły:
obwiednia i gładkość muszą wejść do treningu, nie do toru wykonawczego.**

**Czego pomiar NIE rozstrzyga.** Dla stawów dużych interpolator robi dokładnie to, co obiecuje:
przy `ramp 1.0` **bez żadnego przycinania** p99 j1–j3 spada z ~20 do 3.3–6.7, czyli praktycznie
w obwiednię 5.2. To jest obiecujące, ale **nie jest dowodem taniej obwiedni**, bo zmierzone
w reżimie porażki: przy 0/8 ramię szarpie się w miejscu, więc niskie przyspieszenia dużych stawów
mogą po prostu znaczyć, że te stawy stoją. Symetrycznie: wzrost nadgarstka (j4, j6 p99 ≈ 44
wobec ≈ 19) to artefakt szarpania, nie wniosek o interpolatorze. **Rozdzielenie wymaga treningu
z interpolatorem** — inaczej mierzymy niezgodność trening/test, nie obwiednię.

**Pytanie otwarte i jego koszt.** „Czy interpolator jest tańszą obwiednią niż clip" wymaga biegu
8M kroków z `interpolation: "linear"` od początku (ok. 8–9 h zegara). Punkty odniesienia do
porównania są gotowe: **bez limitu 5.4 s, z clipem 33.1 s**, oba przy 8/8.

**Zastrzeżenie pomiarowe.** Kolumna kolizji w tym biegu jest **nieważna** — skrypt czytał
`info["collision"]`, którego env nie zwraca (kolizja jest dostępna tylko metodą
`_check_board_collision()`, tak jak czyta ją `compare_models.py`). Skrypt poprawiony,
liczby kolizji trzeba zmierzyć ponownie, gdy wariant będzie tego wart.

### 6.50. Wybór modelu na sprzęt przy n=100 i wierność semantyki przycinania (2026-10-07)

#### Wybór modelu: n=100 dla e6a i e6ab

Przy n=40 różnica między wariantem A (e6a) i A+B (e6ab) była nieistotna (p = 0.75), więc decyzji
o modelu na sprzęt nie było na czym oprzeć. Powtórzone przy n=100, pełna obwiednia sprzętowa
(korpus Spota + kamera + limity prędkości i przyspieszeń + E-stop, h = 2000, `--acc-mode clip`):

| | e6a (78.12M) | **e6ab (86.12M)** |
|---|---|---|
| sukcesy | 98/100, **[93.0–99.4 %]** | **100/100, [96.3–100 %]** |
| czas sukcesu | 15.6 s | 15.2 s |
| kolizje kroku/ep (mediana) | 8.7 (4.5) | 7.0 (6.0) |
| misuse kroku/ep | 0.7 | **0.0** |
| kontakt ze Spotem | 0.2 | 0.1 |
| ‖Δa‖ | 1.035 | 1.048 |
| każdy przycisk | 100/99/98/99/100 | **100/100/100/100/100** |
| zacięcia | 0 | **0** |

**Testy na parach (n=100, te same ziarna): żadna miara nie różni istotnie.** Sukcesy — tylko
2 pary niezgodne, obie na korzyść e6ab, p = 0.50. Kolizje 51:46, p = 0.92. Czas 52:48, p = 0.82.
Misuse 1:5 na korzyść e6ab, p = 0.093 (granicznie).

**Wybrany `spot_e6ab/checkpoints/ppo_board_86123552_steps.zip`** — nie dlatego, że jest istotnie
lepszy, bo nie jest, ale dlatego, że przy równości wszędzie **nie ma ani jednego trybu porażki**:
100/100, każdy przycisk 100/100, misuse 0.0, 0 zacięć. Kryterium to samo, co przy wyborze e5
nad e4 (6.44): misuse jest trybem grożącym kamerze nadgarstkowej, więc przy nierozstrzygalnej
reszcie decyduje on.

**Uwaga do 6.46.** Tam e6ab wobec e6a wyszło nieistotnie (p = 0.75) i tak zostaje — n=100 tego
nie zmieniło, tylko potwierdziło **oba** modele (e6a 39/40 → 98/100, e6ab 40/40 → 100/100).
Tym razem lekcja z 6.40 („najlepszy przy n=40 był najgorszy przy n=100") **się nie powtórzyła**.

#### Semantyka przycinania przyspieszeń: nasza była wygodniejsza dla polityki, niż firmware

Pytanie postawione przed sprzętem nie brzmi „czy polityka przekracza limity" (nie przekracza:
0.0 % kroków 50 ms ponad limitem, patrz 6.48), ale **„czy wytrzyma inną semantykę przycinania"**.
Nasz hak przycinał **niezależnie na każdym stawie**, co zmienia wypadkowy kierunek ruchu: staw
na limicie zostaje ścięty, pozostałe nie. Instrukcja Gen3 R07 opisuje dla toru twist zachowanie
inne — **proporcjonalne skalowanie z zachowaniem kierunku**. Dodany `joint_acc_limit_mode`
(`"clip"` / `"scale"`) i flaga `--acc-mode` w `compare_models.py`. Obie wersje trzymają **tę samą
obwiednię**; różnica jest wyłącznie w kierunku ruchu po przycięciu.

e6ab, n=40, te same ziarna, pary:

| miara | `clip` (nasze) | `scale` (jak firmware) | pary gorzej:lepiej | p |
|---|---|---|---|---|
| sukcesy | 40/40 | **40/40** | — | — |
| czas | 284 kr. | 293 kr. | 17:23 | 0.83 |
| **kolizje** | śr. 5.2, med. 5.0 | **śr. 11.9, med. 6.5** | **22:13** | **0.033** |
| misuse | 0.1 | 0.0 | 0:1 | 0.32 |

**Zadanie i czas przenoszą się bez zmian, kolizyjność rośnie istotnie** — 2.3× w średniej,
+30 % w medianie (podane obie, bo rozkład ma ciężki ogon, 6.45). Wniosek praktyczny: **nasza
ewaluacja zaniżała kolizyjność oczekiwaną na sprzęcie.** Liczba, którą należy cytować dla
sprzętu, to **11.9 kroku kolizji/epizod, nie 5.2** — nadal znacznie poniżej e5 (20.9).

**Niespójność, którą to odkryło.** Limit **prędkości** działał u nas od 6.37 w trybie `scale`,
a limit **przyspieszeń** w `clip`. Nie było to wyborem, tylko przeoczeniem. Wierniejszy jest
`scale` i tak powinny iść przyszłe treningi oraz oceny na sprzęt. Domyślna wartość w env
zostaje `"clip"` **świadomie** — przestawienie jej zmieniłoby znaczenie każdego wcześniejszego
skryptu oceny bez śladu w logach. Decyzja o zmianie domyślnej należy do użytkownika.

**Czego brakuje:** n=100 w trybie `scale` (mamy tylko n=40) oraz treningu w tym trybie — model
uczony przy `clip` pracuje na nasyceniu, więc może odzyskać część kolizyjności, jeśli nauczy się
w semantyce docelowej.

### 6.51. Kampania chmurowa: cztery ramiona kontrolne. Trening w semantyce firmware'u (2026-10-08/09)

**Po co chmura.** Nie po szybkość — po **biegi kontrolne**. Największa dziura metodologiczna
kampanii 6.43–6.47: każde „ulepszenie" było jednocześnie kolejnymi milionami kroków, więc
poprawy nie dawało się przypisać. W 6.46 kolizje spadły 20.9 → 8.6 przy p = 0.047 i przypisałem
to karze, choć bieg „te same 4M bez kary" nigdy nie powstał. Cztery instancje `e2-standard-8`
(spot, `europe-west3-a`) pozwoliły puścić ramiona **równolegle** z tego samego checkpointu.

Wszystkie: +4M kroków z `spot_e6ab/.../86123552` do **90 123 552**, `n_envs: 8` jak w całej
historii biegów. Każde zmienia **jedną** rzecz:

| ramię | zmiana wobec e6ab | pytanie |
|---|---|---|
| **K** | żadna (tryb `clip`) | ile daje **samo** 4M kroków |
| **S** | `joint_acc_limit_mode: scale` | czy trening w semantyce firmware'u odzyska kolizje |
| SM | `scale` + limity 4.0/8.0 | czy polityka zmieści się **wewnątrz** obwiedni sprzętowej |
| SB | `scale`, kary `acc_*` = 0 | czy kary liczące tętnienie (6.48) szkodzą |

#### Odniesienie najpierw: e6ab w trybie `scale` przy n=100

Wczoraj mieliśmy e6ab przy `scale` tylko z n=40 (kolizje 11.9). Powtórka przy n=100, pary:

| miara | `clip` | `scale` | pary | p |
|---|---|---|---|---|
| sukcesy | 100/100 | 99/100 | 1:0 | — |
| czas | 15.2 s | 16.1 s | 48:52 | 0.62 |
| **kolizje** | śr. 7.02, med. 6.0 | **śr. 14.65**, med. 6.5 | 50:42 | **0.035** |

**Liczba na sprzęt to 14.65, nie 11.9 i nie 7.02.** Efekt siedzi w **ogonie**: mediana rusza się
6.0 → 6.5, średnia dwukrotnie. `scale` nie psuje typowego epizodu, pogłębia rzadkie złe.

#### Wynik K i S (n=100, ziarno 1234, h=2000, tryb docelowy `scale`)

| | sukcesy | czas | kolizje śr. (med.) | misuse |
|---|---|---|---|---|
| e6ab (odniesienie) | 99/100 | 16.1 s | 14.65 (6.5) | 0.14 |
| **K — kontrola** | 98/100 | 13.8 s | **14.91 (8.0)** | 0.23 |
| **S — `scale`** | 98/100 | **13.1 s** | **6.59 (4.0)** | **0.00** |

Pary, wszystkie na tych samych 100 ziarnach:

| porównanie | kolizje | czas |
|---|---|---|
| e6ab → K | 14.65 → 14.91, pary 50:49, **p = 0.55** | 338 → 311 kr., **p = 0.022** |
| e6ab → S | 14.65 → 6.59, pary 32:63, **p = 0.0006** | 338 → 296 kr., **p = 0.0020** |
| K → S | 14.91 → 6.59, pary 27:63, **p = 0.0001** | 311 → 296 kr., p = 0.50 |

**Ramię kontrolne rozdzieliło dwa efekty, których bez niego nie dałoby się rozplątać:**

- **Kolizyjność jest zasługą semantyki, nie długości treningu.** Same 4M kroków nie dały nic
  (p = 0.55, mediana nawet w górę 6.5 → 8.0). Dopiero trening w `scale` zbił kolizje o **55 %**,
  i to względem kontroli, nie względem punktu wyjścia (p = 0.0001).
- **Czas jest zasługą długości treningu, nie semantyki.** K → S nieistotne (p = 0.50), a oba
  ramiona szybsze od e6ab o ok. 2,5–3 s.

To jest dokładnie ta atrybucja, której brakowało w 6.46. Gdybyśmy puścili tylko S, uczciwym
wnioskiem byłoby „S jest lepsze od e6ab" — bez możliwości powiedzenia, **dlaczego**.

**Konsekwencja praktyczna.** Liczba, której się baliśmy — 14.65 kolizji na sprzęcie — spada do
**6.59**, i to zmierzone w **wiernym** trybie przycinania, nie w wygodniejszym dla polityki.
Model trenowany w semantyce docelowej jest w uczciwym protokole bezpieczniejszy niż stary
model w protokole pochlebnym (6.59 wobec 7.02). Skuteczność bez zmian (98/100 wobec 99/100,
różnica jednego epizodu), misuse spada do zera.

**`logs/board_6dof/arm_s/checkpoints/ppo_board_90123552_steps.zip` jest nowym kandydatem na
sprzęt** — z zastrzeżeniem, że SM i SB jeszcze liczą (preempcja na 88.32M, wznowione).

#### Wynik całej czwórki (n=100, ziarno 1234, h=2000, tryb `scale`, obwiednia 5.2/10.0)

SM był uczony przy 4.0/8.0, ale **oceniany przy obwiedni sprzętowej** — inaczej mierzyłoby się
inną scenę (ta sama pułapka co `base_x_offset` w 6.42).

⚠ Kolumna czasu podaje średnią po **wszystkich** epizodach (`kroki`/20 Hz), bo tylko ona
jest porównywalna na parach — średnia po samych sukcesach pomija epizody dobite do horyzontu
i faworyzuje model, który częściej przegrywa. Dla porównania z tabelą wyżej (tam: średnia
po sukcesach) podaję oba.

| model | sukcesy | czas wszystkie / sukcesy | kolizje śr. (med.) | misuse | każdy przycisk |
|---|---|---|---|---|---|
| e6ab (odniesienie) | 99/100 | 16.9 s / 16.1 s | 14.65 (6.5) | 0.14 | — |
| K — kontrola | 98/100 | 15.5 s / 13.8 s | 14.91 (8.0) | 0.23 | — |
| S — `scale` | 98/100 | 14.8 s / 13.1 s | **6.59 (4.0)** | 0.00 | — |
| SM — `scale` + 4.0/8.0 | 97/100 | **21.7 s / 19.2 s** | 15.13 (**3.0**) | 0.18 | 98/99/99/98/100 |
| **SB — `scale`, kary `acc_*` = 0** | **100/100** | **12.8 s / 12.8 s** | 6.98 (4.0) | **0.00** | **100/100 każdy** |

SB ma oba czasy identyczne, bo nie przegrał żadnego epizodu — nie ma czego pomijać.

Pary na tych samych 100 ziarnach:

| | kolizje | czas |
|---|---|---|
| K → S | 14.91 → 6.59, pary 27:63, **p = 0.0001** | p = 0.50 |
| K → SB | 14.91 → 6.98, pary 28:66, **p < 0.0001** | p = 0.10 |
| K → SM | 14.91 → 15.13, **mediana 8.0 → 3.0**, pary 29:64, **p = 0.0001** | 311 → 433 kr., **p = 0.0001** |
| S → SB | 6.59 → 6.98, pary 46:43, **p = 0.98** | p = 0.71 |
| S → SM | — , p = 0.67 | 296 → 433 kr., **p < 0.0001** |

**Trzy wnioski, każdy z własnym kryterium zapisanym przed biegami.**

**1. `scale` w treningu działa i jest jedynym źródłem poprawy kolizyjności.** Wszystkie trzy
ramiona uczone w semantyce firmware'u biją kontrolę na medianie kolizji (p ≤ 0.0001), a sama
kontrola nie dała nic wobec e6ab (p = 0.55). Poprawka wierności okazała się jednocześnie
największą poprawą bezpieczeństwa w całej kampanii 6.43–6.51.

**2. Margines w treningu (SM) — WYNIK NEGATYWNY.** Hipoteza z 6.48 brzmiała: naucz politykę
mieścić się w 4.0/8.0, to na sprzęcie przycinanie firmware'u nigdy się nie włączy. Polityka
faktycznie nauczyła się ciaśniejszego ruchu — **ma najlepszą medianę kolizji w całej stawce
(3.0)** — ale zapłaciła za to czasem: **21.7 s wobec 12.8 s u SB** (p < 0.0001) i skutecznością
97/100. Co gorsza jej **średnia** kolizji jest najwyższa (15.13 przy medianie 3.0), czyli ma
rzadkie epizody katastrofalne. To trzeci raz w tym projekcie, gdy mediana i średnia mówią
co innego i gdy decyzja po samej średniej byłaby błędna (6.45, 6.47, teraz 6.51): SM wygląda
najlepiej na medianie i najgorzej na średniej, a prawda jest, że jest po prostu **wolny i
nierówny**. Zgodność przez konstrukcję nie jest darmowa — wbrew temu, co zapisałem w 6.47.

**3. Kary `acc_demand_cost` i `acc_margin_bonus` do WYCOFANIA.** SB to S bez tych dwóch kar
i jest **najlepszym ramieniem kampanii**: jedyne 100/100, najszybsze, każdy przycisk 100/100,
zero misuse, zero zacięć, kolizje nieodróżnialne od S (p = 0.98). Potwierdza to pomiarowo
diagnozę z 6.48: te kary liczyły **tętnienie kontrolera**, nie zachowanie polityki, więc ich
usunięcie nic nie kosztuje — a przy okazji zdejmuje z nagrody człon, który był szumem.
**Wylatują z przyszłych configów** (w env zostają, domyślnie 0.0).

#### Model na sprzęt: `arm_sb`

**`logs/board_6dof/arm_sb/checkpoints/ppo_board_90123552_steps.zip`** — n=100, tryb `scale`:
**100/100, 12.8 s, kolizje 6.98 (mediana 4), misuse 0.00, każdy przycisk 100/100, 0 zacięć.**

Wybór wobec S nie opiera się na istotności — kolizje i czas są nieodróżnialne (p = 0.98 i 0.71).
Opiera się na tym samym kryterium, co wybór e6ab nad e6a w 6.50: **przy równości bierzemy model
bez trybu porażki.** SB jest jedynym w całej historii projektu, który przy n=100 nie przegrał
ani jednego epizodu, w **wiernym** trybie przycinania.

Droga od punktu wyjścia: e6ab mierzony uczciwie to 99/100, 16.9 s, kolizje 14.65. SB to
**100/100, 12.8 s, kolizje 6.98** — szybciej o 4 s i dwukrotnie bezpieczniej, przy 8M krokach
w chmurze i jednej zmianie semantyki plus usunięciu dwóch kar, które nic nie mierzyły.

#### Rachunek i jedna luka operacyjna

Cztery ramiona × 4M kroków przy 153–180 kroków/s = ok. **26 godzin-instancji**, plus ok. 1,5 h
zmarnowane na pięć nieudanych startów i **1,1 h na bezczynne maszyny po ukończeniu**.
Ta ostatnia strata ma przyczynę wartą zapisania: gaszenie instancji po sukcesie powierzyłem
najpierw `Restart=always` (który podnosił runner w pętli), a potem procesowi dozorcy
**w sesji Claude Code** — ten zginął razem z sesją. Poprawka w `run_arm.sh` gasi maszynę po
osiągnięciu celu, ale dotarła do SM i SB dopiero przez GCS, czyli nie zadziałała dla biegu,
który już trwał. **Reguła: mechanizm wyłączania musi żyć na maszynie, nigdy w sesji, która
go nadzoruje.**

#### Infrastruktura: pięć prób startu, wszystkie z tej samej przyczyny

Kampania wstała dopiero przy piątej próbie. Każda awaria była cicha i każda wynikała z tego,
że środowisko chmurowe składałem **z pamięci**, a nie z działającego lokalnego:

1. **IAM, nie zakres.** `--scopes=devstorage.read_write` był ustawiony, ale domyślne konto usługi
   compute nie miało roli na buckecie. Oba warunki są konieczne. Złapał to test zapisu dodany
   przed startem — bez niego cztery ramiona liczyłyby 6 h i nie zapisały nic.
2. **`CondaToSNonInteractiveError`** — conda wymaga dziś jawnej akceptacji Terms of Service dla
   `repo.anaconda.com/pkgs/{main,r}`. Lek: `-c conda-forge --override-channels`.
3. **`evdev` tylko jako sdist.** robosuite → pynput → evdev kompiluje się u klienta i wymaga
   `gcc` oraz `linux/input.h`. Brakowało `build-essential`.
4. **`libGL.so.1`** — ciągnie go `opencv-python` (zależność robosuite), mimo że nic nie renderujemy.
   Brakowało `libgl1` i `libglib2.0-0`.
5. **`ModuleNotFoundError: objects`** — paczkę składałem z ręcznej listy katalogów, w której
   brakowało `objects/` (importowanego przez `button_board.py`).

**Dwa wnioski narzędziowe, oba zapisane w skryptach:**

- **Diagnostyki nie wolno wyciszać na krokach, które najłatwiej padają.** `conda create >/dev/null`
   ukryło błąd (2) i kazało szukać winy gdzie indziej. Po zdjęciu wyciszenia kolejne trzy
   przyczyny wyszły w kilka minut każda.
- **Zawartość paczki wyprowadzać z `git ls-files`, nie z listy pisanej z głowy.** Przy okazji
   wyszła mina: `my_assets/objects/xml/meshes` był symlinkiem na **ścieżkę absolutną**
   `/home/kwadracik/Batchelor/robosuite/...`, działającą lokalnie tylko przez drugi symlink
   katalogu. Na czystej maszynie `omniboard.xml` nie znalazłby meshy. Naprawione na względny
   (`../meshes`) — to był utajony błąd przenośności **całego repozytorium**, nie tylko kampanii.
   `cloud/bundle.sh` wykrywa teraz symlinki absolutne i odmawia pakowania.

**Strażniki w `startup.sh`** są warunkowane na **stan docelowy**, nie na obecność pliku: `apt`
per pakiet, instalacja pipa na **działający import**, nie na istnienie `python`. Pierwsza wersja
keyowała na „czy jest python" i przy powtórnym starcie pominęłaby instalację, zostawiając ramię
bez robosuite.

#### Przepustowość i preempcja

**164–180 kroków/s** na `e2-standard-8` wobec ~250 na laptopie, czyli 4M kroków to **6,5 h na
ramię**, nie 4,5 h — pierwotny szacunek w `cloud/README.md` był o 45 % za niski, bo przepisałem
tempo z laptopa. SM i SB zostały ubite przez preempcję na **dokładnie tym samym kroku**
(88 323 552), co wygląda na odebranie zasobów w całej strefie naraz.

Ścieżka wznawiania zadziałała bez ingerencji: po ponownym starcie `run_arm.sh` odczytał najwyższy
checkpoint z GCS i policzył `zostalo 1800000 krokow do 90123552`. Luka, którą ukończenie K i S
odkryło: ramię po osiągnięciu celu **kręciło się w pętli restartów** (`Restart=always` podnosi
runner, ten widzi marker `KONIEC` i wychodzi z kodem 0) i instancja stała, pisząc rachunek.
Poprawione — po sukcesie runner gasi maszynę; zwykła awaria nadal ma być powtarzana.

### 6.52. Martwy czas pętli: ile polityka wytrzyma (2026-10-09)

**Luka.** W robosuite martwy czas jest **zerowy**: akcja działa od następnego podkroku 2 ms,
a obserwacja jest stanem z tej samej chwili. Na sprzęcie każdy skok
polityka → ROS 2 → firmware → ROS 2 → obserwacja dokłada swoje, a polityka pracuje przy 20 Hz,
więc jedno opóźnienie o krok to **pełne 50 ms fazy**. To była największa nieodwzorowana
różnica wobec sprzętu.

#### Mechanizm w env

`action_delay_steps`: liczba (stały martwy czas) albo `[lo, hi]` (losowany per epizod).
Modelowany **opóźnieniem akcji**, nie obserwacji — dla pętli sprzężenia oba przesuwają ją
o tyle samo kroków, a opóźnienie akcji nie rusza wymiaru obserwacji, czyli nie unieważnia
żadnego istniejącego modelu. Nakładane **po** policzeniu `_raw_action`, żeby kary za akcję
dotyczyły tego, co polityka wystawiła, a nie tego, co doleciało z przeszłości.

Zweryfikowane: przy `d = 2` tor pozycji stawów pokrywa się z torem `d = 0` **przesuniętym
o dokładnie 2 kroki**, max różnica 8.7·10⁻⁴. Losowanie z `[1,3]` daje 1, 2 i 3.
Flaga `compare_models --action-delay K`.

#### Czułość modelu na sprzęt (arm_sb), n=40, ziarno 1234, tryb `scale`, BEZ douczania

| martwy czas | sukcesy | czas (wszystkie epizody) | kolizje śr. (med.) |
|---|---|---|---|
| 0 | **40/40** | 256 kr. (12.8 s) | 8.50 (4.5) |
| **1 krok = 50 ms** | **40/40** | 303 kr. (15.1 s) | 10.15 (7.5) |
| 2 kroki = 100 ms | 37/40 | 602 kr. (30.1 s) | 23.95 (18.0) |
| 3 kroki = 150 ms | **30/40** | 998 kr. (49.9 s) | 45.40 (29.5) |

Pary na tych samych 40 ziarnach:

| | kolizje | czas |
|---|---|---|
| 0 → 1 krok | 8.50 → 10.15, pary 21:15, **p = 0.16** | 256 → 303, **p = 0.0056** |
| 1 → 2 kroki | 10.15 → 23.95, pary 30:9, **p = 0.0004** | 303 → 602, **p < 0.0001** |
| 2 → 3 kroki | 23.95 → 45.40, pary 30:10, **p = 0.0015** | 602 → 998, **p = 0.0009** |

**Polityka ma budżet około jednego kroku sterowania.** Przy 50 ms skuteczność zostaje pełna,
kolizyjność **nie rośnie istotnie** (p = 0.16), a cena to 2,3 s czasu. **Urwisko jest między
50 i 100 ms**: przy dwóch krokach kolizje rosną 2,4×, czas się podwaja, skuteczność spada
40 → 37. Przy trzech jest już 30/40.

#### Sprostowanie własnej oceny z dnia wcześniej

Napisałem, że mamy „trzy niezależne przesłanki, że ta polityka opóźnienia nie wchłonie":
filtr EMA (88 → 20 %), interpolator (0/8) i dławienie wzmocnień w Webotsie (0/25).
Zastrzegłem wtedy, że żaden z tych testów nie jest **czystym** testem opóźnienia — i to
zastrzeżenie okazało się kluczowe. EMA i interpolator **tłumią amplitudę** komendy, a dławienie
wzmocnień ją skaluje; czysty martwy czas jest tylko przesunięciem fazy. Pomiar pokazuje, że
polityka znosi fazę znacznie lepiej niż tłumienie: jeden krok opóźnienia jest w zasadzie
darmowy, podczas gdy EMA z α = 0.5 zbijał skuteczność do 78 %. **Moja ocena ryzyka była zbyt
pesymistyczna, bo opierała się na dowodach dotyczących innej wielkości.**

#### Co z tego wynika dla pomiaru na moście

Pomiar przestaje być „ustal zakres do randomizacji" i staje się pytaniem rozstrzygającym
z **kryterium znanym z góry**: czy rzeczywisty martwy czas pętli mieści się poniżej ~75 ms,
czyli po bezpiecznej stronie urwiska.

- **Jeśli tak** — trening z opóźnieniem jest **niepotrzebny**, model ma zapas, a jedyne, co
  trzeba pilnować, to rozrzut (jitter), bo on potrafi przerzucić pojedyncze kroki na drugą stronę.
- **Jeśli nie** — trening z opóźnieniem jest konieczny, i to z zakresem wziętym z pomiaru,
  a nie zgadniętym. Precedens `gain_rnd` (zakres z powietrza, kolizyjność 9.4× w górę, docs 6.29)
  jest jednoznaczny.

Narzędzie: `ros2_bridge/diag_latency.py` — mierzy **trzy różne rzeczy**, których nie wolno
mieszać: wiek obserwacji (`now − header.stamp` z `/joint_states`), martwy czas komendy
(od publikacji do pierwszej reakcji, z progiem detekcji liczonym **z szumu postoju**) oraz
rozrzut obu i regularność strumienia. Uruchamiać w terminalu z ROS, najpierw w Webotsie:

```bash
source /opt/ros/humble/setup.bash
python3 ros2_bridge/diag_latency.py --tor twist --prob 20
```

**Czego ten pomiar NIE obejmuje:** opóźnienia percepcji (ArUco/kamera), które wchodzi do
obserwacji inną drogą niż `/joint_states`, oraz zmienności obciążenia na sprzęcie. Oba trzeba
zmierzyć osobno, zanim liczba z Webotsa zostanie przeniesiona na realne ramię.

### 6.53. Martwy czas pętli zmierzony w Webotsie — i prawdziwa przyczyna sufitu B2 (2026-10-09)

Pomiar wykonany narzędziem `ros2_bridge/diag_latency.py` oraz diagnostykami ad hoc,
na żywym grafie ROS (Webots + MoveIt + Servo). Kryterium zapisane w 6.52: czy pętla mieści
się poniżej ~75 ms, czyli po bezpiecznej stronie urwiska 50/100 ms.

#### Wynik

| wielkość | wartość |
|---|---|
| częstość `/joint_states` | **60.3 Hz** (takt 16 ms), `.velocity` obecne |
| wiek obserwacji (czas symulacji) | mediana **0 ms**, max 16 ms (= jeden takt) |
| **martwy czas komendy, tor twist @20 Hz** | **mediana 24 ms = 0.48 kroku** |
| zakres martwego czasu | **0–80 ms = 0–1.6 kroku**, rozrzut 1.6 kroku |
| status Servo w trakcie pomiaru | 0 przez cały czas (bez hamowań) |

**Mediana jest wewnątrz budżetu z dwukrotnym zapasem, ale ogon go przekracza.** Przy budżecie
1 kroku (6.52: przy 50 ms skuteczność pełna, kolizje nieistotnie wyżej) mediana 24 ms jest
bezpieczna, natomiast pojedyncze komendy lądują 80 ms później, czyli **1.6 kroku** — już za
krawędzią. Rozrzut jest **tak duży jak mediana**, co było przewidziane w 6.52: stałego
martwego czasu polityka się uczy, zmiennego nie.

**Wniosek dla treningu:** randomizowane opóźnienie **0–2 kroki** jest teraz uzasadnione
pomiarem, nie zgadywaniem — i to jest cała różnica wobec `gain_rnd` (6.29), gdzie zakres
wzięliśmy z powietrza i dostaliśmy kolizyjność 9.4× w górę.

⚠ **Czego ten pomiar NIE obejmuje.** Liczony w **czasie symulacyjnym**: „wiek obserwacji 0 ms"
znaczy tylko, że w ramach linii czasu Webotsa stan jest świeży o co najwyżej jeden takt, i nie
mówi nic o rzeczywistym transporcie ROS na sprzęcie. Nie obejmuje też opóźnienia percepcji
(ArUco/kamera wchodzi do obserwacji inną drogą niż `/joint_states`) ani zmienności obciążenia
na realnym ramieniu. Na sprzęcie trzeba powtórzyć w zegarze ściennym.

#### Sufit warstwy B2 to w znacznej części TEMPO KOMEND, nie kontroler

Diagnoza z 6.29 brzmiała: wąskim gardłem jest `JointTrajectoryController` w Webotsie, który
realizuje ~1/3 zadanego punktu. Pomiar pokazuje coś innego i bardziej użytecznego.

**Kontroler wykonuje w 100 %**, gdy dostanie komendę pojedynczo. Trzy horyzonty punktu,
komenda względna +0.05 rad na j2:

| `time_from_start` | zrealizowane | martwy czas |
|---|---|---|
| 0.05 s | **0.0500 / 0.0500 rad (100 %)** | 64 ms |
| 0.2 s | **100 %** | 48 ms |
| 1.0 s | **100 %** | 80 ms |

Problemem jest **częstotliwość strumienia**. Każda nowa `JointTrajectory` **zastępuje**
poprzednią, więc przy zalewaniu kontroler bez przerwy restartuje wykonanie i nie dojeżdża.
Przemiatanie tempa publikacji twist, amplituda 0.2, przemieszczenie w 3 s:

| tempo twist | przemieszczenie | punkty wyemitowane przez Servo |
|---|---|---|
| 200 Hz | **0.0000 rad** | 564 |
| 50 Hz | 0.1518 rad | 149 |
| **20 Hz** | **0.1767 rad** | 59 |
| 10 Hz | **0.0000 rad** | 29 |

**Dwie różne awarie po obu stronach okna.** Przy 200 Hz — zalewanie kontrolera (Servo ma
`low_latency_mode: true`, więc publikuje na każdą przychodzącą komendę; zmierzone 580 Hz
na wyjściu). Przy 10 Hz — odwrotnie: komendy przychodzą na granicy `incoming_command_timeout`
Servo (0.1 s) i Servo samo się zatrzymuje między nimi. Okno pracy to **20–50 Hz**, a polityka
chodzi dokładnie 20 Hz.

**Konsekwencja dla mostu.** `policy_bridge.py` publikuje przy `RATE_HZ = 20`, czyli w oknie —
ale flaga `--servo-substeps N` publikuje **N komend na krok sterowania**, czyli 20·N Hz.
Przy N = 5 to 100 Hz, już w reżimie zalewania. To jest kandydat na wyjaśnienie sufitu 0.32×
z 6.29 i pierwsza rzecz do sprawdzenia przy powrocie do warstwy B2: **powtórzyć pomiar skal
osi przy `--servo-substeps 1`.**

#### Pułapki, które ten pomiar odkrył (wszystkie w narzędziu, nie w robocie)

Skrypt wymagał **czterech** poprawek, zanim dał liczbę. Każda dawała ten sam objaw —
„20/20 prób bez wykrytej reakcji" — przy zupełnie innej przyczynie:

1. **Dwa zegary.** Wiek obserwacji liczony jako `time.time() − header.stamp`, czyli epoka Unix
   minus czas symulacji = 1.79·10¹² ms. Lek: znaczniki z `get_clock()` i `use_sim_time`.
2. **Detekcja po prędkościach**, których `/joint_states` wtedy nie podawał. Objaw był widoczny
   w samych progach: wszystkie sześć wyszło **dokładnie na podłodze** 0.005, co znaczy
   odchylenie zerowe. Lek: detekcja po **pozycjach**.
3. **Wyścig z discovery DDS.** Pytanie o `/clock` i liczbę subskrybentów natychmiast po
   utworzeniu node'a dawało losowe wyniki — ten sam system raz pokazywał `/clock` i 1
   subskrybenta, raz zero. A niesparowany publisher wysyła w pustkę. Lek: 3 s na discovery.
4. **Zegar symulacyjny startuje od zera i skacze.** Po włączeniu `use_sim_time` pętla
   `while teraz() − t0 < 3` wychodziła natychmiast, bo pierwszy odczyt dał 0, a drugi czas
   symulacji. Lek: **rozdzielić role zegara** — ROS do znaczników, monotoniczny ścienny
   do długości pętli oczekiwania.

Dodatkowo w torze `trajektoria` skrypt wysyłał pozycje **absolutne** `[0,0,0,0,0,0]`, czyli
komendę „wszystkie stawy do zera" — przejazd przez pół przestrzeni roboczej zamiast drgnięcia.
Błąd znaleziony przed pierwszym uruchomieniem tego toru; teraz komenda jest względna.

**Reguła na przyszłość:** logikę narzędzia ROS testować na **atrapie wiadomości**, bez
symulacji. Struktura historii, mapowanie stawów po nazwie, progi detekcji i rozpakowania krotek
sprawdzają się w kilka sekund przy `rclpy.init()` bez żadnego grafu — a trzy z czterech
powyższych awarii wyszłyby właśnie tam.

**Uwaga o stanie symulacji.** Diagnostyki przemiatające tempo przesunęły ramię o ok. 0.17 rad
na fazę i wprowadziły je w konfigurację singularną (`/servo_node/status` = 2,
`HALT_FOR_SINGULARITY`) — co samo w sobie unieważniło jedną turę pomiaru. Pomiar końcowy
wykonany **z pozy `HOME_QPOS`** i do niej przywrócony; `/servo_node/status` pozostał 0.
Wniosek metodologiczny: pomiar martwego czasu musi startować ze znanej, dobrze uwarunkowanej
pozy, a kierunki trzeba naprzemiennie odwracać, żeby nie dryfować.

### 6.54. Opóźnienia na Kinovie według źródeł — i plan treningu z nich wyprowadzony (2026-10-09)

Przegląd pod pytanie: czy ktoś mierzył martwy czas pętli na Gen3 i czy da się na tym oprzeć
zakres randomizacji w treningu.

#### Co podaje Kinova — twarde liczby, nie szacunki

`ros_kortex/kortex_driver/readme.md` (sterownik **Kinovy**, gałąź `noetic-devel`):

> „Publish rate of the base_feedback and joint_state topics, in Hz. **The default value is 40 Hz.**"
> „the robot's **high level commands function at a rate of 40Hz**."
> „**The base high level commands are treated every 25 ms inside the robot.**"
> „**High level control cannot be achieved at a rate faster than 40 Hz** for now."

To jest najważniejsze znalezisko całego przeglądu. Na sprzęcie tor wysokopoziomowy —
czyli **nasz** tor twist — jest **skwantowany po 25 ms** na wejściu i publikuje sprzężenie
zwrotne z 40 Hz, czyli też co 25 ms. Sama kwantyzacja daje więc **25–50 ms martwego czasu
zanim dołożymy transport, sterownik i percepcję** — a to jest dokładnie **0.5–1.0 naszego
kroku sterowania** i ląduje na krawędzi budżetu zmierzonego w 6.52 (1 krok darmowy,
2 kroki = urwisko).

⚠ **Sprostowanie w trakcie przeglądu.** Najpierw przypisałem 40 Hz samej Kinovie na podstawie
pakietu `kortex_hardware` osób trzecich; potem — widząc, że instrukcja mówi o pętli 1 kHz
w bazie — uznałem to za liczbę cudzą. Oba kroki były przedwczesne. Prawda jest taka: baza
prowadzi wewnętrznie pętlę 1 kHz, **ale przyjmuje komendy wysokopoziomowe co 25 ms**, i to
stoi w dokumentacji Kinovy. Niezależny `kortex_hardware` podaje to samo 40 Hz dla pozycji
i prędkości oraz 1 kHz dla momentów (tryb niskopoziomowy).

**Czego NIE ma w źródłach:** ani jednego opublikowanego pomiaru **pełnego czasu obiegu**
komenda → ruch → sprzężenie na Gen3 przez ROS. Szukałem w dokumentacji, w zgłoszeniach
`ros2_kortex` i u trzecich stron. Jedna obca nakładka podaje sufit ok. 13 Hz dla pętli
prędkości przez gRPC wysokopoziomowe — **niepotwierdzone**, pojedynczy projekt, nie cytuję
tego jako liczby, tylko jako sygnał, że bywa gorzej niż 40 Hz.

#### Teoria: nasz wybór modelowania ma podstawę, ale z zastrzeżeniem

**Katsikopoulos, Engelbrecht (2003), IEEE TAC 48(4):568–574** rozdziela **trzy** opóźnienia:
obserwacji, akcji i kosztu (nagrody) — i pokazuje, że MDP z opóźnieniami redukuje się do MDP
**bez** opóźnień, różniącego się wyłącznie **rozmiarem przestrzeni stanu**. Opóźnienie
obserwacji i akcji są z punktu widzenia agenta **równoważne**.

To potwierdza decyzję z 6.52 (modelujemy opóźnieniem akcji, nie obserwacji), ale dokłada
zastrzeżenie, którego tam nie zapisałem: **równoważność dotyczy pary obserwacja/akcja, a
opóźnienie nagrody jest TRZECIĄ, osobną kategorią.** U nas nagroda liczy się ze stanu
bieżącego, nieopóźnionego — czyli jesteśmy w standardowym przypadku tych prac, ale warto to
powiedzieć wprost zamiast machnąć ręką „to równoważne".

Redukcja Katsikopoulosa mówi też, **czym** rozszerzyć stan: o **ostatnio wydane akcje**.
To samo robi w praktyce **DiAReL** (Malmir, Josifovski, Klarmann, Knoll, arXiv:2306.09010,
IEEE TCST) — „augmenting the state space of agents with a finite time window of recently
committed actions". **Nasza obserwacja historii akcji NIE ZAWIERA.** Przy opóźnieniu polityka
nie ma z czego wywnioskować, co jest „w locie", i zadanie przestaje być markowskie.

#### Jak robi się randomizację — praktyka z literatury

- **Losowanie raz na epizod ze stałą wartością w epizodzie**: „the discrete simulated delay is
  randomly sampled from the uniform distribution U(0,m) at the beginning of each episode and
  kept constant during the episode". **Dokładnie tak zaimplementowaliśmy `action_delay_steps`
  jako `[lo, hi]`** (6.52) — zanim to znalazłem, więc traktuję to jako niezależne potwierdzenie.
- **Nie ma standardowego zakresu dla manipulatorów.** Wartości w pracach pochodzą z pomiarów
  na konkretnej platformie i rozjeżdżają się o rząd wielkości: jeden krok sterowania (33 ms)
  dla miękkiego ramienia, 90–290 ms jako test obciążeniowy teleoperacji Franki, 30–70 ms
  w pracy o wspomaganiu chodu, 0.1–0.7 s dla hydrauliki leśnej. Wniosek powtarzany wszędzie:
  **zmierz u siebie, potem obejmij rozkład zakresem z marginesem.**

#### Plan treningu wyprowadzony z pomiaru i źródeł

| składnik | wartość | skąd |
|---|---|---|
| zmierzone w Webotsie | mediana 24 ms, zakres 0–80 ms | 6.53 |
| kwantyzacja toru wysokopoziomowego Gen3 | 25 ms na wejściu, 25 ms na sprzężeniu | readme Kinovy |
| budżet polityki | 1 krok darmowy, 2 kroki = urwisko | 6.52 |

**Zakres randomizacji: `action_delay_steps: [0, 2]`** (0–100 ms). Obejmuje zmierzony rozkład
Webotsa (0–80 ms) i mieści dwie kwantyzacje Gen3 po 25 ms plus transport. Nie szerzej —
precedens `gain_rnd` (6.29) pokazuje, co daje zakres wzięty z powietrza: kolizyjność 9.4×
w górę przy zerowym zysku.

**Do rozważenia razem z tym: historia akcji w obserwacji.** Bez niej opóźniony problem nie
jest markowski, a redukcja Katsikopoulosa i praktyka DiAReL wskazują ją wprost jako właściwe
rozszerzenie stanu. Koszt: zmiana wymiaru obserwacji, czyli **nowa rodzina modeli**
nieporównywalna z obecną (ta sama pułapka co sensor nasycenia w 6.47, obs 120 → 132).
Decyzja do podjęcia **przed** biegiem, nie w trakcie.

**Czego nadal nie wiemy i co trzeba zmierzyć na sprzęcie:** pełny obieg w **zegarze ściennym**
(pomiar z 6.53 jest w czasie symulacji), opóźnienie percepcji ArUco oraz to, czy gRPC
wysokopoziomowe faktycznie trzyma 40 Hz, czy spada bliżej wspomnianych 13 Hz.

### 6.55. Ramię D: trening z martwym czasem pętli. Wynik (2026-10-10)

**Bieg.** `arm_d` = `arm_sb` (90 123 552, model na sprzęt z 6.51) + 8M kroków, jedyna zmiana
wobec `arm_sb` to `action_delay_steps: [0, 2]` — martwy czas losowany raz na epizod i stały
w epizodzie. Zakres wzięty z pomiaru (6.53, 6.54), nie zgadnięty. Dobiegł do 98 123 552
na instancji wywłaszczalnej; jedna preempcja po drodze, wznowienie z checkpointu, gaszenie
po celu zadziałało **z pokładu maszyny** w ciągu minuty (poprawka z 6.51 potwierdzona —
SM i SB stały wcześniej bezczynnie 27 i 38 min).

**Krzywa ewaluacji w locie była nieinformatywna.** Średnia nagroda w oknach 2M:
−0.96 → −0.07 → −0.10 → −0.23. Cała adaptacja do opóźnienia zdarzyła się w pierwszych 2M,
dalej płaskowyż z szumem ±0.5 przy n=20. Ocena wstępna checkpointu 96.52M (6.4M z 8M, n=40)
dała praktycznie wynik finalny — **ostatnie 6M nie dołożyły nic mierzalnego.**

#### Ocena finalna: n=100, ziarno 1234, tryb `scale`, h=2000

| martwy czas | sukcesy | kolizje śr. (med.) | czas, wszystkie ep. | misuse | zacięcia |
|---|---|---|---|---|---|
| 0 | 98/100 | **3.46 (0.0)** | 288 kr. (14.4 s) | 0.20 | 0 |
| 1 krok | **99/100** | 4.90 (3.0) | 285 kr. (14.2 s) | 0.20 | 1 |
| 2 kroki | 98/100 | 18.74 (11.0) | 420 kr. (21.0 s) | 0.35 | 0 |

**Mediana kolizji przy d = 0 wynosi zero** — w ponad połowie epizodów ramię nie dotknęło
tablicy ani razu. Żaden wcześniejszy model tego nie osiągnął (najlepszy był SM z medianą 3.0,
ale ceną 21.7 s; 6.51).

#### Pary wobec `arm_sb` na tych samych ziarnach

Flagi i scena identyczne (`--kinova-limits --acc-limits --acc-mode scale`, estop-config,
`--spot-body --spot-front-cam`, `base_x_offset = −0.34`, poza startowa), więc pary są legalne.
Przy d = 0 odniesieniem jest `arm_sb_n100` z 6.51 (ten bieg **nie miał** `--action-delay`,
co jest dokładnie d = 0), przy d = 1 i 2 — krzywa z 6.52, czyli n = 40.

| | sukcesy | kolizje | czas |
|---|---|---|---|
| d = 0 (n=100) | 100/100 → 98/100, niezgodne 2:0, **p = 0.50** | 6.98 → **3.46**, med. 4.0 → **0.0**, pary 61:24, **p = 0.0002** | med. 219 → 207.5, pary 63:37, **p = 0.020** |
| d = 1 (n=40) | 40/40 → 40/40 | 10.15 → **5.62**, pary 23:12, **p = 0.041** | 303 → 286, pary 27:13, **p = 0.033** |
| d = 2 (n=40) | 37/40 → 38/40, niezgodne 2:3, p = 1.00 | 23.95 → **17.48**, pary 25:12, **p = 0.013** | 602 → **461**, pary 25:15, **p = 0.027** |

**Randomizacja martwego czasu poprawia kolizyjność i czas na wszystkich trzech punktach
krzywej, z istotnością, a skuteczności nie rusza w żadną stronę.** To pierwszy zabieg
w tym projekcie, który daje zysk jednocześnie w warunku, pod który uczył (d = 2),
i w warunku nominalnym (d = 0). Dla kontrastu: `gain_rnd` dał kolizyjność 9.4× w górę
przy zerowym zysku (6.29), a trening z marginesem przyspieszeń (SM) kupił medianę kolizji
ceną 21.7 s wobec 12.8 s (6.51).

#### Kryterium zapisane przed biegiem — i uczciwy rozrachunek z nim

W `arm_d.yaml` stało: „sukces = utrzymanie skuteczności przy d = 2 **bez straty** przy d = 0".

- Przy d = 2 skuteczność **utrzymana** — 98/100, a na wspólnych ziarnach 38/40 wobec 37/40.
- Przy d = 0 **są dwa przegrane epizody**, których `arm_sb` nie przegrał. Statystycznie
  nieodróżnialne (2:0 niezgodnych, p = 0.50), ale **literalnie kryterium mówiło „bez straty",
  a strata jest.** Zapisuję to jako spełnienie w sensie statystycznym i niespełnienie
  w sensie dosłownym, bez przesuwania słupków po fakcie.

#### Czego nie wolno przy tym przemilczeć: ogon awarii

Pięć przegranych epizodów na 300 to **nie** epizody „prawie udane":

| | wciśnięte | kroki | kolizje | misuse | kontakt ze Spotem |
|---|---|---|---|---|---|
| d=0 ep. 37 | 3/5 | 2000 (horyzont) | 49 | 0 | 0 |
| d=0 ep. 41 | 2/5 | 2000 | 45 | 19 | **39** |
| d=1 ep. 73 | 1/5 | 2000 | 44 | 13 | **46** |
| d=2 ep. 9 | 4/5 | 2000 | 40 | 34 | 3 |
| d=2 ep. 32 | 3/5 | 2000 | 101 | 0 | **92** |

Każda z nich wyczerpała horyzont przy 1–4 wciśniętych przyciskach, z podniesioną kolizyjnością,
a trzy z pięciu **dotykały korpusu Spota** (39–92 kroków). `arm_sb` te same ziarna 37 i 41
rozwiązał czysto w 231 i 175 krokach przy 4 i 11 krokach kolizji.

**Wniosek:** `arm_d` ma średnią i medianę kolizji wyraźnie niższą od `arm_sb`, ale **dokłada
rzadki tryb porażki, którego `arm_sb` przy n=100 nie miał wcale**. To ta sama struktura, którą
widzieliśmy u SM (6.51): zysk w medianie, ogon w średniej — z tą różnicą, że tutaj średnia
kolizji też spadła, więc ogon jest węższy. Rekord „100/100 bez ani jednego przegranego epizodu",
który był argumentem za wyborem `arm_sb` na sprzęt, **zostaje utracony**.

#### Co to znaczy dla wyboru modelu na sprzęt

Pytanie nie jest „który model jest lepszy", bo odpowiedź zależy od rzeczywistego martwego czasu:

- `arm_sb` jest bezbłędny przy d = 0 i d = 1, a **degraduje się przy d = 2** (37/40, 602 kr.).
- `arm_d` jest równy ~98 % na całym zakresie 0–2 i przy każdym opóźnieniu ma mniej kolizji.

Zmierzony martwy czas w Webotsie to mediana 0.48 kroku, **ogon do 1.6 kroku** (6.53), czyli
punkt pracy leży między d = 0 i d = 2 i czasem ogonem dotyka d = 2. Przy takim rozkładzie
`arm_d` jest bezpieczniejszy tam, gdzie `arm_sb` się sypie, a płaci dwoma epizodami przy d = 0.
**Decyzja wymaga jeszcze jednej liczby**: `arm_sb` przy d = 2 zmierzono tylko na n = 40,
a to właśnie ten punkt rozstrzyga. Dopóki go nie ma na n = 100, wybór zostaje otwarty,
a modelem na sprzęt pozostaje `arm_sb` (6.51).

⚠ Pomiar martwego czasu pochodzi z Webotsa i z zegara symulacji. Na sprzęcie trzeba go
powtórzyć w zegarze ściennym, i dopiero wtedy wiadomo, czy punkt pracy to d = 0–1 (wtedy
przewaga `arm_d` jest głównie kosmetyczna) czy d = 1–2 (wtedy jest istotna).

#### Brakujący punkt: `arm_sb` przy d = 2 na n = 100 — i sprostowanie powyższego

Powyżej napisano, że `arm_d` „dokłada rzadki tryb porażki, którego `arm_sb` przy n = 100
nie miał wcale". **To zdanie jest prawdziwe tylko przy d = 0.** Rekord 100/100 zmierzono
bez martwego czasu, a `arm_sb` przy d = 2 miał dotąd tylko n = 40 (37/40). Domierzenie
tego punktu na n = 100 odwraca wniosek.

| d = 2, n = 100 | sukcesy | kolizje śr. (med.) | czas | misuse | kontakt ze Spotem śr. |
|---|---|---|---|---|---|
| `arm_sb` | 93/100 | 30.68 (18.5) | 591 kr. (29.6 s) | 0.50 | **10.76** |
| `arm_d` | **98/100** | **18.74 (11.0)** | **420 kr. (21.0 s)** | 0.35 | **1.80** |

Pary na tych samych 100 ziarnach: sukcesy — niezgodne 2:7 na korzyść `arm_d` (p = 0.18);
**kolizje 30.68 → 18.74, pary 67:29, p < 0.0001**; **czas 591 → 420 kr., pary 67:33,
p = 0.0001**; kontakt z korpusem Spota 10.76 → 1.80, pary 16:7, p = 0.078.

**Tryb porażki przy d = 2 ma u obu modeli ten sam kształt — tylko u `arm_sb` jest częstszy
i cięższy.** Siedem przegranych epizodów `arm_sb`, każdy wyczerpał horyzont przy 1–4
wciśniętych, a **cztery z siedmiu dotykały korpusu Spota przez 134–350 kroków** (u `arm_d`:
dwie porażki, maksimum 92 kroki). Czyli nie jest tak, że randomizacja opóźnienia wprowadza
nowy tryb awarii — **ten tryb jest własnością martwego czasu, a randomizacja go tłumi.**

#### Pełny obraz i wybór modelu na sprzęt

| | `arm_sb` | `arm_d` |
|---|---|---|
| d = 0 (n=100) | **100/100**, kol. 6.98 (med. 4.0) | 98/100, **kol. 3.46 (med. 0.0)** |
| d = 1 (n=40) | 40/40, kol. 10.15 | 40/40, **kol. 5.62** |
| d = 2 (n=100) | 93/100, kol. 30.68 | **98/100**, **kol. 18.74** |

`arm_d` ma niższą kolizyjność na **każdym** punkcie krzywej (istotnie: p = 0.0002 / 0.041 /
< 0.0001), traci dwa epizody przy d = 0 i zyskuje pięć przy d = 2. Zmierzony rozkład
martwego czasu (mediana 0.48 kroku, ogon do 1.6; 6.53) leży dokładnie tam, gdzie ta wymiana
jest korzystna: punkt pracy prawie nigdy nie jest czystym d = 0, a ogon sięga d = 2.

**`arm_d` zostaje modelem na sprzęt:**
`logs/board_6dof/arm_d/checkpoints/ppo_board_98123552_steps.zip`, scena i flagi jak `arm_sb`
(`base_x_offset = −0.34`, `init_qpos` symetryczna, `--acc-limits --acc-mode scale`, h = 2000).

Dwa warunki, przy których ta decyzja wymaga powtórzenia:
- **jeśli pomiar na sprzęcie w zegarze ściennym pokaże martwy czas trwale poniżej 50 ms
  bez ogona**, punkt pracy jest czystym d = 0 i wtedy `arm_sb` z rekordem 100/100 wraca
  do gry (różnica: dwa epizody wobec o połowę mniejszej kolizyjności);
- **opóźnienie percepcji (ArUco/kamera) nie jest objęte ani pomiarem, ani treningiem** —
  wchodzi do obserwacji inną drogą niż `/joint_states` i zostaje nieodwzorowane.

#### Materiał wideo do pracy (2026-10-10)

Nagrania w `docs/video/`, wszystkie w **tej samej obwiedni, w której model mierzono**
(`--kinova-limits --acc-limits --acc-mode scale`, estop-config, korpus Spota z kamerą,
`base_x_offset = −0.34`, poza startowa, h = 2000, 1280×720 @ 20 fps, kamera `board_view`).
Skrypty: `docs/video/record_arm_d.sh`, `record_sb_d2.sh`, `record_failures.sh`,
`record_triptych.sh`. Ziarno = 1234 + numer epizodu z CSV oceny, więc **każdy epizod
w nagraniu da się odnaleźć w `logs/board_6dof/eval_2026-10-10/*.csv`**.

| plik | martwy czas | ziarna | kroki | czas |
|---|---|---|---|---|
| `model_arm_d_successes.mp4` | 0 | 1268, 1333, 1261 | 125 / 206 / 1873 | 110.2 s |
| `model_arm_d_successes_d1.mp4` | 1 krok | te same | 273 / 190 / 221 | 34.2 s |
| `model_arm_d_successes_d2.mp4` | 2 kroki | te same | 456 / 296 / 498 | 62.5 s |
| `model_arm_d_d2_robustness.mp4` | 2 kroki | 1253 | 523, **sukces 5/5** | 26.1 s |
| `model_arm_sb_d2_comparison.mp4` | 2 kroki | 1253 | 2000, **porażka 2/5** | 100.0 s |
| `model_arm_d_failures.mp4` | 0 | 1271, 1275 | 2000 / 2000, 3/5 i 2/5 | 200.0 s |

Dwie pary mają wartość dowodową. **Tryptyk d = 0/1/2 na identycznych ziarnach** pokazuje
sam wpływ martwego czasu przy zachowanej skuteczności (wszystkie trzy epizody kończą 5/5
na każdym opóźnieniu). **Para na ziarnie 1253** to ta sama scena, ten sam martwy czas
i jedna różnica — model: `arm_d` domyka zadanie w 523 krokach, `arm_sb` nie domyka go wcale
i przez 350 kroków ociera się o korpus Spota.

Liczba kroków w każdym nagraniu zgadza się z CSV oceny **co do kroku** — to kontrola, że
obwiednia nagrania nie rozjechała się z obwiednią pomiaru.

⚠ **Długi epizod nie znaczy „trudniejsza scena".** Ziarno 1261 trwa 1873 kroku przy d = 0
i 221 kroków przy d = 1, przy identycznej pozycji tablicy i kolejności przycisków. Różnicę
robi wpadnięcie trajektorii w wolną pętlę, nie trudność scenariusza. Pojedynczego epizodu
nie wolno cytować jako miary trudności.

#### Dwie poprawki narzędziowe wymuszone przez te nagrania

- **`watch_board.py` nie miał `--acc-mode` ani `--action-delay`**, więc `joint_acc_limits`
  szło w trybie `clip`. Nagranie modelu `arm_*` bez tych flag pokazuje obwiednię, w której
  ten model nigdy nie był mierzony (`clip` wobec `scale` to kolizje 7.0 wobec 14.7, 6.50).
  Flagi dodane.
- **`watch_board.py` buforował wszystkie klatki w RAM** i zapisywał je dopiero po
  zakończeniu wszystkich epizodów. Przy 1280×720 to 2.76 MB na klatkę, a `--fps 20` daje
  klatkę z każdego kroku sterowania: dwa epizody po 2000 kroków to **11 GB**, czyli OOM
  na maszynie 15 GB. Klatki idą teraz na dysk w trakcie epizodu — zużycie pamięci jest
  stałe (~1.3 GB) niezależnie od długości i liczby epizodów. **Przed tą poprawką żadne
  nagranie powyżej ~2500 klatek nie było na tej maszynie wykonalne, a przy h = 2000
  to przypadek rutynowy.**

### 6.56. Tor sprzętowy: `ros2_kortex` i wzorzec robosuite dla mostu (2026-10-15)

#### Czym sterować prawdziwym ramieniem

Przegląd repozytoriów laboratorium (wszystkie gałęzie `MASKOR/webots_ros2_spot`, repozytoria
`METEORITENMAX`, `MASKOR/robosuite_training_examples`) nie znalazł ani sterownika Kortex,
ani detekcji ArUco. Gałęzie `kinova_gen3` i `rescue_arena` korzystają z `ros2_kortex`
wyłącznie przez `kortex_description` (siatki URDF) i kopię `ros2_controllers.yaml`.
Torem sprzętowym jest więc upstreamowy `Kinovarobotics/ros2_kortex`:

- `robot_controller:=twist_controller`, temat `/twist_controller/commands`
  (`geometry_msgs/Twist`). Pod spodem `SendTwistCommand`, czyli tryb Cartesian joystick,
  w którym firmware skaluje prędkości stawów **proporcjonalnie** — ten sam tryb, w którym
  trenowano `arm_d` (`--acc-mode scale`, 6.51). Kontroler działa **wyłącznie na sprzęcie**
  (README `ros2_kortex`: brak interfejsu w mock i Gazebo).
- **Twist jest w ramie NARZĘDZIA** (`hardware_interface.cpp`: `CARTESIAN_REFERENCE_FRAME_TOOL`),
  a polityka liczy w ramie bazy (`input_ref_frame: base`). Most musi obracać v i ω przez
  R_bazy→narzędzia^T.
- `twist_limits.yaml` (0.5 m/s, 1.74 rad/s, 0.4 m/s²) **nie jest czytany nigdzie**
  w `ros2_kortex` — obowiązują limity firmware (6.37).
- Sterownik wysyła ostatni zapisany twist w każdym cyklu; timeout kontrolera
  niepotwierdzony. Most musi zerować twist przy wyjściu, wyjątku i braku nowej akcji.

#### Most z Webotsa NIE pasuje do sceny `arm_d`

`ros2_bridge/obs.py` i `policy_bridge.py` są skalibrowane pod scenę sprzed 6.42.
Wzorzec z robosuite (`training/diag_hw_reference.py`, scena `arm_d` bez szumu,
`logs/board_6dof/eval_2026-10-15/hw_reference_arm_d.json`):

| wielkość | w moście | w scenie `arm_d` |
|---|---|---|
| `BASE_IN_WORLD` | (−0.10, 0, 0.62) | **(−0.34, 0, 0.62)** |
| gniazda względem bazy, x | 0.467 / 0.5225 | **0.707 / 0.7625** |
| poza startowa | `[0, 0.65, −1.89, 0, −0.6, −1.5708]` | `[0, 1.4692, −2.2410, 3.1403, −2.0200, 3.1416]` |
| TCP startowy względem bazy | (0.4265, 0.0014, 0.0396) | (0.5488, 0.0003, 0.0243), oś narzędzia (0.993, 0, −0.119) |
| mediana `gripper_qpos` | (0.4301, −0.2016, 0.2189, 0.6243, 0.1544, 0.2708) | (0.4786, −0.2359, 0.2425, 0.5619, 0.1558, 0.1560) |

`eef_pos` w obserwacji jest bezwzględny (6.22), więc stara stała przesuwa go o 24 cm —
dokładnie ten tryb awarii zabił transfer 7DOF. Warstwy B0 i B1 (6.26–6.27) trzeba
powtórzyć dla nowej sceny, zanim polityka dostanie ramię.

#### Akcja → prędkość: robosuite jest filtrem, nie wzmocnieniem

Regresja na 2484 krokach polityki `arm_d` (6 epizodów z szumem jak w treningu):
zrealizowana prędkość TCP wobec akcji.

| oś | R² dla v = k·a | R² dla v⁺ = α·v + β·a | α | β/(1−α) |
|---|---|---|---|---|
| X | 0.204 | 0.944 | 0.907 | 0.311 m/s |
| Y | 0.049 | 0.870 | 0.926 | 0.094 m/s |
| Z | 0.208 | 0.895 | 0.901 | 0.236 m/s |
| RX | 0.706 | 0.966 | 0.744 | 0.718 rad/s |
| RY | 0.578 | 0.894 | 0.711 | 0.571 rad/s |
| RZ | 0.515 | 0.875 | 0.734 | 0.541 rad/s |

- **Translacja niemal nie zależy od bieżącej akcji** (R² 0.05–0.2); model pierwszego
  rzędu wyjaśnia 87–97 % wariancji. Stała czasowa translacji ok. 0.5 s (α ≈ 0.9 przy
  50 ms), obrotu ok. 0.16 s (α ≈ 0.73). Polityka jest nasycona w 75–80 % kroków
  translacji, a zrealizowane prędkości stoją na kapach twistu: |v| p95 = 0.50 m/s,
  |ω| p95 = 0.87 rad/s.
- **Wniosek: most nie może być stałym mnożnikiem akcja → twist.** Docelowo całe ramię
  (most + firmware) ma odtwarzać tę odpowiedź dynamiczną, nie wzmocnienie. Ile z tego
  opóźnienia doda samo firmware (twarde limity przyspieszeń, tabela 48), da się
  ustalić tylko **testem odpowiedzi skokowej na sprzęcie** (oś po osi, kilka amplitud).
  Filtr w moście dobiera się dopiero po nim — inaczej opóźnienie liczy się podwójnie.
- Test stałą akcją z pozy startowej (ten sam skrypt) nie nadaje się do kalibracji:
  ramię w 30 krokach wyjeżdża z punktu pracy i wzmocnienie zmienia się z amplitudą
  i znakiem (np. X: 0.35 przy a = +0.25, 0.008 przy a = +1).

### 6.57. Wspólny rdzeń mostu dla Webotsa i sprzętu — weryfikacja offline (2026-10-15)

Most z 6.26–6.29 był skalibrowany pod scenę sprzed 6.42 (6.56). Zamiast go łatać,
zbudowano jeden rdzeń bez ROS-a (`ros2_bridge/obs_core.py`) i dwa wyjścia
(`ros2_bridge/bridge_node.py`: `--backend servo` dla Webotsa, `--backend kortex`
dla sprzętu, `--backend dry` bez wysyłania). Logika akcja → twist jest
w `ros2_bridge/twist_out.py`.

#### Kinematykę liczy MuJoCo sceny treningowej, nie TF

Stary most składał `eef_pos`/`eef_quat` z TF i ręcznych poprawek (offset chwytu
0.1448 m, obrót 90°, reguła znaku kwaternionu). **Reguła znaku („największa składowa
ujemna”) jest fałszywa w pozie `arm_d`**: kwaternion startowy to
[0.529, 0.529, 0.469, 0.470]. Rdzeń stawia więc kąty stawów w tym samym modelu
MuJoCo, w którym trenowano, i czyta obserwacje robosuite wprost. TF robota służy
tylko do kontroli na starcie: punkt chwytu z rdzenia wobec TF (próg 5 mm, 2°).
Rozjazd oznacza inne zera lub zwroty stawów albo złą ramkę i most odmawia jazdy.

#### Rozwijanie kątów stawów ciągłych — warunek konieczny

j1, j4 i j6 są w robosuite ciągłe i się nie zawijają. W epizodach `arm_d`
(10 epizodów, 2361 kroków) **j6 leży zawsze w [3.14, 6.37], a j4 przekracza π
w 71 % kroków**. `ros2_kortex` zawija pozycje do [−π, π]
(`hardware_interface.cpp`, `wrapRadiansFromMinusPiToPi`). Bez rozwijania polityka
dostaje `joint_pos` przesunięte o 2π. `JointUnwrapper` kotwiczy gałąź przy
`init_qpos` i dalej sumuje zawinięte przyrosty.

#### Artefakt treningu odtworzony: `eef_pos` o podkrok starszy niż `joint_pos`

Po `mj_step` pozycje ciał są liczone przed całkowaniem, a `qpos` po nim. Obserwacja
treningowa ma więc `eef_pos`/`eef_quat` o jeden podkrok fizyki (2 ms) starsze niż
`joint_pos`, co przy 0.5 m/s daje ok. 1 mm. Rdzeń liczy kinematykę z q − q̇·dt.

#### Weryfikacja offline (`training/verify_obs_core.py`)

Polityka `arm_d` w `ButtonBoardEnv` (losowa tablica, bez szumu percepcji i wysokości
bazy, h = 2000). Rdzeń dostaje kąty zawinięte jak z Kortexa i prawdziwą pozę tablicy.

- **B0:** wszystkie bloki propriocepcji zgodne co do bitu (0.0). Jedyna różnica
  `target_relative_pos` ≤ 6 mm to zapadanie się grzybka przy wciskaniu — env bierze żywy
  `button_top`. Z prawdziwym zagłębieniem różnica spada do 7.7e-5 (float32).
- **Pętla zamknięta, n = 100, ziarna 3000–3099** (kryterium zapisane przed biegiem:
  strata ≥ 5 epizodów i p < 0.05 → fine-tune ze stałym chwytakiem):

| obserwacja chwytaka (reszta z rdzenia) | sukcesy | wciśnięć śr. | kroki, mediana |
|---|---|---|---|
| prawdziwy stan z symulacji | 98/100 | 4.97 | 188 |
| mediana z epizodów `arm_d` (na sprzęt) | 96/100 | 4.81 | 200 |

  Pary 4:2, McNemar p = 0.69. **Kryterium niespełnione — mediany zostają, fine-tune
  nieuzasadniony.** Wynik n = 20 (18/20 wobec 20/20, ziarna 2000–2019) się nie powtórzył.
  Zastrzeżenie: porażki z medianą to pełne zawieszenia (0–1/5), z prawdziwym chwytakiem
  częściowe (3–4/5).
- Skąd czułość na ten blok: zamknięty Robotiq 85 w robosuite ma luźne przeguby palców
  (odchylenie stawów do 0.24 rad w epizodzie), a prawdziwy zamknięty 2f-85 jest sztywny.
  Stała po resecie wypadła gorzej od mediany (16/20).

#### Test hydrauliki ROS na atrapie

Atrapa publikuje `/joint_states` z j6 = −3.1416 (jak Kortex) i statyczny TF kołnierza.
Rdzeń rozwija to do 3.1416, kontrola FK przechodzi, pętla chodzi w 20 Hz z wiekiem
`/joint_states` 2–5 ms, a twist narasta przez filtr do kap. Kontrola FK jest tu zgodna
z konstrukcji (TF atrapy policzony z tego samego modelu). Prawdziwy test: Webots.

**Webots, ten sam dzień (`--backend dry --home`):** po bazowaniu do `init_qpos` arm_d
punkt chwytu z rdzenia wobec TF Webotsa (`gen3_base_link → end_effector_link`
+ 0.1448 m) **rozjazd 0.2 mm, orientacja 0.00°**, dwa niezależne uruchomienia.
Zera i zwroty stawów, offset chwytu i obrót kołnierza (`QUAT_SITE_REL`) są zgodne
z kinematyką treningu. Webots raportuje j6 = +3.1416 (bez zawijania), wiek
`/joint_states` 0–17 ms. Na Kortexie tę samą kontrolę trzeba powtórzyć — ten sam
`kortex_description`, ale inny sterownik.

#### Wyjście `kortex` — założenia do sprawdzenia na robocie

- rama TOOL firmware = orientacja `end_effector_link` (narzędzie w Kinova Web App
  bez obrotu); przesunięcie TCP narzędzia podaje `--tool-tcp-z`, a prędkość liniowa
  jest przenoszona z punktu chwytu: v_tcp = v + ω × r;
- osobny wątek watchdoga wysyła zera, gdy pętla nie wyśle komendy przez 0.1 s,
  a przy wyjściu most wysyła serię zer;
- filtr akcja → twist ma współczynniki z robosuite (6.56). Przed jazdą z polityką
  trzeba zmierzyć odpowiedź skokową twist na sprzęcie.

### 6.58. Webots: scena `arm_d` odtworzona, pierwsza jazda polityki; tolerancja postoju (2026-10-15)

#### Prawdziwa poza tablicy w Webotsie (`ros2_bridge/webots_truth.py`)

Do wierzchów pięciu grzybków węzła `DEF estop` (`worlds/spot.wbt`, gałąź `kinova_gen3`;
wierzch = środek gniazda + 0.075 m wzdłuż lokalnej +Y) dopasowano sztywno układ gniazd
z treningu (Kabsch). Residuum pozycji **3.7 / 15.8 / 19.5 / 7.8 / 16.9 mm**, normalne
zgodne co do 0.5°. Residuum to niedokładność modelu Webotsa (por. 6.24). Ramka `odom`
w `spot_driver.py` jest prawdą z supervisora, w ramie startowej Spota (negacja x, y —
poprawne tylko dla obrotu startowego Rz(π)). Most w trybie `--board webots` przelicza
tablicę do ramy bazy ramienia przez TF w każdym kroku.

#### Postój jak w treningu

Start Spota w `worlds/spot.wbt` przeniesiono z (8.39, 0.11) pod tablicę E-stop
(lokalna zmiana w repozytorium MASKOR, nie commitowana). Pierwsza próba (−3.514, −3.89)
dała tablicę **36 mm za blisko** — Spot przy wstawaniu przesuwa się do przodu
powtarzalnie. Po kompensacji (−3.478, −3.89): tablica w ramie bazy
(0.840, −0.007, 0.027) wobec (0.84, 0, 0.02) w treningu, obrót −0.2°, dystans do btn0
0.158 m jak w treningu. Kontrola FK 0.2 mm.

#### Pierwsza jazda przez MoveIt Servo

Przyczyna braku ruchu w pierwszej próbie: pętla Servo nie liczyła (brak
`/servo_node/status`), bo `start_servo` wywołano przed gotowością węzła (ładowanie
modelu 169 s). Most woła teraz `start_servo` sam i wypisuje status Servo w każdym kroku.
Po starcie (60 kroków, btn0): dystans 0.158 → 0.099 m, `align` 7.6° → 1.0°, status OK.

Pełny przebieg 400 kroków (`servo_btn0_c.csv`, po usunięciu dryfu startowego — Servo
wznowione na stanie z poprzedniego przebiegu ściągało ramię do jego końcowej pozy; most
robi teraz `stop_servo` → bazowanie → `start_servo` i sprawdza dryf przed pętlą):
dystans 0.158 → **0.092 m w 60 krokach**, `align` 7.6° → 1.7°, potem polityka się wycofuje
i odpływa do 0.28 m, z pojedynczymi zatrzymaniami Servo na limicie stawu.

**Przyczyna: Servo realizuje ok. 13 % zadanej prędkości liniowej i ok. 5 % kątowej**
(prędkość zrealizowana z FK kątów stawów wobec wysłanego twistu, bez zależności od
opóźnienia 0–2 kroków; Webots w czasie rzeczywistym, współczynnik 1.02). To ten sam
sufit co w 6.29/6.53. Przy wzmocnieniu 0.32 polityka już w robosuite daje 0/25 (6.27),
więc **pętla zamknięta w Webotsie przez Servo nie mierzy skuteczności polityki**.
Potwierdza: Webots = test kinematyki, obserwacji, percepcji i nadzorcy — co zostało
sprawdzone (kontrola FK 0.2 mm, postój, poprawny kierunek i orientacja w pierwszych
60 krokach).

#### Tolerancja postoju w X (robosuite, `arm_d`)

Trening nie losował odległości od tablicy. `arm_d`, n = 40, ziarno 1234, h = 2000, tryb
`scale`, d = 0. Kryterium zapisane przed biegiem: sukces ≥ 37/40 i kolizje ≤ 2× wartości
przy −0.34.

| `base_x_offset` | przesunięcie | sukcesy | czas | kolizje/ep |
|---|---|---|---|---|
| −0.40 | 6 cm dalej | 20/40 | 26.7 s | 3.8 |
| −0.38 | 4 cm dalej | **34/40** | 16.5 s | 6.8 |
| −0.36 | 2 cm dalej | 38/40 | 12.0 s | 3.0 |
| **−0.34** | trening | 39/40 | 15.4 s | 3.6 |
| −0.32 | 2 cm bliżej | 40/40 | 12.0 s | 3.4 |
| −0.30 | 4 cm bliżej | 38/40 | 11.2 s | 6.1 |
| −0.28 | 6 cm bliżej | 38/40 | 12.2 s | **34.9** |

**Tolerancja: od 2 cm dalej do 4 cm bliżej.** Asymetrycznie: dalej kończy się zasięg
(skuteczność spada), bliżej rośnie kolizyjność. Przy n = 40 punkty graniczne (−0.38, −0.30)
są niepewne. **Na sprzęcie Spot ma parkować w tym oknie, z odchyleniem raczej w stronę
tablicy niż od niej.** Postój w Webotsie bez kompensacji (−0.304) leżał na krawędzi okna.
Tolerancja odchylenia (yaw) postoju pozostaje niezmierzona — env nie ma tego parametru.

### 6.59. ArUco na kamerze nadgarstkowej w Webotsie (2026-10-15)

**Znacznik:** DICT_4X4_50, id 0, czarne pole 48 mm na płytce 64 mm (tekstura 512 px,
komórka 64 px), węzeł `DEF aruco_estop` w `worlds/spot.wbt` (lokalnie, nie commit), 12 cm
nad środkiem krzyża, 5 mm przed ścianą, przodem do robota.

**Łańcuch** (`ros2_bridge/aruco_board.py`): T_baza←tablica = TF(baza←kołnierz) ·
T_kołnierz←kamera · PnP(kamera←znacznik) · T_tablica←znacznik⁻¹.

- **Ekstrynsyka kamery z protu, nie z URDF.** Rama optyczna `kinova_color` = kołnierz
  obrócony o 180° wokół Z, przesunięta o (0.02, 0.07, 0.01) m. TF `kinova_color` z URDF
  Webotsa odbiega o ok. 2.4 cm i ma kąty −1.56 zamiast −π/2. Na sprzęcie: kalibracja
  modułu Vision Kinovy.
- **Niejednoznaczność PnP płaskiego znacznika.** Test syntetyczny (bez szumu): IPPE
  zwrócił rozwiązanie z błędem 28° przy reprojekcji 0.8 px. Detektor bierze kandydatów
  z IPPE i z solvera iteracyjnego, odrzuca te, w których tablica nie stoi przodem do
  robota (> 60° od −x bazy), i wybiera najmniejszy błąd reprojekcji. Przy szumie 0.2 px
  na narożnikach: najgorszy błąd orientacji z jednej klatki 2.8°, bez przeskoków.
- **Pułapki Webotsa:** `setup.py` instaluje `worlds/tags/*.png` spłaszczone do
  `install/.../worlds/`, więc URL tekstury ma być bez `tags/`, a nowy plik wymaga
  przebudowy (albo dowiązania). Overlay kamery jest czarny, dopóki nikt nie subskrybuje
  obrazu — `webots_ros2` włącza kamerę na żądanie. Kadr jest obrócony o 90° (góra świata
  po lewej), co przy symetrycznym krzyżu wygląda jak ucięty kadr.

**Wynik w pozie startowej `arm_d`** (`aruco_probe.py --frames 30 --truth webots`):

| | błąd ArUco | szum percepcji w treningu |
|---|---|---|
| środek krzyża | 1.1 mm (x +0.8, y −0.2, z +0.8) | bias ±15 mm |
| orientacja tablicy | 0.88° | 2.9° (0.05 rad) |
| grzybki | 1.4 / 3.3 / 1.4 / 2.2 / 2.6 mm | ±15 mm |

Błąd reprojekcji 0.15 px, rozrzut między klatkami zerowy (render bez szumu). Na sprzęcie
dojdą szum sensora, rozmycie i oświetlenie — **powtórzyć pomiar rozrzutu na stojącym
ramieniu**, zanim poza z ArUco trafi do polityki. Kamera nadgarstkowa z pozy startowej
widzi znacznik i górną część tablicy; dolne gniazda są poza kadrem, co nie przeszkadza,
bo układ gniazd liczy się z pozy znacznika.

**Most z pozą z percepcji (`bridge_node.py --board aruco`).** Po bazowaniu most mierzy
pozę tablicy z 20 klatek na stojącym ramieniu, uśrednia ją i trzyma stałą przez cały
przebieg — jak w treningu, gdzie poza tablicy jest stała na epizod. Z `--compare-truth`
(tylko Webots) porównuje pozę, obserwację i akcję z wariantem liczonym z prawdy.
Wynik w pozie startowej `arm_d`:

| cel | max różnica obs | `target_relative_pos` | `align` | max różnica akcji |
|---|---|---|---|---|
| btn0 | 0.014 | 2.0 mm | 0.31° | 0.000 |
| btn1 | 0.014 | 2.8 mm | 0.82° | 0.039 |
| btn2 | 0.009 | 1.0 mm | 0.39° | 0.000 |
| btn3 | 0.013 | 1.5 mm | 0.77° | 0.000 |
| btn4 | 0.011 | 1.6 mm | 0.25° | 0.031 |

Akcja polityki z pozą z ArUco różni się od akcji z prawdą najwyżej o 0.039 (w skali
[−1, 1]); dla trzech celów jest identyczna, bo akcje są nasycone. **Łańcuch
kamera → ArUco → poza tablicy → obserwacja → polityka jest domknięty w Webotsie.**
Na sprzęcie do uzupełnienia: ekstrynsyka kamery (`--cam-extrinsic`, dziś tylko `webots`),
tematy kamery w profilu `kortex` (domyślne `kinova_vision`, do sprawdzenia), położenie
znacznika na prawdziwej tablicy (`P_BOARD_MARKER`, `R_BOARD_MARKER`) — zmierzyć po
przyklejeniu.

### 6.60. Pętla zamknięta w Webotsie przez tor jakobianowy — stan na 2026-10-15

**Tor wykonawczy (`bridge_node.py --backend ik`).** Prędkość punktu chwytu z filtra
`ActionToTwist` → przyrost kątów z jakobianu modelu treningu (DLS, `ObsCore.joint_step`,
zgodność offline co do 0.2 mm i 0.03°) → poza zadana całkowana w moście → `JointTrajectory`
trzypunktowa. Odrzucone po drodze: KDL z MoveIt (ignoruje ziarno, losowo oddaje gałąź
z przerzuconym nadgarstkiem albo j1 + π), punkt trajektorii z prędkością (JTC w Humble
odrzuca niezerową prędkość końcową), mnożnik wyprzedzenia (rozhuśtuje pętlę).

**Przyczyna „sufitu” Webotsa.** Silniki ramienia w `Gen36dofWithRobotiq2f140.proto` nie
mają `controlPID`, więc Webots używa P = 10 (τ = 0.1 s). Odpowiedź na komendę 0.05 s:
90 % po 0.27 s. Przy każdej metodzie wysyłania (Servo, jeden punkt, strumień) realizacja
wynosiła ok. 14 %. **Po ustawieniu P = 40** (lokalnie, kopia `.przed_pid`): 90 % po 0.096 s,
a realizacja zadanej prędkości w pętli **1.00 translacji i 0.80 obrotu**. To najpewniej
także pierwotna przyczyna sufitu B2 z 6.29/6.53.

**Bazowanie.** Prosta interpolacja w stawach z pozy startowej Webotsa (j4 ≈ 0 → π)
prowadzi przez samokolizję — ramię weszło samo w siebie. `--home-safe` planuje drogę
(rozprostuj → obróć nadgarstek → poza startowa) i sprawdza ją kolizyjnie w modelu
treningu przed wysłaniem. Poza startowa Webotsa jest już w kolizji w modelu treningu
(inny chwytak), więc kolizje są dopuszczone tylko przy odjeździe z niej.

**Takt.** Webots chodzi 0.70 czasu rzeczywistego; pętla jest taktowana zegarem
symulacji (`/clock`), kamera odłączana po pomiarze ArUco.

**Wynik: pętla się NIE domyka.** btn0 pojedynczo: zbliżenia do 0.06–0.08 m i odjazdy.
W robosuite ta sama polityka też „pompuje” (0.16 → 0.23 → 0.13 → 0.04 → 0.15 → … → wciśnięcie
w kroku 63), więc wzór jest typowy, ale w Webotsie przycisk nie ma fizyki i cel się nie
przełącza. Sekwencja 2 → 1 → 4 → 0 → 3 z kryterium dotyku 6.5 cm: **0/5**, ramię odpływa
(mediana dystansu 0.37–0.61 m, `align` 40–60°). Nierozdzielone przyczyny: chwytak 2f-140
(dłuższy i szerszy niż 85 z treningu) zahaczający o puszki gniazd, brak sprężyny przycisku,
martwy czas Webotsa (~50 ms + filtr), obrót realizowany w 80 %. **Webots nadal nie mierzy
skuteczności polityki** — sprawdzone w nim: kinematyka (0.2 mm), obserwacja (bit w bit
offline), ArUco (1.1 mm), postój, poprawny kierunek pierwszego dojazdu.

### 6.61. Detekcja wciśnięcia z geometrii punktu chwytu — WYNIK NEGATYWNY (2026-10-15)

Na sprzęcie nadzorca nie zna stanu przycisku. Sprawdzone kryterium (`training/eval_press_detector.py`,
30 epizodów `arm_d`, scena z treningu, 150 aktywacji): wciśnięcie = punkt chwytu za płaszczyzną
niewciśniętego wierzchu grzybka o ≥ próg, odchylenie boczne < r, chwytak w osi (align < a_max).

**Najlepszy wariant łapie 32/150 aktywacji** (próg −10 mm, r 25 mm, align 35°), fałszywych alarmów
zero. Przyczyna — poza chwytaka w chwili aktywacji (p5 / mediana / p95):

| | p5 | mediana | p95 |
|---|---|---|---|
| głębokość punktu chwytu za wierzchem | −25.6 mm | −6.7 mm | +12.9 mm |
| odchylenie boczne od osi grzybka | 9.9 mm | 29.9 mm | 71.0 mm |
| kąt chwytaka do osi wciskania | 9° | 49° | 65° |

**Polityka wciska bokiem palców, pod kątem** — punkt chwytu i oś chwytaka nie mówią, czy grzybek
jest wciśnięty. Ten sam wniosek co dla stylu v2.3 (rozdz. 5.2). Kandydat do sprawdzenia: wirtualny
przycisk — penetracja całej geometrii chwytaka (palce, opuszki, korpus) w niewciśnięty grzybek
z pozy ArUco, liczona w modelu MuJoCo mostu.

### 6.62. Elementy brakujące przed pierwszą sesją: przełączanie kontrolerów, test skokowy, wirtualna ściana, deadman (2026-10-19)

**Przełączanie kontrolerów** (`Bridge.use_controller`). JTC (bazowanie) i `twist_controller`
(jazda) piszą do tych samych interfejsów stawów, więc aktywny jest tylko jeden. Most w trybie
`kortex`: przed bazowaniem aktywuje JTC, po kontroli FK przełącza na twist, przy wyjściu
(także po błędzie) wysyła zera i wraca na JTC, który przy aktywacji trzyma bieżącą pozę.
Serwisy `controller_manager`: `list_controllers`, `switch_controller` (STRICT).

**Test skokowy** (`--step-test`, logika w `ros2_bridge/step_test.py`). Impulsy twistu ±A
na każdej osi (0.05 m/s, 0.2 rad/s, 0.8 s), zapis `/joint_states` z własnymi znacznikami czasu,
prędkość punktu chwytu z FK. Dla każdej osi model pierwszego rzędu z martwym czasem:
L i τ z czasów 10 % i 63 % odpowiedzi (sam próg 10 % zawyżał L o 0.105·τ), K z końcówki
impulsu. Nowy filtr mostu: τ_most = τ_robosuite − τ_ramię, β tak, by wzmocnienie łańcucha
(filtr · ramię) równało się robosuite. Martwego czasu filtr nie usunie — raportowany wobec
budżetu polityki (1 krok prawie bez kosztu, 2 z kosztem, 3 źle). Wynik do JSON, wczytywany
flagą `--filter-json`.

**Atrapa `ros2_kortex`** (`ros2_bridge/mock_kortex.py`): kąty zawijane do ±π, TF, twist w
ramie TOOL trzymający ostatnią komendę, zadane L, τ, K, JTC, `controller_manager`, limity
stawów z modelu treningu. Wyniki na atrapie (L 40 ms, τ 60 ms, K 0.95):

- test skokowy odtwarza L 36–47 ms, τ 50–56 ms, K 0.93–0.95 na wszystkich 6 osiach;
  dodatnie wzmocnienie na każdej osi potwierdza obrót do ramy TOOL i przeniesienie TCP;
- przełączanie JTC → twist → JTC działa; rozwijanie kątów: j6 −3.1416 → 3.1416, FK 0.0 mm;
- polityka na atrapie zachowuje się poza rozkładem (atrapa nie ma dynamiki OSC, a przy
  wyprostowanym łokciu przeliczenie prędkości na stawy traci dokładność) — atrapa sprawdza
  logikę mostu, nie skuteczność.

**Wirtualna ściana** (`ros2_bridge/safety.py`). W ramie tablicy: punkt chwytu nie głębiej niż
−15 mm przed płaszczyzną tylnej ściany, pudełko ±500 mm w Y i Z, bez granicy od strony Spota. Prędkość
w stronę granicy ograniczona do (odległość do granicy) / 0.25 s, za granicą o ponad 20 mm —
zatrzymanie jazdy. Na symulowanym ramieniu z opóźnieniem (L 40 ms, τ 60 ms, 0.5 m/s na ścianę)
przekroczenie 6 mm; bez hamowania ~5 cm.

Parametry wzięte z pomiaru, po nieudanej pierwszej próbie. Kryterium zapisane przed biegiem
(`training/check_wall_robosuite.py`, `arm_d` w robosuite z prawdziwą tablicą, 40 par ziaren):
ściana nie zabiera więcej niż 2/40 sukcesów i nie zatrzymuje żadnego epizodu.

| ściana | bez ściany | ze ścianą | zatrzymania | wynik |
|---|---|---|---|---|
| 2 cm za najgłębszym wierzchem grzybka, pudełko ±250 mm | 39/40 | 33/40 | 7 | **oblane** |
| −15 mm przed tylną ścianą, pudełko ±350 mm, tył −330 mm, hamowanie 0.25 s | 39/40 | 36/40 | 3 (wszystkie: tył) | **oblane** |
| jw., bez granicy od strony Spota, pudełko ±500 mm | 39/40 | 36/40 | 3 (bok, góra/dół) | **oblane** |

**Wniosek: przy fizycznej tablicy ściana przeszkadza i nie jest potrzebna.** W trzech
zatrzymanych epizodach hamowanie zaczyna ograniczać prędkość kilka centymetrów przed granicą,
czyli tam, gdzie polityka normalnie dociska; wybita z rytmu odpływa do −600 mm w stronę Spota
i 520 mm w bok, gdzie zatrzymuje ją pudełko. Bez ściany te same ziarna kończą się sukcesem
w 161–314 krokach. Granica od strony Spota została usunięta (korpus Spota jest w teście
fizycznie, jak w treningu — ściana ma zastępować tylko brakującą tablicę), ale to nie ona
była przyczyną. **Ściana zostaje wyłącznie na test „w powietrzu”** (bez tablicy nic innego
nie zatrzyma ramienia; skuteczności tam się nie mierzy). **Przy prawdziwej tablicy: `--no-wall`.**

Dlaczego pierwsza próba oblała: przy prawdziwej tablicy punkt chwytu wchodzi do 56 mm za
najgłębszy wierzch grzybka (palce w przerwach między ramionami krzyża), do −21 mm przed tylną
ścianą (p99.9 −26.5 mm), bocznie do 263 mm w Y i 318 mm w Z (30 epizodów `arm_d`).

**Deadman** (`ros2_bridge/deadman.py`). Watchdog mostu żyje w jego procesie. Na atrapie, po
`kill -9` mostu w trakcie jazdy, ramię przejechało do 0.9 rad w 2 s — `twist_controller`
trzymał ostatnią komendę. Osobny proces czuwa nad sygnałem `/arm_d_bridge/heartbeat`, który
most publikuje przy każdej komendzie; po 150 ms ciszy wysyła zerowy twist i przełącza na JTC.
Z deadmanem: ruch 0.0 rad, reakcja po 154 ms. Deadman nie obserwuje tematu twistu —
widziałby własne zera jako znak życia.

### 6.63. Operator jako detektor wciśnięcia (2026-10-19)

Automatyczna detekcja wciśnięcia nie istnieje: geometria punktu chwytu trafia 32/150 aktywacji
(6.61), a reguły siłowe zawiodły już dla v2.3 (5.2). Zatrzask E-stopu jest mechaniczny i widoczny
gołym okiem, dlatego na pierwszych sesjach z tablicą cel przełącza operator
(`ros2_bridge/operator_input.py`, flaga `--operator` mostu, razem z `--sequence`):

| klawisz (+ Enter) | znaczenie | skutek |
|---|---|---|
| Enter / `w` | grzybek zatrzaśnięty | następny cel, w CSV `pressed` |
| `n` | cel nieudany | następny cel, w CSV `skipped` |
| `q` | stop | zerowy twist, koniec pętli, powrót na JTC |

Wejście czyta osobny wątek (linie ze stdin, więc działa też przez ssh); pętla 20 Hz odbiera
zdarzenia nieblokująco. W trybie operatora kryterium odległości (`--reach-tol`) i limit kroków
(`--max-steps-per-target`) tylko wypisują podpowiedź — nie przełączają celu. Kolumna `operator`
w `--log-csv` zapisuje krok zdarzenia: to pierwsze dane z rzeczywistymi chwilami wciśnięć, na
których można stroić detektor automatyczny (kandydat: wirtualny przycisk w modelu MuJoCo mostu).

Test na atrapie (`mock_kortex`, sekwencja 0–4, klawisze podawane skryptem: Enter, nieznany
klawisz, `n`, `w`, `q`): wszystkie zdarzenia obsłużone w kroku nadejścia, nieznany klawisz
odrzucony z podpowiedzią, po `q` zera i powrót na `joint_trajectory_controller`.

Ograniczenie: w treningu cel zmieniał się w tym samym kroku, w którym przycisk się aktywował.
Reakcja operatora (ok. 0.3–1 s, czyli 6–20 kroków) oznacza, że polityka przez ten czas dalej
napiera na zatrzaśnięty grzybek — stan, którego w treningu nie widziała. Opóźnienie reakcji da
się odczytać z nagrania wideo zestawionego z CSV.

### 6.64. Most na sterowniku `ros2_kortex` z atrapą sprzętu i podział kodu mostu (2026-10-23 – 2026-10-27)

**Próba z `kortex_bringup` (`use_fake_hardware:=true`, `dof:=6`, `gripper:=robotiq_2f_85`).**
Pakiety z apt (`kortex_bringup`/`kortex_driver` 0.2.3) uruchamiają się dopiero po poprawce
niezgodności wersji: `kortex_description` 0.2.3 przekazuje makru chwytaka parametr
`isaac_joint_commands`, którego `robotiq_description` 0.0.1 nie deklaruje (xacro:
`Invalid parameter`). Obejściem jest nakładka z kopią `robotiq_description`, w której makro
2F-85 deklaruje oba parametry, umieszczona na początku `AMENT_PREFIX_PATH` (README).
Wynik: JTC aktywny, `twist_controller` załadowany i nieaktywny, `/joint_states` w kolejności
dowolnej i ze stawami chwytaka (most mapuje po nazwach). **FK rdzenia wobec URDF Kortexa:
0.2 mm, 0.00° w pozie zerowej i startowej `arm_d`.** Przełączenie na `twist_controller`
atrapa odrzuca („prepare command mode switch was rejected”) — zgodnie z dokumentacją
`ros2_kortex` interfejs twist istnieje tylko na sprzęcie; most kończy wtedy pracę czysto na JTC.

Próba ujawniła błąd: `--home-safe` bez `--home` pomijał bazowanie, a wszystkie komendy sesji
w README podawały tylko `--home-safe` — test skokowy i polityka ruszyłyby z dowolnej pozy.
Obecnie `--home-safe` włącza bazowanie.

**Podział kodu.** `bridge_node.py` (870 linii, cztery backendy w jednej klasie) rozdzielono:

| katalog | zawartość |
|---|---|
| `core/` | moduły bez ROS: `obs_core`, `twist_out`, `step_test`, `safety`, `operator_input`, `aruco_board`, `webots_truth` (logika bez zmian) |
| `robots/` | `base.py` — wspólna strona ROS (stawy, TF, bazowanie przez JTC, heartbeat, watchdog; zarazem backend `dry`), `kortex.py`, `servo.py`, `ik.py` — każdy dodaje tylko wyjście i haki startu/końca |
| `board.py` | źródła pozy tablicy (`nominal`, `x,y,z`, ArUco) |
| `bridge_node.py` | CLI, bramki startowe, pętla 20 Hz, test skokowy |
| `tools/` | `deadman`, `mock_kortex`, `diag_latency`, `aruco_probe`, `record_demo` |

Regresja na atrapie (`mock_kortex`, L 40 ms, τ 60 ms, K 0.95): test skokowy przed i po
podziale, naprzemiennie — mediany martwego czasu 43/51/52 ms wobec 51/48/51 ms (rozrzut między
biegami, nie zmiana), K 0.95 na wszystkich osiach; bieg polityki 120 kroków z tym samym filtrem —
odległość chwytaka od celu zgodna do 1.5 mm na całym biegu. `verify_obs_core.py`: bloki
obserwacji identyczne jak przed podziałem. Backendy `servo` i `ik` sprawdzone tylko
importem i kompilacją (Webots nieuruchamiany).

### 6.65. Rekonesans w labie: chwytak 2F-140, TCP, limity, stan ROS (2026-10-29)

Odczyt z Web App Kinovy (`192.168.50.9`) i eksport Monitoringu (bez ruchu ramienia z mostu).

**Konfiguracja ramienia.** Gen3 Ultra Lightweight, 6 DOF, spherical wrist, bez hamulców,
moduł wizyjny L53 (kolor 640×480, 30 fps), firmware bazy 2.5.2-1. **Chwytak: Robotiq 2F-140**,
a nie 2F-85, jak przyjęto na podstawie pierwotnej informacji. Model Webots MASKOR (2F-140) jest
zgodny ze sprzętem; scena treningowa robosuite (`Robotiq85Gripper`) nie jest. Narzędzie
w Web App: transformacja TCP Z = 0.2 m, masa 1.025 kg, środek masy Z = 0.073 m.

**Różnica geometrii w robosuite** (scena `arm_d`, chwytak zamknięty, układ dłoni):

| | Robotiq85Gripper | Robotiq140Gripper |
|---|---|---|
| `grip_site` wzdłuż osi Z dłoni | 0.145 m | 0.2075 m |
| stawy chwytaka w obserwacji | 6 | 6 |
| rozmiar obserwacji (część robota) | bez zmian | bez zmian |

Punkt chwytu 2F-140 leży o ok. 62 mm dalej od kołnierza. Polityka `arm_d` sterowana
bez zmian doprowadziłaby punkt chwytu 2F-85 do grzybka, a rzeczywiste palce weszłyby ok. 6 cm
w tablicę. **`arm_d` nie nadaje się do uruchomienia z 2F-140 bez dostosowania.** Wymiar
obserwacji się nie zmienia, więc możliwe jest dotrenowanie `arm_d` w scenie z
`Robotiq140Gripper`. Przed tym należy przepuścić `arm_d` przez nową scenę
i zmierzyć, co się psuje. Do sprawdzenia w kodzie: bramka palca (`important_geoms` 2F-140),
mediany stawów chwytaka w `obs_core`, kolizje dłuższego chwytaka z korpusem Spota w pozie
startowej, `GRIP_OFFSET` mostu.

**FK rdzenia wobec pozy z kontrolera** (jeden zrzut, ramię nieruchome, stawy
359.78/254.749/210.851/359.408/299.516/90.332°): punkt Kinovy względem kołnierza z FK rdzenia
to (5.4, −5.8, 203.1) mm w układzie kołnierza, przy TCP 200 mm; osie Z narzędzia różnią się
o 0.59°. Łącznie ok. 8 mm, czyli powyżej bramki startowej mostu (5 mm / 2°), jeśli most
porówna FK z pozą raportowaną przez kontroler. Wobec URDF Kortexa różnica wynosiła 0.2 mm (6.64),
więc rozbieżność dotyczy modelu nominalnego wobec kontrolera. Jeden zrzut nie wystarcza do
wniosku; potrzebne kilka póz. Odchyłka 3 mm wzdłuż Z jest zgodna z offsetem 0.203 m
w `kortex_ros2_python`. Rama narzędzia Kinovy jest obrócona o 180° wokół Z względem
`grip_site` robosuite (konwencja, nie błąd).

**Limity prędkości** (Speed Limits → Advanced, tryb *Angular Joystick*): prędkości stawów
50°/s (0.873 rad/s), przyspieszenia 57.3°/s² (1 rad/s²) dla stawów 1–3 i 572.96°/s² (10 rad/s²)
dla 4–6. Trening `arm_d`: 1.39/1.22 rad/s i 5.2/10 rad/s² × [0.6, 1.4]. Odczytano tylko tryb
stawowy; limity trybu twist (którego używa most) pozostają do odczytu. Jeśli w trybie twist
obowiązuje 1 rad/s² dla stawów 1–3, dynamika jest 3–5 razy wolniejsza niż w treningu.

Tryby kartezjańskie (drugi odczyt): *Cartesian Joystick* 0.2 m/s i 20°/s (0.349 rad/s), stawy
50°/s, bez pola przyspieszeń; *Cartesian Trajectory* 0.1 m/s; *Cartesian Waypoint Trajectory*
0.1 m/s i 20°/s. Trening: kapy narzędzia 0.5 m/s i 0.8727 rad/s. Jeśli komendy twist podlegają
limitom *Cartesian Joystick* (do potwierdzenia), kontroler obcina prędkość do 40 % kap
treningowych w obu składowych. Przycisk „SET MAX” wskazuje, że są to wartości ustawione przez
lab, a nie maksimum sprzętu. Wpływ zależy od tego, jak często polityka przekracza 0.2 m/s
i 20°/s; rozkład prędkości komend da się zmierzyć w symulacji.

**Pomiar tablicy (Omniboard w labie, taśma).** Porównanie ze sceną `arm_d` (rola tablicy 45°,
ścianka czołowa 8 cm od ściany):

| wielkość | pomiar | symulacja |
|---|---|---|
| wysokość środka przycisku środkowego nad podłogą | 65.5 cm | 64.0 cm (świat z = 0) |
| szczyt grzybka środkowego od ściany | ok. 16.5 cm | 13.3 cm |
| szczyt grzybka bocznego od ściany | 10.5 cm | 7.75 cm |
| odległość boczny–środkowy | 17 cm (punkty pomiaru niepewne) | 15.5 cm (szczyt–szczyt) |
| → różnica głębokości szczytów | 6.0 cm | 5.55 cm |
| wysokość grzybka | 3.0 cm | 5.3 cm (szczyt nad ścianką) |
| wysunięcie przy pełnym wciśnięciu | 2.4 cm (skok 6 mm) | skok 6 mm (`x_stroke`) |
| wysunięcie po zatrzaśnięciu | 2.5 cm (5 mm poniżej spoczynku) | zatrzask na pełnym skoku |
| kąt ścianek bocznych | 45° (wydruk modelu MASKOR) | 45° |

Skok i zatrzask są zgodne z profilem E-stopu (6 mm, aktywacja 5.9 mm). Szczyty grzybków leżą
o ok. 3.2 cm (środkowy) i 2.75 cm (boczne) dalej od ściany niż w symulacji; przesunięcie całej
tablicy wzdłuż normalnej kompensuje odległość postoju Spota (kształt: niżej). Niezmierzona pozostaje wysokość
podstawy ramienia na Spocie nad podłogą (w symulacji 0.62 m z TF Webots, czyli 2 cm poniżej
środka tablicy; przy 65.5 cm odpowiada temu podstawa na ok. 63.5 cm). Tolerancja treningowa wysokości: ±3 cm (`base_z_noise`).

**Zdjęcie tablicy (`PXL_20261029_102156184.jpg`).** Tablica to wydruk Omniboardu z modelu
MASKOR (ten sam, co w robosuite i Webots), z przykręconymi puszkami E-stop (żółta pokrywa,
puszka 6.5 × 6.5 cm, wysokość 5 cm, grzybek 3 cm). Puszka środkowa leży na ściance czołowej, cztery pozostałe na ściankach
bocznych pod 45°; układ ukośny jak w scenie (rola 45°). Różnica względem symulacji: grzybek nie
siedzi bezpośrednio na ściance, lecz na puszce, co odsuwa szczyt wzdłuż normalnej. Z pomiarów:
środkowy +3.2 cm, boczne +2.75 cm wzdłuż osi ściany, czyli ok. +3.9 cm wzdłuż ich normalnych
(2.75 / cos 45°). Obie wartości opisuje w przybliżeniu jedno przesunięcie szczytów o 3–4 cm
wzdłuż normalnych (rozbieżność 0.7 cm mieści się w dokładności pomiaru taśmą). Z wymiarów puszki
szczyt grzybka leży 5 + 3 = 8 cm nad ścianką (symulacja 5.3 cm); model przewiduje wtedy szczyt
środkowy 16.0 cm i boczne 9.7 cm od ściany wobec zmierzonych 16.5 i 10.5 cm. Do modelu sceny:
szczyt grzybka 8 cm nad ścianką oraz geometria kolizyjna puszek
(szersze niż podstawy przycisków w modelu), istotna dla kolizji chwytaka z sąsiednimi puszkami.

**Wymiary tablicy w labie** (konstrukcja z drewna malowana na czarno, nie wydruk; pomiar taśmą).
Zmierzono: długość ramienia przy ścianie 13 cm i przy ściance przedniej 4.5 cm (od wcięcia
między ramionami do końca), grubość 8.4 cm, rozpiętość ramion 30–30.5 cm, odległość od
najniższego punktu tablicy do dołu puszki środkowej ok. 8.5 cm, szerokość ramienia 3.5–3.8 cm.
Bryła wyliczona z tych pomiarów (szerokość 3.65 cm):

| wielkość | lab | `Omniboard.stl` | scena (`BUTTON_FACES`) |
|---|---|---|---|
| szerokość ramienia | 3.5–3.8 cm | 8 cm | – |
| koniec ramienia przy ścianie (od środka) | 14.8 cm | 16 cm | – |
| koniec ramienia na ściance przedniej | 6.3 cm | 8 cm | – |
| grubość | 8.4 cm | 8 cm | 8 cm |
| kąt skosu | 44.7° | 45° | 45° |
| środek skosu w płaszczyźnie ściany | 10.6 cm | 12 cm | 10.7 cm |
| rozpiętość ramion | 29.7 cm (zmierzono 30–30.5) | 32 cm | – |
| szczyt grzybka środkowego od ściany (+8 cm puszka z grzybkiem) | 16.4 cm (zmierzono 16.5) | – | 13.3 cm |
| szczyt grzybka bocznego od ściany | 9.9 cm (zmierzono 10.5) | – | 7.75 cm |
| najniższy punkt tablicy → dół puszki środkowej | 8.5 cm (zmierzono 8.5) | – | – |

Pozycje przycisków w scenie (promień 10.7 cm) zgadzają się z realną tablicą do 1 mm; siatka
STL (12 cm) nie, a podstawa przycisku bocznego jest w niej wpuszczona ok. 9 mm w skos. Kolizja
tablicy w scenie to otoczka wypukła siatki, wypełniająca przestrzeń między ramionami; realna
tablica (ramiona 3.65 cm) jest tam pusta, więc model jest zachowawczy. Jedyna istotna różnica
tablicy: szczyt grzybka 8 cm nad ścianką zamiast 5.3 cm. Model przycisku w scenie ma już
obudowę 66 × 66 mm (wysokość 40 mm), więc różnica dotyczy wysokości, nie obecności puszki.

### 6.66. Scena sprzętowa: chwytak 2F-140 i puszki z labu; `arm_d` w nowej scenie (2026-10-29)

**Zmiany w kodzie** (domyślnie bez zmian, scena `arm_d` odtwarza się jak dotąd):
- `my_assets/objects/xml/button_lab.xml`: obudowa 65 × 65 × 50 mm, szczyt grzybka 80 mm nad
  ścianką (wymiary z 6.65); staw, grzybek, sity i profil E-stopu jak w `button.xml`;
- `ButtonBoardEnv(button_xml=...)`, `ButtonObject(xml=...)`;
- `train_board.py`: klucze configu `gripper` (np. `Robotiq140Gripper`) i `button_xml`;
- `compare_models.py`: flagi `--gripper`, `--button-xml`.

Kontrola sceny (poza `arm_d`, bez szumów tablicy): szczyty grzybków 80 mm nad ścianką, środkowy
16.0 cm i boczne 9.7 cm od ściany (pomiar 16.5 / 10.5 cm; tablica w scenie ma 8 cm grubości
wobec 8.4 cm). Obserwacja bez zmian (60 + 60), bramka palca znajduje 8 geometrii palców 2F-140,
chwytak się zamyka (`action[-1] = 1` zamyka oba modele), w pozie startowej brak kontaktów
z tablicą i Spotem. Punkt chwytu 2F-140 startuje 7 cm od szczytu środkowego grzybka (2F-85: 16 cm).

**`arm_d` w nowej scenie** (test dymny n=20, ziarna 1234–1253, h=2000, scena `arm_d`:
`--kinova-limits --acc-limits --acc-mode scale --action-delay 0`, profil E-stopu `hw`, Spot,
kamera, `base_x_offset −0.34`, poza startowa `arm_d`):

| scena | sukces | czas do sukcesu | epizody z kolizją | kroki kolizji / ep | kontakt ze Spotem |
|---|---|---|---|---|---|
| 2F-85 + `button.xml` (bazowa) | 20/20 | 321 | 10/20 | 2.0 | 0/20 |
| 2F-85 + `button_lab.xml` | 20/20 | 257 | 10/20 | 1.4 | 0/20 |
| 2F-140 + `button.xml` | 20/20 | 762 | 20/20 | 103.8 | 9/20 |
| **2F-140 + `button_lab.xml` (lab)** | **20/20** | **514** | **20/20** | **35.3** | **8/20** |

Puszki same niczego nie pogarszają. Pogorszenie pochodzi od chwytaka: kroki kolizji z tablicą
rosną 18-krotnie (35.3 wobec 2.0), pojawia się kontakt ze Spotem, czas rośnie 1.6 raza. Sukces
utrzymuje się, bo obserwacja jest względna (cel minus punkt chwytu), ale kontakt z tablicą
w co drugim kroku podejścia jest na sprzęcie nie do przyjęcia. n=20 to test dymny, lecz różnica
(20/20 wobec 10/20 epizodów z kolizją, 35 wobec 2 kroków) wykracza daleko poza rozrzut.
Wniosek: dotrenowanie w scenie sprzętowej (2F-140 + `button_lab.xml`), z pomiarem kolizji jako
kryterium. Przed treningiem do rozważenia poza startowa (chwytak startuje bliżej tablicy).
Po stronie mostu do dostosowania: `GRIP_OFFSET` (0.1448 → 0.2075 m) i mediany stawów chwytaka
w `obs_core` (obecnie z epizodów 2F-85).

**Limity twist.** `ros2_bridge/tools/kortex_limits.py`: odczyt przez Kortex API (bez ruchu)
limitów twardych, miękkich dla każdego trybu sterowania i, z `--watch`, aktywnego trybu oraz
prędkości narzędzia, gdy ramieniem steruje operator. Tryb `CARTESIAN_JOYSTICK` podczas ruchu
twist i nasycenie prędkości na 0.2 m/s potwierdzą, że limit z Web App obowiązuje most.
Narzędzie sprawdzone tylko kompilacją (brak `kortex_api` poza komputerem labu).

### 6.67. `arm_d` przy limitach prędkości z Web App labu (2026-11-03)

Pytanie: czy `arm_d` działa, jeśli kontroler ogranicza twist do wartości trybu *Cartesian
Joystick* z Web App (0.2 m/s, 20°/s = 0.349 rad/s, stawy 50°/s = 0.873 rad/s; 6.65). Kryterium
zapisane przed biegiem: sukces i czas wobec sceny sprzętowej z kapami treningowymi. Nowe flagi
`compare_models.py`: `--twist-limits LIN,ANG` i `--joint-vel` (oba z `--kinova-limits`).
Scena sprzętowa (6.66), n=20, ziarna 1234–1253, h=2000, d=0, pozostałe flagi jak w 6.66:

| kapy | sukces | czas do sukcesu | kroki kolizji / ep | kontakt ze Spotem | wciśnięte w porażkach (0..4) |
|---|---|---|---|---|---|
| treningowe 0.5 m/s, 0.8727 rad/s | 20/20 | 514 | 35.3 | 8/20 | – |
| tylko kątowa 0.349 rad/s | 16/20 | 844 | 22.6 | 10/20 | [0, 0, 0, 0, 4] |
| tylko liniowa 0.2 m/s | 0/20 | – | 19.6 | 19/20 | [5, 4, 7, 4, 0] |
| twist z labu (0.2, 0.349) | 2/20 | 1582 | 28.7 | 3/20 | [5, 7, 5, 0, 1] |
| twist + stawy 0.873 rad/s (pełny zestaw labu) | 1/20 | 1816 | 27.9 | 3/20 | [5, 6, 6, 1, 1] |

Polityka nie zwalnia, lecz się gubi: w porażkach wciska 0–2 przyciski z 5 przy dużym zapasie
horyzontu. Decyduje limit liniowy (sam daje 0/20 i kontakt ze Spotem w 19/20 epizodach); limit
kątowy kosztuje 4/20 i wydłuża czas 1.6 raza. Wynik jest zgodny z wcześniejszym pomiarem kosztu
limitów (polityka z jednej obwiedni prędkości nie przenosi się na dużo niższą). Wniosek: przy
limitach labu `arm_d` nie nadaje się do wdrożenia. Albo lab podnosi limit *Cartesian Joystick*
do wartości treningowych (o ile twist mu podlega, 6.66: `kortex_limits.py`), albo trening
odbywa się z kapami 0.2 m/s i 0.349 rad/s, razem z chwytakiem 2F-140 i puszkami.

### 6.68. Ramiona G i L: dotrenowanie w scenie sprzętowej (chmura, start 2026-11-03)

Dwa biegi równolegle, oba **+8M kroków od `arm_d` (98 123 552)**, cel 106 123 552, scena
sprzętowa z 6.66 (`Robotiq140Gripper`, `button_lab.xml`). Reszta configu jak w `arm_d`
(opóźnienie [0, 2], tryb `scale`, randomizacje, `n_envs: 8`).

| ramię | config | kapy narzędzia | prędkości stawów | cel |
|---|---|---|---|---|
| **G** | `arm_g.yaml` | 0.5 m/s, 0.8727 rad/s (jak w treningu) | 1.39/1.22 rad/s | lab podniesie limit *Cartesian Joystick* |
| **L** | `arm_l.yaml` | 0.2 m/s, 0.349 rad/s (Web App) | 0.873 rad/s (50°/s) | limity labu bez zmian |

Kryteria zapisane przed biegiem (n=100, h=2000, d=0 i d=2, scena oceny = scena treningu ramienia):
- G: sukces ≥ 95/100; kroki kolizji na epizod i liczba epizodów z kontaktem ze Spotem nie
  większe niż `arm_d` w jego własnej scenie;
- L: sukces ≥ 90/100; te same warunki kolizji.

Punkt wyjścia (n=20): `arm_d` w scenie G 20/20, kolizje 35.3 kroku/ep, Spot 8/20; w scenie L
1/20 (6.66–6.67). Test dymny `arm_l` lokalnie (jedna porcja 16 384 kroki): wznowienie od
98.12M, limity z configu odczytane poprawnie, 290 kroków/s.

Uruchomienie: `cloud/bundle.sh` przyjmuje teraz checkpoint startowy jako drugi argument
(wysyłany pod własną nazwą do `start/`); poprzednia paczka kodu w `backup/kod_before_arm_gl.tar.gz`.
Instancje `kinova-arm-g`, `kinova-arm-l` (e2-standard-8, spot), metadane `start-ckpt =
ppo_board_98123552_steps.zip`, `start-step = 98123552`, `target-steps = 106123552`. Przy
ok. 170 krokach/s na instancji to ok. 13 h na ramię.

**Przebieg.** G doszło do celu po 13.4 h (finalny checkpoint `ppo_board_106123552_steps.zip`).
L zostało wywłaszczone 2026-11-03 12:58 UTC na 99 723 552 krokach (po 3.5 h; polityka STOP
nie wznawia instancji) i uruchomione ponownie 2026-11-04 ręcznie (`gcloud compute instances
start`), wznowienie od najwyższego checkpointu. Do 99.7M ewaluacja w treningu L nie
pokazuje postępu (długość epizodu ~1950/2000).

**Wynik G** (n=100, ziarna 1234–1333, h=2000, flagi sceny `arm_d`, tryb `scale`; G w scenie
sprzętowej, `arm_d` w swojej scenie bazowej):

| model / scena | d | sukces | czas do sukcesu | epizody z kolizją | kroki kolizji / ep | epizody z kontaktem ze Spotem | kroki kontaktu ze Spotem / ep |
|---|---|---|---|---|---|---|---|
| `arm_d` / bazowa | 0 | 98/100 | 253 | 48 | 3.5 | 2 | 0.7 |
| **G / sprzętowa** | 0 | **100/100** | 253 | 43 | **2.6** | **27** | 2.5 |
| `arm_d` / bazowa | 2 | 98/100 | 387 | 92 | 18.7 | 11 | 1.8 |
| **G / sprzętowa** | 2 | **100/100** | 343 | 83 | **8.9** | **52** | 5.6 |

Rozliczenie z kryterium: sukces ≥ 95/100 spełniony (100/100 przy obu opóźnieniach); kroki
kolizji z tablicą niższe od `arm_d` (2.6 wobec 3.5 i 8.9 wobec 18.7) — spełnione; **liczba
epizodów z kontaktem ze Spotem — niespełnione** (27 wobec 2 i 52 wobec 11). Kontakty są krótkie
(średnio 2.5 / 5.6 kroku na epizod), ale częste. Względem `arm_d` w scenie sprzętowej (n=20:
35.3 kroku kolizji, Spot 8/20) dotrenowanie usunęło kolizje z tablicą, a kontakt ze Spotem
zmalał tylko z 40 % do 27 % epizodów. G nie spełnia więc zapisanego kryterium; przed decyzją
o sprzęcie trzeba ustalić, która część ramienia/chwytaka dotyka Spota i w której fazie epizodu.

**Diagnoza kontaktu ze Spotem** (G, n=30, ziarna 1234–1263, scena sprzętowa, zapis każdej pary
geometrii w kontakcie). Przy d=0 kontakt w 12/30 epizodów, przy d=2 w 14/30. Prawie zawsze dotyka
**nadgarstek** (`spherical_wrist_1/2_link`) **listwy kamery przedniej** (`spot_frontcam`,
X −0.13…−0.07) i przedniej krawędzi korpusu. Punkty kontaktu leżą na X −0.11…−0.07, Z 0.53–0.66,
czyli przy przedniej krawędzi Spota, na wysokości podstawy ramienia. Chwytak dotyka Spota tylko
w jednym epizodzie, a przy d=2 dochodzą przedramię i ramię (jeden epizód, penetracja do 68 mm).
Kontakty pojawiają się wcześnie (pierwszy kontakt w krokach 31–558, mediana ok. 80) i w ok. 75 %
zdarzeń przy celu 0 (środkowy) lub 3 (dolny skos). Mechanizm geometryczny: chwytak 2F-140 jest
o 62 mm dłuższy, a szczyty grzybków leżą o 27 mm bliżej robota, więc przy postoju
`base_x_offset −0.34`, dobranym dla 2F-85, nadgarstek przy środkowym przycisku cofa się
o ok. 9 cm nad przednią krawędź Spota.

Test odsunięcia postoju (bez treningu, te same ziarna, n=30):

| `base_x_offset` | d | sukces | czas do sukcesu | kroki kolizji / ep | epizody z kontaktem ze Spotem |
|---|---|---|---|---|---|
| −0.34 (trening) | 0 | 30/30 | – | – | 12/30 |
| −0.40 | 0 | 29/30 | 268 | 1.0 | **0/30** |
| −0.43 | 0 | 30/30 | 358 | 0.9 | **0/30** |
| −0.34 (trening) | 2 | 30/30 | – | – | 14/30 |
| −0.40 | 2 | 28/30 | 400 | 8.7 | 4/30 |
| −0.43 | 2 | 30/30 | 584 | 5.8 | 3/30 |

Odsunięcie Spota o 6–9 cm usuwa kontakt przy d=0 i redukuje go ok. czterokrotnie przy d=2, kosztem
dłuższego czasu (polityka trenowana przy −0.34 dosięga dalej). Potwierdza to wniosek z 6.42:
geometria postoju działa silniej niż dotrenowanie. Wynik dotyczy n=30 i przed decyzją wymaga
potwierdzenia przy n=100. Na sprzęcie odsunięcie to wyłącznie miejsce postoju Spota. Listwa
kamery pochodzi z modelu Webots (Kinect); trzeba sprawdzić, co faktycznie stoi z przodu Spota w labie.

**Przegląd postoju z prześwitem** (G, n=30, ziarna 1234–1263, scena sprzętowa). Dla każdego
epizodu liczono najmniejszą odległość (`mj_geomDistance`) między geometriami kolizyjnymi
ramienia i chwytaka (bez `robot0_base`, który stoi na Spocie) a korpusem i listwą kamery Spota.
Prześwit liczono osobno dla pozy startowej (t < 15) i dla reszty epizodu. Wartość ujemna oznacza
penetrację.

| `base_x_offset` | d | sukces | czas | kroki kolizji / ep | ep. z kontaktem ze Spotem | prześwit w starcie | prześwit min | prześwit p10 | prześwit mediana |
|---|---|---|---|---|---|---|---|---|---|
| −0.34 | 0 | 30/30 | 233 | 2.1 | 12 | 0.7 cm | −1.7 cm | −1.1 cm | 1.4 cm |
| −0.37 | 0 | 30/30 | 246 | 0.8 | 2 | 0.7 cm | −1.2 cm | 0.8 cm | 3.7 cm |
| −0.40 | 0 | 29/30 | 268 | 1.0 | 0 | 0.8 cm | 2.2 cm | 3.4 cm | 5.8 cm |
| **−0.43** | 0 | **30/30** | 358 | 0.9 | **0** | 0.8 cm | **3.5 cm** | 4.4 cm | 7.2 cm |
| −0.46 | 0 | 24/30 | 608 | 0.4 | 1 | 0.8 cm | −4.2 cm | 5.3 cm | 8.5 cm |
| −0.49 | 0 | 1/30 | 343 | 0.6 | 0 | 0.8 cm | 3.1 cm | 6.8 cm | 11.0 cm |
| −0.52 | 0 | 0/30 | – | 0.1 | 4 | 0.9 cm | −5.2 cm | −0.7 cm | 9.3 cm |
| −0.34 | 2 | 30/30 | 316 | 7.6 | 14 | 0.8 cm | −6.8 cm | −2.8 cm | 0.7 cm |
| −0.37 | 2 | 30/30 | 357 | 4.8 | 6 | 0.8 cm | −1.5 cm | −0.8 cm | 1.7 cm |
| −0.40 | 2 | 28/30 | 400 | 8.7 | 4 | 0.8 cm | −0.7 cm | −0.3 cm | 2.4 cm |
| **−0.43** | 2 | **30/30** | 584 | 5.8 | **3** | 0.8 cm | −1.6 cm | 0.4 cm | 4.3 cm |
| −0.46 | 2 | 19/30 | 883 | 9.5 | 3 | 0.8 cm | −4.0 cm | 1.1 cm | 5.9 cm |
| −0.49 | 2 | 4/30 | 1024 | 6.5 | 7 | 0.8 cm | −12.4 cm | −5.5 cm | 5.6 cm |
| −0.52 | 2 | 0/30 | – | 1.7 | 7 | 0.9 cm | −9.7 cm | −5.3 cm | 5.6 cm |

Wnioski:
- **Okno postoju to −0.40…−0.43.** Bliżej nadgarstek wchodzi nad kamerę, a dalej kończy się zasięg
  (przy −0.46 sukces spada do 24/30, przy −0.49 do 1/30, a ramię wyciągnięte do granicy zaczyna
  zahaczać barkiem i przedramieniem o Spota).
- **Przy d=0 najlepszy jest −0.43:** 30/30, zero kontaktów, najmniejszy prześwit 3.5 cm. Do
  krawędzi zasięgu zostają jednak tylko 3 cm.
- **Przy d=2 żaden postój nie daje zera.** Przy −0.43 kontakt ma 3/30 epizodów, a najmniejszy
  prześwit wynosi −1.6 cm. Martwy czas spycha nadgarstek nad kamerę niezależnie od postoju.
- **Poza startowa ma 0.7–0.9 cm prześwitu nad listwą kamery** niezależnie od postoju, bo
  przesuwa się razem ze Spotem. Na sprzęcie to za mały zapas wobec niepewności geometrii
  przodu Spota.
- Najbliżej zawsze jest nadgarstek (`spherical_wrist_1/2`) przy listwie kamery.

W układzie labu postój −0.43 oznacza: oś podstawy Kinovy 0.93 m od ściany, przód Spota (listwa
kamery) ok. 0.66 m od ściany, Spot ustawiony prostopadle do ściany i wycentrowany na tablicy
(trening toleruje ±6 cm przesunięcia tablicy w Y/Z, odległość w X i odchylenie yaw nie były
losowane).

**Sieć i ROS (laptop przez Wi-Fi ALeRT-4G, zenoh).** RTT do max1: min/śr./maks./mdev
1.06/1.69/4.65/0.57 ms (200 pakietów co 50 ms), czyli pomijalne wobec kroku 50 ms. Pierwsze
`ros2 node list` zakończyło się `!rclpy.ok()` (demon ROS uruchomiony przed podłączeniem do sieci);
`ros2 daemon stop; ros2 daemon start` usunęło problem. W chwili odczytu: brak `/joint_states`
i ramki `gen3_base_link` w TF (sterownik Kinovy nie publikował), `/twist_controller/commands`
typu `TwistStamped` z jednym publikującym (`spot_controller`) i zerem subskrybentów, usługa
`/toggle_admittance` widoczna. Stawy w Web App mają zakres [0°, 360°) dla wszystkich sześciu.


**Wynik L** (finalny checkpoint 106 123 552, scena sprzętowa z limitami Web App: `--twist-limits
0.2,0.349 --joint-vel 0.873`, postój −0.34, h=2000, ziarna 1234+). Ocena przerwana po 17
epizodach na punkt, bo kryterium było już rozstrzygnięte: przy d=0 i przy d=2 sukces **0/17**,
więc nawet 83 sukcesy w pozostałych epizodach nie dałyby wymaganych 90/100. Każdy epizod kończy
się na horyzoncie. Liczba wciśniętych przycisków na epizod: d=0 średnio 1.9/5 (rozkład 0–4),
d=2 średnio 1.6/5. Krzywa ewaluacji w treningu (99.9M → 106.1M): nagroda −1.9 → −1.2, długość
epizodu nadal ~2000, czyli bez nauki kończenia zadania. **L nie spełnia kryterium.** 8M kroków
dotrenowania nie wystarcza, żeby polityka z `arm_d` przystosowała się do limitu 0.2 m/s (dla
porównania `arm_d` bez dotrenowania: 1/20, 6.67). Nie ustalono, czy pomógłby dłuższy trening,
czy potrzebna jest inna zmiana (np. dłuższy horyzont lub trening od wcześniejszego punktu).
Plik ewaluacji L zawiera tylko część po wznowieniu (wywłaszczenie nadpisało wcześniejszą).

### 6.69. Ramię P: dotrenowanie przy docelowym postoju Spota (chmura, start 2026-11-05)

Spot jest ustawiany przed tablicą ręcznie, więc postój jest parametrem do wyboru. Przegląd 6.68
wskazał okno −0.40…−0.43. Przy d=2 żaden postój nie usuwa kontaktu nadgarstka z listwą kamery,
dlatego `arm_g` dotrenowano przy postoju docelowym.

- Start: `arm_g` 106 123 552, **+8M**, cel 114 123 552 (`training/configs/arm_p.yaml`).
- Zmiany względem `arm_g`: `base_x_offset −0.43` (oś podstawy Kinovy 0.93 m od ściany) oraz
  nowy parametr `base_x_noise 0.02`. Postój jest losowany raz na epizod z zakresu ±2 cm,
  a ramię i bryły Spota przesuwają się razem. Zakres ±2 cm odpowiada tolerancji okna z 6.68
  i ma zostać zastąpiony rozrzutem ustawienia zmierzonym w labie.
- Kod: `ButtonBoardEnv(base_x_noise=...)`, klucz configu `base_x_noise`. Przy wartości 0
  (domyślnej) env nie losuje nic dodatkowego, więc ziarna i parowanie ocen są takie jak wcześniej.
  Kontrola: przy 6 resetach podstawa przyjmuje X −0.448…−0.411, korpus i listwa kamery zachowują
  względem niej stałe przesunięcie (−0.2315 / +0.2410). Test dymny lokalnie (16 384 kroki):
  wznowienie od 106.12M, 283 kroki/s.
- Instancja `kinova-arm-p` (e2-standard-8, spot), paczka kodu sprzed zmiany w
  `backup/kod_before_arm_p.tar.gz`. Instancja L pobiera kod przy każdym starcie, ale przy
  `base_x_noise = 0` liczy to samo co dotąd.

Kryterium zapisane przed biegiem (n=100, h=2000, scena sprzętowa):
- postój −0.43, d=0 i d=2: sukces ≥ 95/100; epizody z kontaktem ze Spotem ≤ 2/100 (d=0)
  i ≤ 5/100 (d=2); kroki kolizji z tablicą na epizod nie wyższe niż `arm_g` przy −0.43;
- postoje −0.41 i −0.45, d=0: sukces ≥ 95/100, kontakt ze Spotem ≤ 2/100.

Odniesienie: `arm_g` (bez dotrenowania przy nowym postoju), n=100, ziarna 1234–1333, h=2000:

| postój | d | sukces | czas do sukcesu | kroki kolizji / ep | ep. z kontaktem ze Spotem | prześwit min | prześwit p10 |
|---|---|---|---|---|---|---|---|
| −0.41 | 0 | 98/100 | 246 | 2.2 | 1 | −6.5 cm | 3.5 cm |
| −0.43 | 0 | 100/100 | 344 | 1.1 | 0 | 3.5 cm | 4.5 cm |
| −0.43 | 2 | 97/100 | 625 | 6.8 | 10 | −2.0 cm | 0.4 cm |
| −0.45 | 0 | 81/100 | 495 | 1.4 | 3 | −5.0 cm | 4.9 cm |

`arm_g` nie spełnia kryterium P w trzech punktach: kontakt przy −0.43/d=2 (10 > 5), sukces
przy −0.45 (81 < 95) i kontakt przy −0.45 (3 > 2). Granica kolizji dla P: 1.1 (d=0) i 6.8 (d=2)
kroku na epizod.

**Wynik P** (finalny checkpoint 114 123 552; n=100, ziarna 1234–1333, h=2000, scena sprzętowa,
`training/spot_clearance.py`, wyniki w `logs/board_6dof/arm_p/eval_n100/`):

| postój | d | sukces | czas do sukcesu | kroki kolizji / ep | ep. z kontaktem ze Spotem | prześwit w starcie | prześwit min | prześwit p10 |
|---|---|---|---|---|---|---|---|---|
| −0.41 | 0 | 100/100 | 192 | 0.7 | 2 | 0.5 cm | −1.2 cm | 2.4 cm |
| −0.43 | 0 | 100/100 | 199 | 0.8 | 0 | 0.6 cm | 1.2 cm | 3.7 cm |
| −0.43 | 2 | 100/100 | 258 | 1.5 | **7** | 0.0 cm | −2.8 cm | 1.2 cm |
| −0.45 | 0 | 99/100 | 219 | 0.4 | 0 | 0.7 cm | 2.6 cm | 4.4 cm |

Rozliczenie z kryterium: sukces ≥ 95/100 we wszystkich punktach — spełnione; kontakt ze Spotem
przy −0.43/d=0 (0 ≤ 2), −0.41 (2 ≤ 2) i −0.45 (0 ≤ 2) — spełnione; kolizje z tablicą 0.8 ≤ 1.1
i 1.5 ≤ 6.8 — spełnione; **kontakt ze Spotem przy −0.43/d=2: 7 > 5 — niespełnione.** P nie
spełnia więc kryterium w jednym punkcie. Względem `arm_g` w tych samych punktach poprawa jest
wyraźna: kontakt przy d=2 10 → 7 (średnio 0.2 kroku kontaktu na epizod), sukces przy −0.45
81 → 99, czas przy −0.43/d=0 344 → 199 kroków, kolizje z tablicą 1.1 → 0.8 (d=0) i 6.8 → 1.5 (d=2).
Przy d=2 najmniejszy prześwit w pozie startowej spada do 0.0 cm: martwy czas przesuwa nadgarstek
na listwę kamery już w pierwszych krokach.

Nierozwiązane tym biegiem: poza startowa ma 0.7–0.9 cm prześwitu nad listwą kamery (6.68),
a geometria przodu Spota w labie nie jest zmierzona.

### 6.70. Ramię L2: L z dłuższym epizodem (chmura, start 2026-11-05)

Hipoteza: przy limitach labu polityka L wciska część przycisków (średnio 1.6–1.9/5), więc
z dłuższym epizodem może zdążyć doświadczyć i nauczyć się pozostałych.

- Start: `arm_l` 106 123 552, **+16M**, cel 122 123 552 (`training/configs/arm_l2.yaml`).
- Zmiany względem `arm_l`: `horizon` 2000 → 4000; `n_eval_episodes` 20 → 10, żeby koszt
  ewaluacji na 200k kroków nie wzrósł dwukrotnie. Postój −0.34 jak w L (jedna zmiana naraz).
- Instancja `kinova-arm-l2`. Checkpoint startowy wysłano jako `start/arm_l_106123552.zip`,
  bo nazwa `ppo_board_106123552_steps.zip` w `start/` należy już do startu P (`arm_g`).
- Lokalny strażnik `~/.kinova_watch/watch.sh p l2` co 10 min wznawia wywłaszczone instancje
  P i L2, dopóki ich ramię nie ma znacznika `KONIEC` (log `~/.kinova_watch/watch.log`).

**Czy dłuższy epizod uczy działania powoli.** Presja czasu w tej nagrodzie wynika z dyskonta,
a nie z horyzontu. Przy γ = 0.99 horyzont efektywny to ok. 100 kroków, więc wciśnięcie
przycisku (25 pkt + kształtowanie zbliżania 10 pkt/m) wcześniej jest warte więcej niż później
niezależnie od tego, czy epizod ma 2000, czy 4000 kroków. Jedyny człon płacący za samą obecność
to `DENSE_COEF · exp(−8·d)` ≤ 0.05 na krok. Jego zdyskontowana suma przy nieskończonym unoszeniu
się nad celem wynosi ≤ 0.05 / (1 − γ) = 5 pkt, mniej niż samo wciśnięcie. Dłuższy horyzont nie
zmienia tego bilansu; zwiększa tylko udział doświadczeń z późniejszymi przyciskami. Koniec
epizodu na horyzoncie jest w wrapperze oznaczany jako `terminated` (nie `truncated`), więc
wartość nie jest bootstrapowana; przy horyzoncie efektywnym ~100 kroków dotyczy to tylko
ostatnich ~100 kroków epizodu, czyli 2.5 % przy h=4000 wobec 5 % przy h=2000.

**Test hipotezy na `arm_l` bez treningu** (h=4000, limity labu, d=0, n=10, ziarna 1234–1243):
0/10, a liczba wciśniętych przycisków i kroki kolizji w **każdym** epizodzie są identyczne jak
przy h=2000 (rozkład 0–4: [2, 2, 3, 2, 1]). Wszystkie wciśnięcia zachodzą przed krokiem 2000,
a przez kolejne 2000 kroków nie dzieje się nic. `stuck: 0` oznacza, że chwytak się porusza
(zakres ruchu w ostatnich 200 krokach > 3 cm), więc polityka deterministyczna krąży, a nie zwalnia.
Dla polityki deterministycznej hipoteza „zabrakło czasu” jest więc obalona. L2 ma sens tylko
o tyle, że w treningu polityka jest stochastyczna i dodatkowe kroki mogą przynieść losowe
wciśnięcia dalszych przycisków. Punkt kontrolny zapisany przed biegiem: jeśli po 4M kroków
(110.12M) średnia długość epizodu w ewaluacji w treningu nie spadnie poniżej 3500, bieg zostaje
przerwany.

Kryterium zapisane przed biegiem (n=100, scena sprzętowa z limitami labu, postój −0.34, d=0
i d=2): sukces ≥ 90/100 przy h=4000 (podawany też przy h=2000); epizody z kontaktem ze Spotem
≤ 11/100 i kroki kolizji z tablicą ≤ 18.7 na epizod (`arm_d` we własnej scenie przy d=2).

### 6.71. Wolniejsza pętla sterowania w limitach labu; ramię P8 (chmura, start 2026-11-06)

**Obserwacja.** Limity Web App (*Cartesian Joystick* 0.2 m/s, 0.349 rad/s) to dokładnie 0.4
limitów treningowych (0.5 m/s, 0.8727 rad/s) dla ruchu liniowego i obrotowego. Polityka działa
w krokach, nie w sekundach: przy pętli 20 · 0.4 = 8 Hz limit przypadający na krok (2.5 cm, 2.5°)
jest taki sam jak w treningu. Prędkości stawów w obserwacji trzeba wtedy przemnożyć przez
20 / f, żeby odpowiadały pętli 20 Hz. Martwy czas ~50 ms to przy 8 Hz 0.4 kroku zamiast 1.

**Błąd próbkowania obserwacji w robosuite.** Przy 8 Hz krok sterowania to 0.125 s = 62.5 kroku
fizyki po 2 ms. Robosuite wykonuje 62 kroki, a licznik próbkowania obserwabli
(`_time_since_last_sample` 0.124 < `_sampling_timestep` 0.125) nie zdąży zadziałać, więc
obserwacja pochodzi z poprzedniego kroku sterowania (pomiar: prędkość w obserwacji 0.041 wobec
0.062 rad/s w symulacji). Przy 20 Hz (25 kroków) i przy 500/62 ≈ 8.065 Hz lub 6.25 Hz
(liczba całkowita) obserwacja jest świeża. `ButtonBoardEnv` odrzuca teraz częstotliwość
dającą niecałkowitą liczbę kroków fizyki (`ValueError` z podpowiedzią). Pierwszy test przy
dokładnie 8 Hz (P, limity labu, n=30: d=0 19/30, d=1 26/30, ~1200–1300 kroków) był obarczony
tym błędem: obserwacja spóźniona o 1 krok działała jak dodatkowe opóźnienie.

**Test bez treningu przy 8.065 Hz** (P, postój −0.43, limity labu, `--control-freq 8.064516129
--dilate-obs`, n=30, ziarna 1234–1263, h=2000 kroków):

| pętla | limity | d | sukces | czas do sukcesu | kroki kolizji / ep | ep. z kontaktem ze Spotem |
|---|---|---|---|---|---|---|
| 20 Hz | lab | 0 | 0/30 | – | 0.0 | 0 |
| 8.065 Hz | lab | 0 | 21/30 | 1369 kroków (170 s) | 0.1 | 0 |
| 8.065 Hz | lab | 1 | 27/30 | 1250 kroków (155 s) | 0.2 | 0 |
| 6.25 Hz | lab | 0 | 20/30 | 1348 kroków (216 s) | 0.5 | 2 |
| 8.065 Hz | treningowe | 0 | 30/30 | 426 kroków (53 s) | 4.4 | 5 |
| 20 Hz | treningowe | 0 | 30/30 | 199 kroków (10 s) | 0.4 | 0 |

Sama zmiana częstotliwości (8.065 Hz przy limitach treningowych) zachowuje sukces, ale podwaja
liczbę kroków i zwiększa kolizje z tablicą (0.4 → 4.4). Przy limitach labu potrzeba
~1250–1370 kroków, czyli 6–7 razy więcej niż przy 20 Hz. 6.25 Hz nie jest lepsze od 8.065 Hz.
d=1 wypada lepiej niż d=0 także przy świeżej obserwacji. Ruch w kroku nie odpowiada więc dokładnie treningowemu: ramię w każdym
kroku przyspiesza i hamuje, więc średnio jedzie wolniej niż limit.

**Kod:**
- `ButtonBoardEnv(obs_vel_scale=...)`: mnoży `robot0_joint_vel`, `robot0_gripper_qvel`
  i ich kopie w `robot0_proprio-state` (indeksy 18:24 i 41:47, sprawdzane asercją);
- `train_board.py`: klucze configu `control_freq` i `obs_vel_scale`;
- `compare_models.py`: `--control-freq HZ`, `--dilate-obs` (skala 20 / HZ); czas do sukcesu
  w sekundach liczony z faktycznej częstotliwości.

**Ramię P8.** Start `arm_p` 114 123 552, **+8M**, cel 122 123 552
(`training/configs/arm_p8.yaml`, instancja `kinova-arm-p8`, typ standard): `control_freq`
500/62 Hz, `obs_vel_scale` 2.48, limity labu (0.2 m/s, 0.349 rad/s, stawy 0.873 rad/s),
`action_delay_steps` [0, 1] (0–124 ms), postój −0.43 ± 0.02. Każdy krok to 62 kroki fizyki
zamiast 25, więc tempo spada ok. 2.5-krotnie (lokalnie 44 kroki/s przy obciążonym procesorze);
szacunek w chmurze ok. 30 h. Test dymny: wznowienie od 114.12M, limity z configu wczytane.
L2 zatrzymano na 118 023 552 (punkt kontrolny 6.70 niespełniony: długość epizodu 4000 przy 110.12M).

Kryterium zapisane przed biegiem (n=100, h=2000 kroków przy 8.065 Hz = 248 s, limity labu,
postój −0.43, obserwacja ze skalowaniem prędkości, d=0 i d=1): sukces ≥ 90/100; epizody
z kontaktem ze Spotem ≤ 5/100; kroki kolizji z tablicą ≤ 2.0 na epizod; średni czas do
sukcesu ≤ 800 kroków (99 s).

**Przebieg i wynik P8.** Trening doszedł do 122 123 552 po 34.7 h (64 kroki/s). Ewaluacja
w treningu (h=2000, limity labu): długość epizodu 1296 → 296 kroków, nagroda −5.85 → 0.31.
Ocena (finalny checkpoint; n=100, ziarna 1234–1333, h=2000 kroków przy 8.065 Hz, limity labu,
`--dilate-obs`, `training/spot_clearance.py`, wyniki w `logs/board_6dof/arm_p8/eval_n100/`):

| postój | d | sukces | czas do sukcesu | kroki kolizji / ep | ep. z kontaktem ze Spotem | prześwit w starcie | prześwit min | prześwit p10 |
|---|---|---|---|---|---|---|---|---|
| −0.41 | 0 | 100/100 | 298 (37.0 s) | 2.9 | 3 | 1.2 cm | −5.6 cm | 5.6 cm |
| −0.43 | 0 | 99/100 | 290 (36.0 s) | 1.2 | 3 | 1.2 cm | −7.4 cm | 6.2 cm |
| −0.43 | 1 | 100/100 | 349 (43.3 s) | 3.7 | 4 | 1.0 cm | −6.0 cm | 4.1 cm |
| −0.45 | 0 | 100/100 | 319 (39.6 s) | 0.9 | 1 | 1.2 cm | −1.9 cm | 6.3 cm |

Rozliczenie z kryterium (postój −0.43, d=0 i d=1): sukces 99 i 100 ≥ 90 — spełnione; kontakt
ze Spotem 3 i 4 ≤ 5 — spełnione; czas 290 i 349 ≤ 800 kroków — spełnione; kroki kolizji
z tablicą 1.2 ≤ 2.0 przy d=0 — spełnione, **3.7 > 2.0 przy d=1 — niespełnione.** P8 nie spełnia
kryterium w jednym punkcie. Względem `arm_p` bez dotrenowania przy tych samych ustawieniach
(n=30: 21/30 i 27/30, 1250–1370 kroków) sukces rośnie do 99–100/100, a czas spada ok. 4-krotnie,
do 36–43 s. Przy limitach labu i pętli 20 Hz `arm_p` miał 0/30.

Na sprzęcie metoda wymaga mostu pracującego z tą samą częstotliwością (500/62 Hz) i tego
samego skalowania prędkości w obserwacji w `obs_core`.

### 6.72. Drgania ramienia P8 (2026-11-11)

Narzędzie `training/jitter_check.py` (argumenty jak `compare_models.py` + `--jitter-json`) zapisuje
w każdym kroku fizyki (500 Hz) pozycję i prędkość TCP oraz prędkości stawów, a w każdym kroku
sterowania akcję. Miary na epizod: `tremor_mm` — RMS pozycji TCP po filtrze górnoprzepustowym
3 Hz (Butterworth 4. rzędu, `sosfiltfilt`); `ripple` — to samo dla modułu prędkości, względem
średniej prędkości; `rev_tcp` — zawrócenia kierunku TCP na sekundę (iloczyn skalarny kolejnych
prędkości < 0 przy obu > 5 mm/s, częstotliwość sterowania); `rev_joint` — zmiany znaku prędkości
stawów na sekundę, suma po stawach (> 0.01 rad/s); `act_flip` — udział kroków, w których któraś
składowa akcji zmienia znak (obie > 0.05). Kontrola na sygnałach syntetycznych: ruch jednostajny
0.05 mm (efekt brzegowy filtra), wstrzyknięta sinusoida 1 mm przy 8 Hz 0.71 mm (teoria 0.707).

Wyniki (n=20, ziarna 1234–1253, postój −0.43, scena sprzętowa; mediana [p90]):

| model / pętla / limity | filtr akcji | sukces | czas | kolizje / ep | Spot | `tremor_mm` | `rev_tcp` [1/s] | `rev_joint` [1/s] | `act_flip` |
|---|---|---|---|---|---|---|---|---|---|
| P / 20 Hz / treningowe | – | 20/20 | 9.5 s | – | – | 1.87 [1.99] | 0.16 [0.37] | 10.4 | 0.40 |
| P8 / 8.065 Hz / lab, d=0 | – | 20/20 | 33.1 s | – | – | 1.44 [1.59] | 1.10 [1.27] | 7.7 | 0.46 |
| P8 / 8.065 Hz / lab, d=1 | – | 20/20 | 41.2 s | – | – | 1.43 [1.72] | 0.99 [1.67] | 8.0 | 0.47 |
| P8, d=0 | EMA α=0.7 | 20/20 | 40.3 s | 1.5 | 0 | 1.23 [1.42] | 0.88 [1.31] | 7.0 | 0.37 |
| P8, d=0 | EMA α=0.5 | 20/20 | 41.6 s | 5.5 | 1 | 1.03 [1.15] | 0.62 [0.97] | 6.0 | 0.27 |
| P8, d=0 | EMA α=0.3 | 17/20 | 60.4 s | 12.8 | 5 | 0.95 [1.04] | 0.44 [0.66] | 5.8 | 0.21 |

Przebieg epizodu (ziarno 1234, `logs/board_6dof/arm_p8/jitter/trace_p20_vs_p8_seed1234.png`):
w P8 moduł prędkości TCP leży prawie stale na limicie 0.2 m/s, a składowe x/y/z przeskakują
między ±0.2 m/s z kroku na krok. Akcje mają charakter przełączania −1 ↔ +1 (bang-bang). W P przy
20 Hz składowe prędkości zmieniają się płynnie, a amplituda `tremor_mm` wynika głównie z faz
docisku i odjazdu od przycisku. Liczba zawróceń kierunku TCP jest w P8 ok. 7 razy większa
(1.10 wobec 0.16 na sekundę). Wideo w czasie rzeczywistym (25 kl./s, klatki także między krokami
sterowania, ziarna 1234–1236): `logs/board_6dof/arm_p8/video/p8_lab_8hz_d0.mp4`.

Filtr EMA na akcji po stronie wdrożenia (`--action-ema`) zmniejsza drgania (α=0.5: `tremor_mm`
1.44 → 1.03, zawrócenia 1.10 → 0.62/s), ale kosztem kolizji z tablicą (1.2 → 5.5 kroku/ep),
a przy α=0.3 spada sukces (17/20). Drgania nie znikają: polityka jest trenowana bez filtra
i działa przełączająco, więc filtr po fakcie zaburza jej pętlę zamkniętą.

`watch_board.py` dostał flagi sceny sprzętowej (`--gripper`, `--button-xml`, `--twist-limits`,
`--joint-vel`, `--control-freq`, `--dilate-obs`) i `--realtime` (klatki co N kroków fizyki,
odtwarzanie w czasie rzeczywistym).

### 6.73. Ramię P8F: filtr akcji w pętli treningowej (chmura, start 2026-11-11)

Filtr EMA nałożony tylko przy wdrożeniu zmniejszał drgania P8 kosztem kolizji (6.72), bo polityka
nie znała filtra. Filtr staje się więc częścią dynamiki środowiska, a polityka uczy się sterować
przez niego. Most na sprzęcie stosuje ten sam filtr.

- Kod: `ButtonBoardEnv(action_ema=α)`: `a ← α·a + (1−α)·a_prev` na sześciu składowych ramienia,
  stan startowy zero („stój”), nakładany po zapisaniu `_raw_action` (kary dotyczą wyjścia polityki,
  jak przy opóźnieniu) i przed kolejką opóźnienia (kolejność sprzętowa: filtr w moście, potem
  transport). Kontrola z opóźnieniem 1 i akcjami +1, −1, +1, −1: sterownik dostaje 0, 0.5,
  −0.25, 0.375. Klucz configu `action_ema`; w `compare_models.py` i `watch_board.py` flaga
  `--env-action-ema` (odrębna od `--action-ema`, filtra po stronie wdrożenia).
- Start `arm_p8` 122 123 552, **+8M**, cel 130 123 552 (`training/configs/arm_p8f.yaml`, α = 0.5,
  reszta jak P8). Instancja `kinova-arm-p8f`, typ standard, checkpoint startowy
  `start/arm_p8_122123552.zip`; test dymny lokalnie: wznowienie od 122.12M.
- Nagroda bez zmian.

Kryterium zapisane przed biegiem (n=100, h=2000 przy 8.065 Hz, limity labu, postój −0.43,
skalowanie prędkości w obserwacji, filtr włączony, d=0 i d=1): sukces ≥ 90/100; epizody
z kontaktem ze Spotem ≤ 5/100; kroki kolizji z tablicą ≤ 2.0 na epizod; czas do sukcesu
≤ 800 kroków; drgania (`jitter_check.py`, n=20, d=0 i d=1): mediana zawróceń kierunku TCP
≤ 0.3/s i mediana `tremor_mm` ≤ 1.0 mm.

**Wynik P8F (2026-11-13).** Checkpoint 130 123 552, n=100, h=2000 przy 8.065 Hz, limity labu,
postój −0.43, skalowanie prędkości w obserwacji, filtr EMA 0.5 w pętli, ziarna 1234+, scena z bryłą
kamery labu (6.74); drgania `jitter_check.py`, n=20 (`logs/board_6dof/arm_p8f/`):

| warunek | próg | d=0 | d=1 |
|---|---|---|---|
| sukces | ≥ 90/100 | 99/100 ✓ | 100/100 ✓ |
| epizody z kontaktem ze Spotem | ≤ 5/100 | 0/100 ✓ | 0/100 ✓ |
| kroki kolizji z tablicą / ep | ≤ 2.0 | 1.0 ✓ | **3.0 ✗** |
| czas do sukcesu | ≤ 800 kroków | 211 (26.1 s) ✓ | 237 (29.4 s) ✓ |
| mediana zawróceń TCP | ≤ 0.3/s | **0.41 ✗** | 0.25 ✓ |
| mediana `tremor_mm` | ≤ 1.0 mm | 0.94 ✓ | 0.83 ✓ |

Kryterium niespełnione w dwóch z dwunastu punktów. Względem P8 (6.71–6.72) P8F jest lepszy w każdej
mierze: zawrócenia TCP 1.10 → 0.41/s (d=0), drżenie 1.44 → 0.94 mm, czas 36 → 26 s, kontakt ze Spotem
3–4 → 0/100, kolizje przy d=1 3.7 → 3.0. Prześwit do Spota poza startem min 2.8 cm (d=1). Filtr
w pętli zmniejszył drgania bez kosztu w skuteczności, w przeciwieństwie do filtra nakładanego tylko
przy wdrożeniu (6.72). P8F zastępuje P8 jako model na sprzęt; to, czy wiążący jest wynik przy d=0
czy d=1, rozstrzygnie pomiar martwego czasu na sprzęcie (krok pętli 124 ms). Nagranie:
`logs/board_6dof/arm_p8f/video/p8f_lab_8hz_d0.mp4`.

### 6.74. Zmierzona kamera przednia labu (2026-11-12)

Kamera na przedzie Spota to głowica ToF ifm O3R (etykieta M04533, „PMD 3D ToF Depth Camera
43k”; obudowa rodziny O3R ok. 90 × 31 × 26 mm). Pomiar taśmą w labie, od osi podstawy ramienia:
przód kamery 10 cm, tył 7.5 cm, górna krawędź 4.5 cm nad grzbietem Spota. Model treningowy
od 6.42 zawiera listwę Kinecta 28 cm (X +0.209…+0.273, górna krawędź +1.2 cm), więc kamera labu
leży bliżej podstawy i wyżej niż bryła w symulacji.

- Kod: `ButtonBoardEnv(lab_cam_box=[x0, x1, y0, y1, z0, z1])` dodaje prostopadłościan
  `spot_labcam_collision` (układ podstawy ramienia) obok listwy Kinecta; kontakt liczy się jako
  kontakt ze Spotem. Flaga `--lab-cam-box` w `compare_models.py`/`watch_board.py`, klucz
  `lab_cam_box` w configu. `spot_clearance.py` podaje prześwit osobno dla każdej bryły Spota.
- Bryła z zapasem 1.5 cm z każdej strony: X 0.060…0.115, Y ±0.100, Z −0.030…+0.060 m. Listwa
  Kinecta zostaje jako bufor nad zderzakiem.

Ocena (n=50, h=2000 przy 8.065 Hz, limity labu, postój −0.43, skalowanie prędkości w obserwacji,
ziarna 1234+, `logs/board_6dof/labcam/`):

| model | d | sukces | czas [s] | kolizje/ep | kontakt Spot | prześwit do kamery labu: start / min | prześwit min (wszystkie bryły) |
|---|---|---|---|---|---|---|---|
| P8 122.12M | 0 | 49/50 | 35.5 | 1.5 | 3/50 | 9.2 / **−1.8** cm | −7.6 cm |
| P8 122.12M | 1 | 50/50 | 43.7 | 4.3 | 2/50 | 8.9 / 4.9 cm | −1.7 cm |
| P8F 128.42M (EMA 0.5) | 0 | 50/50 | 26.7 | 1.7 | **0/50** | 9.2 / 9.9 cm | 2.5 cm |
| P8F 128.42M (EMA 0.5) | 1 | 50/50 | 31.4 | 3.3 | **0/50** | 8.9 / 9.7 cm | 4.5 cm |

Wnioski:
- Kamera labu nie leży na torze ruchu P8F: najmniejszy prześwit do bryły z zapasem (9.7 cm)
  jest równy prześwitowi w pozie startowej, więc ramię od niej tylko się oddala. Wiążącym
  ograniczeniem pozostaje listwa Kinecta (min 2.5 cm), która działa jako bufor nad przodem Spota.
- P8 jeden raz wszedł w bryłę z zapasem (−1.8 cm, czyli ok. 0.3 cm w samą kamerę) — kolejny powód,
  by na sprzęt szedł P8F.
- Pośredni checkpoint P8F przy 128.42M: 0 kontaktów ze Spotem, czas krótszy o 9–12 s niż P8.
  Kolizje przy d=1 (3.3/ep) nadal powyżej progu 2.0 z kryterium 6.73; rozliczenie kryterium
  dopiero na końcowym checkpoincie (n=100).
- Trening nie wymaga zmiany sceny; kolejne biegi mogą mieć `lab_cam_box` włączone bez kosztu.

### 6.75. Sesja w labie 2026-11-12: sterownik, tematy, zapisane pozy

Odczyty bez ruchu ramienia (laptop przez zenoh, `ssh max1`), wyniki w
`docs/lab_session_checklist_pl.md` i `logs/hw/2026-11-12/`.

**Sieć i tematy.** Ping laptop → max1 (200 pakietów): śr. 1.26 ms, max 4.2 ms, 0 strat.
`/joint_states` publikuje `kinova_js_publisher` z ok. 1 kHz: 6 stawów ramienia i 6 stawów 2F-140
(`finger_joint` 0.699 = zamknięty); pole `velocity` w spoczynku zerowe (wypełnienie w ruchu
nierozstrzygnięte); kąty w `[0, 2π)`. W jednym pomiarze wystąpiły przerwy do 0.56 s, co przy pętli
8 Hz oznacza 4–5 kroków bez świeżej obserwacji — most wymaga strażnika wieku obserwacji.
Temat `/twist_controller/commands` (TwistStamped, RELIABLE, głębokość 1) subskrybuje węzeł
`kortex_omni_controller`; publikuje na nim już `spot_controller` (ścieżka joysticka), więc most
byłby drugim wydawcą.

**Kod sterownika (`kortex_ros2_python/kortex_omni_control.py`).** Potwierdzone: skala ×0.5,
martwa strefa 0.05 na wszystkich składowych, ramka TOOL, `SINGLE_LEVEL_SERVOING`. Zatrzymanie po
braku wiadomości: timer 20 Hz i próg 0.2 s, czyli 0.20–0.25 s. `cmd_vel_cb` wysyła
`SendTwistCommand` dwukrotnie na wiadomość (zduplikowany blok). Sterownik udostępnia też akcję
`FollowJointTrajectory`, wykonywaną strumieniowaniem pozycji stawów z 1 kHz w trybie
niskopoziomowym — sprzętową ścieżkę dla polityki pozycyjnej (rozdział 9). `/goto_position`
wykonuje akcję zapisaną w robocie po nazwie. `robot_state_publisher` jest w launchu wyłączony,
więc w TF nie ma `gen3_base_link`; stała ramka `end_effector_link → tool_tip` ma 0.17 m. Launch
ustawia `PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python` (stary kod protobuf w `kortex_api`); to
samo wymaga `ros2_bridge/tools/kortex_limits.py`, który czyta limity z serwisu `ControlConfig`
(nie `Base`) i z flagą `--actions` listuje zapisane akcje.

**Zapisane pozy (stopnie Web App) i prześwit w symulacji** (postój −0.43, 2F-140, korpus Spota,
listwa Kinecta jako bufor, kamera ifm z 6.74; `training/lab_pose_clearance.py`, render
`training/render_lab_poses.py` → `logs/hw/2026-11-12/poses_sim.png`):

| poza | stawy [°] | TCP przód / góra od podstawy [m] | min. prześwit |
|---|---|---|---|
| start RL | 0, 84.2, 231.6, 179.9, 244.3, 180 | 0.61 / 0.02 | 1.0 cm (nadgarstek – listwa) |
| Home | 0, 15, 230, 0, 55, 90 | 0.66 / 0.42 | 9.9 cm |
| nuc | 0, 254.5, 212.2, 0, 298.8, 90 | 0.18 / 0.32 | 9.9 cm |
| Retract | 0, 340, 214, 0, 310, 90 | 0.14 / 0.11 | 4.6 cm (chwytak – kamera ifm) |
| Crate | 0, 0, 212.2, 0, 7, 90 | 0.40 / 0.14 | 9.9 cm |
| Packaging, Alien, Zero | — | ramię złożone | ≥ 9.9 cm |

Konwencja kątów Web App pokrywa się z konwencją symulacji (zawinięcie do ±180°): kąty startu RL
odtwarzają znany prześwit 1.0 cm. Poza spoczynkowa labu to ramię oparte o karton stale
przymocowany do Spota za podstawą, `[0, 254.4, 204.0, 358.7, 314.5, 90.3]°` (blisko „nuc”);
karton nie jest modelowany i leży poza obszarem pracy.

Drogi do pozy startowej (liniowo w stawach, jak `REACH_JOINT_ANGLES`, obie strony obrotu j4):
- spoczynek → start i nuc → start: najmniejszy prześwit dopiero w samej pozie startowej (1.0 cm);
- **Home → start: palce chwytaka 0.5–2.6 cm w przodzie Spota** w połowie ruchu (zejście z dużej
  wysokości z jednoczesnym obrotem nadgarstka o 180°);
- Home → `[0, 15, 231.6, 179.9, 244.3, 180]` → start: 9.9 cm, potem 1.0 cm dopiero w pozie.

Labowi przekazano prośbę o zapisanie akcji `rl_start` i `rl_via` (punkt pośredni).

**Home jako poza startowa treningu — rozważona, odłożona.** Za: start ~10 cm od Spota zamiast
1 cm (źródło wczesnych kontaktów w 6.68), poza znana operatorom i dostępna z joysticka, kamera
nadgarstka skierowana poziomo na tablicę. Przeciw: inna gałąź nadgarstka (j4 = 0, j6 = 90) poza
rozkładem P8F, więc konieczne dotrenowanie; ok. 40 cm dłuższa droga w dół (2–3 s przy 0.2 m/s);
wymaga sprawdzenia stabilności OSC przy zerowej akcji (6.42). Wraca jako kolejny bieg (start
losowany z obu póz), jeśli zmierzony prześwit w pozie startowej wyjdzie < 2 cm albo kontakty na
starcie się utrzymają.

**Inne.** Na max1 działa klasyczny potok wciskania E-stopu labu (`board_mapping_launch`,
`auto_dex_nodes press_estop`, `visual_servo`) — punkt odniesienia dla porównania z polityką RL.
Lab rozwija wersję sterownika w C++ (`kortex_ros2_cpp`). Panel z zaworami na ścianie stanowiska
należy do innego projektu. Zadanie wykonywane jest przy stojącym Spocie.

### 6.76. Ramię PS: losowa postawa Spota (chmura, start 2026-11-16)

Wymóg: jeden model dla Spota leżącego, w półprzysiadzie i stojącego (stabilniejsza postawa leżąca
daje sztywniejszą podstawę przy docisku grzybka, bliższą bryle z symulacji). Pomiar 12.11: przy
leżącym Spocie spód podstawy Kinovy 20 cm nad podłogą; w scenie dotąd 62 cm (Spot stojący, wartość
z TF Webotsa, na sprzęcie niezmierzona). Tablica bez zmian (środek 64 cm).

- Kod (`ButtonBoardEnv`): `base_z_range=[lo, hi]` — wysokość podstawy losowana na epizod zamiast
  `KINOVA_BASE_Z ± base_z_noise`; `standoff_keep_reach` — postój dobierany tak, by odległość
  podstawy od środka tablicy pozostała nominalna, √(0.93² + 0.02²) m (Spot leżący podjeżdża
  bliżej: oś podstawy 0.82 m od ściany przy 0.20 m, 0.90 m przy 0.40 m, 0.93 m przy 0.62 m);
  `obs_base_relative` — pozycja końcówki w obserwacji liczona względem podstawy i zakotwiczona
  w podstawie nominalnej (−0.43, 0.62), więc obserwacja nie zależy od tego, gdzie stoi Spot,
  a przy postawie nominalnej jest identyczna z dotychczasową. Most liczy obserwacje w układzie
  podstawy, więc używa stałego zakotwiczenia nominalnego. Flagi `--base-z-range`,
  `--standoff-keep-reach`, `--obs-base-relative` w `compare_models.py`/`watch_board.py`.
- Reguła postoju na sprzęcie: odległość osi podstawy od ściany d = √(0.93² − (0.64 − h)²),
  h = wysokość spodu podstawy nad podłogą.

P8F bez treningu przez postawy (n=20, d=0, h=2000 przy 8.065 Hz, limity labu, filtr 0.5,
`logs/board_6dof/posture_sweep/`):

| wysokość podstawy | sukces | czas [s] | kolizje/ep | kontakt Spot |
|---|---|---|---|---|
| 0.62 (stojący) | 20/20 | 28.2 | 0.8 | 0/20 |
| 0.50 | 20/20 | 59.0 | 6.8 | 0/20 |
| 0.40 | 15/20 | 77.4 | 29.2 | 3/20 |
| 0.30 | 7/20 | 101.5 | 146.9 | 1/20 |
| 0.20 (leżący) | 2/20 | 188.5 | 212.8 | 2/20 |

Geometria jest osiągalna (2/20 sukcesów przy 0.20), ale polityka poza obwiednią treningu
(±9 cm względnej wysokości) traci skuteczność i masowo dotyka tablicy.

- Start `arm_p8f` 130 123 552, **+16M**, cel 146 123 552 (`training/configs/arm_ps.yaml`):
  `base_z_range [0.20, 0.65]`, `standoff_keep_reach`, `obs_base_relative`, bryła kamery labu,
  reszta jak P8F. Instancja `kinova-arm-ps` (standard), checkpoint startowy
  `start/arm_p8f_130123552.zip`; test dymny lokalnie: wznowienie od 130.12M. Nagroda bez zmian.

Kryterium zapisane przed biegiem (n=100, h=2000 przy 8.065 Hz, limity labu, filtr, d=0; wysokość
podstawy 0.20, 0.40 i 0.62 m): sukces ≥ 90/100 na każdej wysokości i ≥ 95/100 przy 0.62 (bez
regresji względem P8F); epizody z kontaktem ze Spotem ≤ 5/100; kroki kolizji z tablicą ≤ 2.0 na
epizod; czas do sukcesu ≤ 800 kroków. d=1 i drgania raportowane, nie rozstrzygają. Kontrola po 4M:
skuteczność oceny w trakcie treningu musi rosnąć. Górna granica 0.65 m wymaga potwierdzenia
pomiarem wysokości stojącego Spota.

Wynik (koniec 146 123 552, VM wyłączona sama 19.11; `logs/board_6dof/arm_ps/eval_n100/`,
checkpoint `logs/board_6dof/arm_ps/checkpoints/ppo_board_146123552_steps.zip`, kopia
`models/arm_ps_146123552.zip`). Kontrola po 4M spełniona: porażki w ocenie w trakcie treningu
32 % (130.3–131.1M) → 8 % (133.3–134.1M) → 0 % (140.9–141.7M).

| wysokość podstawy | d | sukces | czas [s] | kolizje/ep | kontakt Spot | porażki wg wciśnięć (0..4) |
|---|---|---|---|---|---|---|
| 0.62 | 0 | 100/100 | 26.9 | 1.0 | 0/100 | — |
| 0.40 | 0 | 100/100 | 24.2 | 1.1 | 0/100 | — |
| 0.20 | 0 | 92/100 | 42.5 | **19.6** | 4/100 | [1, 0, 2, 4, 1] |
| 0.62 | 1 | 100/100 | 30.6 | 1.7 | 0/100 | — |
| 0.20 | 1 | 99/100 | 47.2 | 13.3 | 1/100 | [0, 0, 1, 0, 0] |

Rozliczenie kryterium (d=0): sukces ≥ 90/100 na każdej wysokości ✓ (92/100 przy 0.20), ≥ 95/100
przy 0.62 ✓; kontakt ze Spotem ≤ 5/100 ✓ (4/100 przy 0.20); czas ≤ 800 kroków ✓; kolizje
≤ 2.0 kroku/ep ✗ przy 0.20 (19.6; przy 0.40 i 0.62 1.1 i 1.0). Kryterium niespełnione w 1
z 12 punktów. Względem P8F bez treningu przy 0.20: 2/20 → 92/100, kolizje 213 → 19.6. Przy
0.62 brak regresji (P8F 99/100, 1.0). Przy 0.20 d=1 lepsze od d=0 (99 vs 92/100) — różnica
w granicach rozrzutu przy 8 porażkach.

### 6.77. Most dla P8F/PS na sterowniku labu (2026-11-19)

Cel: uruchomić politykę 8 Hz (P8F/PS, chwytak 2F-140) na sterowniku labu `kortex_ros2_python`
zamiast `ros2_kortex`, pod który most był pisany (`arm_d`, 20 Hz, 2F-85, TF i przełączanie
kontrolerów).

Wybór sterownika: `ros2_kortex` przełącza ramię w tryb LOW_LEVEL i nie może działać obok
sterownika labu (znikają `/goto_position`, Steam Deck, narzędzia labu), wymaga instalacji
`ros2_control` z apt na max1, a docelowo lab i tak używa własnego sterownika. Pomiary z 18.11
(6.75, punkt 3 checklisty) nie dały powodu do zmiany: martwy czas 30–80 ms, płynny ruch przy
8 Hz, zero zatrzymań przez Wi-Fi, prędkości stawów w `/joint_states`. Jedynym ryzykiem była
martwa strefa 0.05 (patrz niżej).

Zmiany:
- `training/train_board.py`: składanie argumentów env wydzielone do `env_kwargs_from_cfg(cfg)`
  (blok identyczny); most, `fit_twist_filter.py` i `verify_obs_core.py --scene` budują env tak
  samo jak trening.
- `ros2_bridge/core/obs_core.py`: sceny `p8f`/`ps` z configów treningowych, z wyłączonym szumem
  i podstawą nominalną (przy `obs_base_relative` przesunięcie zerowe, więc jedynym wejściem
  zależnym od postawy jest położenie tablicy w układzie podstawy); offset punktu chwytu od
  kołnierza liczony z modelu (2F-85 0.145 m, 2F-140 0.2075 m); mediany chwytaka 2F-140
  z epizodów; `posture_board_pose(h)` — tablica według reguły postoju z 6.76; `RefPlant`
  (niżej).
- Weryfikacja B0 (`verify_obs_core.py --scene ps`, env z losową postawą 0.34–0.47 m i szumem
  tablicy): wszystkie bloki obserwacji identyczne z env (0.0), poza `target_rel` ≤ 6 mm =
  ugięcie grzybka (z ugięciem 8·10⁻⁵).
- `ros2_bridge/robots/labpy.py` (backend `labpy`): TwistStamped ×2 (sterownik mnoży przez 0.5)
  w ramie narzędzia z FK treningowej (labowi brakuje `gen3_base_link` w TF), przesunięcie punktu
  chwytu (0.2075 m) do TCP z Web App (0.20 m), jawne zero na koniec (ścieżka „centered”
  sterownika, bez 0.5 s wybiegu), dojazd na start zapisanymi akcjami po trasie
  nuc → Home → `rl_via` → `rl_start` z czekaniem na `/goto_position/result`, kontrola pozy
  startowej zamiast kontroli FK vs TF, `--no-send` (liczy, nic nie publikuje), odjazd 8 cm od
  tablicy po pętli.
- `bridge_node.py`: `--scene arm_d|p8f|ps`, `--model`, częstotliwość pętli z configu (8.065 Hz),
  `--base-height` (tablica według reguły postoju), watchdog ≥ 1.5 okresu pętli (inaczej zera
  szły między krokami 124 ms), `--press-topic` (przełączanie celów na zdarzenie wciśnięcia,
  std_msgs/Int32), licznik komend w martwej strefie.
- Narzędzia: `ros2_bridge/tools/mock_labpy.py` (atrapa sterownika labu z fizyką: scena treningowa
  z tablicą i grzybkami, serwo stawów śledzące twist z opóźnieniem Kortexa, własny zegar
  `/clock`), `ros2_bridge/tools/bag_to_npz.py`, `training/fit_twist_filter.py`.

Akcja → twist. Polityka wydaje deltę OSC, ramię przyjmuje prędkość; mapowanie przeszło trzy
wersje, rozstrzygane w zamkniętej pętli z atrapą:

| mapowanie | wynik w atrapie (5 celów) | uwagi |
|---|---|---|
| wzmocnienia per oś (0.21/0.12/0.16 m/s, 1.63/1.52/1.30 rad/s na jednostkę po EMA) | 0/5 | kierunek ruchu liniowego zgodny z symulacją w medianie tylko cos 0.68 |
| macierz 6×6 z testów skoku w 45 pozach polityki | 5/5 w jednej kolejności, 2–3/5 w innych | OSC sprzęga obrót z ruchem punktu chwytu: v_y ← e_wz 0.35, v_z ← e_wy −0.21; cos 0.95 |
| `RefPlant`: model treningowy z mierzonego stanu | patrz niżej | w ruchu swobodnym mediana błędu prędkości 3 mm/s, krok ~30 ms |

`RefPlant` ustawia model treningowy w zmierzonym stanie (q, q̇), przepuszcza akcję przez ten sam
łańcuch co trening (EMA 0.5 w pętli, OSC, limity prędkości i przyspieszeń) przez jeden okres
i wysyła średni twist punktu chwytu z tego okresu; kontakty w modelu są wyłączone (tablicę daje
fizyka). Bez dodatkowego filtra pierwszego rzędu: w symulacji wyjście EMA dochodzi do punktu
chwytu ze stałą 50–170 ms, na Gen3 twist po ~60 ms martwego czasu i stałej ~85 ms (bag
`logs/hw/2026-11-18/step`); filtr w moście liczyłby opóźnienie podwójnie.

Martwa strefa sterownika: w 2298 krokach P8F (10 epizodów) ani jedna komenda nie wpadła poniżej
progu; prędkość punktu chwytu w ostatnich 5 cm przed celem ma medianę 0.16 m/s. Prośba do labu
o temat bez martwej strefy nie jest potrzebna.

Atrapa z fizyką (P8F i PS, `RefPlant`, przełączanie na zdarzenie wciśnięcia): 3/5 celów
(P8F przy 0.62; PS przy 0.62), wobec 99–100/100 w symulacji treningowej. Duże kąty ustawienia
narzędzia, początkowo podejrzane, występują też w treningu (mediany 14/38/58/83/69° dla btn0–4,
P8F, kolejność 0–4): polityka wciska boczne grzybki bokiem palców 2F-140, a wciśnięcie pada przy
punkcie chwytu 2–8 cm od środka grzybka. Przełączanie celów po odległości (< 1.5 cm) jest więc
nieprzydatne; na sprzęcie przełącza detekcja wciśnięcia (kamera, operator). Pozostała różnica
wobec symulacji to zachowanie w kontakcie (sztywne serwo atrapy wobec podatnego OSC) — atrapa
tego nie rozstrzyga, rozstrzygnie próba na sprzęcie.

Trasa na start przy leżącym Spocie (najmniejszy odstęp od tablicy, symulacja, tablica na obecnej
wysokości, postój według reguły z 6.76):

| wysokość podstawy | nuc → Home | Home → `rl_via` | `rl_via` → `rl_start` |
|---|---|---|---|
| 0.20 | 4.1 cm | 2.0 cm | **−1.9 cm (grzybek btn0)** |
| 0.30 | 8.3 | 3.7 | 1.1 |
| 0.40 | 12.6 | 9.3 | 4.3 |
| 0.62 | 12.6 | 12.6 | 5.0 |

Sama poza `rl_start` jest wolna na każdej wysokości (≥ 1.0 cm, w tym Spot). Przy leżącym Spocie
opuszczanie ramienia z `rl_via` przecina środkowy grzybek; poza pośrednia ze zgiętym łokciem
wchodzi w korpus Spota (−13…−15 cm). Procedura zgodna z treningiem: trasa na start, gdy Spot
stoi 0.93 m od ściany (odstęp od tablicy ≥ 11 cm), podejście do 0.82 m z ramieniem w `rl_start`
(≥ 5.5 cm), położenie się (odstęp rośnie do 19.5 cm). Spot położony w miejscu, na 0.93 m, ma
środek tablicy 1.03 m od podstawy zamiast trenowanych 0.93 m — poza rozkładem treningu PS.

Uruchomienie (laptop przez zenoh albo max1; atrapa wyłącznie na lokalnym RMW):
```bash
source /opt/ros/humble/setup.bash
# etap 0: ramię w rl_start, polityka liczy, nic nie wysyła
~/miniconda3/envs/robosuite/bin/python ros2_bridge/bridge_node.py --scene ps --backend labpy \
  --no-send --base-height 0.20 --steps 40
# atrapa (osobny terminal, lokalny RMW: RMW_IMPLEMENTATION=rmw_fastrtps_cpp ROS_LOCALHOST_ONLY=1)
~/miniconda3/envs/robosuite/bin/python ros2_bridge/tools/mock_labpy.py --scene ps --start nuc --base-height 0.62
~/miniconda3/envs/robosuite/bin/python ros2_bridge/bridge_node.py --scene ps --backend labpy --home \
  --sequence 0,1,2,3,4 --press-topic /estop_pressed --no-wall --steps 1500
```

### 6.78. Ramię PH: PS ze startem z pozy Home (chmura, start 2026-11-19)

**Przerwane 19.11 przy 146.40M:** pomiar w labie wykazał, że zamontowany chwytak to **2F-85**
(rozwarcie 85 mm; Web App ma wpisane 2F-140, sterownik labu domyślnie `2f85`). Scena od 6.65
(P, P8, P8F, PS, PH) używała `Robotiq140Gripper` z punktem chwytu 0.2075 m od kołnierza wobec
0.145 m dla 2F-85. Prędkość na c2-standard-8 po przełączeniu: 73 kroki/s (na e2 w pierwszych
minutach 118–124, przy epizodach bez kontaktu) — c2 nie dała przyspieszenia.

Powody: (1) PS przy leżącym Spocie nie spełnił kryterium kolizji (19.6 kroku/ep przy 0.20 m,
6.76); (2) trasa na `rl_start` przy leżącym Spocie przecina środkowy grzybek (6.77). Home to
zapisana akcja labu, osiągana z nuc bez obrotu nadgarstka nad Spotem; start z niej usuwa
odcinek `rl_via` → `rl_start`. Wcześniej (6.75) start z Home odłożono jako wymagający
dotrenowania.

- Odstępy pozy Home (symulacja, postój według reguły 6.76): od Spota 9.9 cm na każdej wysokości;
  od tablicy 4.1 cm przy 0.20 m, 8.3 przy 0.30, 13.6 przy 0.40, 20.9 przy 0.50, 26.3 przy 0.62.
  Punkt chwytu w Home 0.66 m przed i 0.42 m nad podstawą — przy leżącym Spocie na wysokości
  tablicy.
- Start `arm_ps` 146 123 552, **+16M**, cel 162 123 552 (`training/configs/arm_ph.yaml`); jedyna
  zmiana: `init_qpos` = Home [0, 0.2618, −2.2689, 0, 0.9599, 1.5708] rad. Instancja
  `kinova-arm-ph` (standard), checkpoint startowy `start/arm_ps_146123552.zip`; test dymny
  lokalnie: wznowienie od 146.12M, epizody ze startu w Home początkowo do limitu 2000 kroków.
- Most: scena `ph`, start przez `/goto_position` do Home (backend dobiera zapisaną akcję równą
  `init_qpos` sceny).

Kryterium zapisane przed biegiem (n=100, h=2000 przy 8.065 Hz, limity labu, filtr, d=0, start
Home; wysokość podstawy 0.20, 0.40 i 0.62 m): sukces ≥ 95/100 na każdej wysokości; kroki kolizji
z tablicą ≤ 2.0 na epizod na każdej wysokości; epizody z kontaktem ze Spotem ≤ 5/100; czas do
sukcesu ≤ 800 kroków. d=1 i drgania raportowane, nie rozstrzygają. Kontrola po 4M: skuteczność
oceny w trakcie treningu musi rosnąć.

### 6.79. Ramię PH85: start z Home, chwytak 2F-85 (chmura, start 2026-11-19)

Poprawka sceny po pomiarze chwytaka (6.78): `Robotiq85Gripper`, punkt chwytu 0.145 m od kołnierza.
Start `arm_ps` 146 123 552, **+16M**, cel 162 123 552 (`training/configs/arm_ph85.yaml`); zmiany względem
PS: chwytak 2F-85 i `init_qpos` = Home. Instancja `kinova-arm-ph85` (e2-standard-8, standard). Uruchomione
bez lokalnego testu dymnego (konfiguracja różni się od sprawdzonego `arm_ph` tylko klasą chwytaka).
Odstępy z 2F-85 (symulacja): Home od tablicy 6.5 cm przy 0.20 m, 19.5 przy 0.40, 32.3 przy 0.62; od Spota
9.9 cm; przejazd nuc → Home wolny.

Kryterium zapisane przed biegiem (n=100, h=2000 przy 8.065 Hz, limity labu, filtr, d=0, start Home,
2F-85; wysokość podstawy 0.20, 0.40 i 0.62 m): sukces ≥ 95/100 na każdej wysokości; kroki kolizji z tablicą
≤ 2.0 na epizod na każdej wysokości; epizody z kontaktem ze Spotem ≤ 5/100; czas do sukcesu ≤ 800 kroków.
d=1 i drgania raportowane. Kontrola po 4M: skuteczność oceny w trakcie treningu musi rosnąć.

### 6.80. Pierwsze próby mostu na sprzęcie, w powietrzu (lab 2026-11-19)

Spot leżący, bez tablicy, PS (scena z 2F-140; zamontowany 2F-85, więc punkt chwytu w obserwacji
leży 6 cm dalej niż rzeczywisty), `--base-height 0.20`, cel btn0, wirtualna ściana włączona.
Bagi i CSV: `logs/hw/2026-11-19/`.

| próba | ustawienia | wynik |
|---|---|---|
| `dry` | `--no-send` | kontrola pozy startowej 0.04°, `/joint_states` świeże (0 ms), pętla 123.9 ms; pierwszy krok 214 ms (rozgrzewka `RefPlant`) |
| `air_slow` | prędkość 0.5 | ruch w złą stronę (w prawo, do tyłu, ku kamerze), stop po 0.9 s |
| `air_slow2` | po poprawce ramy | kierunek poprawny (w górę i w lewo), stop po 0.95 s |
| `const3s` | stały twist 3 s, bez polityki | 3 s ruchu bez przerwy — sterownik i Kortex przyjmują ciągły twist |
| `air_slow3` | osłona limitów | 7.3 s ruchu bez zatrzymania, j5 trzymany na −119.75° (8/60 kroków) |
| `air_slow4` | pełna prędkość, 80 kroków | 9.8 s bez zatrzymania, punkt chwytu 0.18 m/s (mediana; max 0.199), stawy ≤ 46°/s, 0 odwróceń kierunku między krokami; odległość do celu w obserwacji 0.43 → 0.04–0.10 m, krążenie wokół miejsca grzybka |

Znalezione i poprawione:
- **Rama narzędzia Kortexa** = kołnierz modelu (`robot0_right_hand`) obrócony o +90° wokół Z.
  Dopasowanie do `air_slow` (24 obroty osi, dwa punkty odniesienia, dwa opóźnienia): zgodność
  przewidywanego i zmierzonego ruchu kołnierza cos 0.98 (v) / 0.99 (w), następny kandydat 0.88,
  dotychczasowe założenie 0.29 / 0.58. Po poprawce (`air_slow2`) 0.99 / 1.00. Stała
  `R_FLANGE_TOOL` w `robots/labpy.py`; atrapa używa tej samej ramy.
- **Limit stawu 5:** oba wczesne zatrzymania przy j5 = −120.4° (limit ±120.3°); `rl_start` ma
  j5 = −115.7°. Kortex w trybie twistu zatrzymuje całe ramię i ignoruje dalsze komendy, MuJoCo
  blokuje tylko staw. `ObsCore.limit_twist`: twist rzutowany tak, by j2/j3/j5 nie weszły
  w ostatnie 1.5° zakresu (staw zamrożony, reszta realizuje, ile się da) — odpowiednik limitu
  z treningu. W symulacji PS z `rl_start` przy 0.20 m dochodzi do limitu j5 w 1 z 3 epizodów.
- Odjazd od tablicy po pętli domyślnie wyłączony (kierunek ku Spotowi i kamerze); rozgrzewka
  `RefPlant` przed pętlą.

Ściana areny RoboCup: 45 cm na prawo od środkowego grzybka (prostopadła do ściany z tablicą).
W symulacji (PS, 8 epizodów na wysokość 0.20/0.40/0.62, wszystkie bryły robota i chwytaka,
obrysy prostopadłościenne) najdalej w prawo sięga bransoleta z kamerą: 12.8 cm (mediana 8.0 cm)
— zapas ok. 32 cm; do sprawdzenia ponownie dla PH85. Most trzyma punkt chwytu co najmniej 15 cm
od tej ściany zawsze, także przy `--no-wall` (`--arena-wall-right 0.45`, `--arena-margin 0.15`,
hamowanie jak przy wirtualnej ścianie); w scenie treningowej ściany nie ma.

`--speed-scale 0.5` zaburza pętlę zamkniętą (polityka trzyma maksymalny obrót, bo ramię nie
nadąża); do oceny zachowania służą próby przy pełnej prędkości.

### 6.81. PH85 nieudane; ramię P85: 2F-85 ze startu `rl_start` (chmura, start 2026-11-23)

**PH85 (6.79), wynik treningu.** Bieg doszedł do celu 162 123 552 (52 kroki/s, e2-standard-8).
Średnia długość epizodu przez całe 16M pozostała na horyzoncie 2000 kroków (ocena w trakcie
treningu: 1973–2000), nagroda oceny wzrosła z −13.4 do −3.9. Polityka uczy się częściowych
postępów, ale nie kończy zadania; kryterium kontroli (rosnąca skuteczność) niespełnione.
Przyczyny: (1) dwie zmiany naraz — chwytak (punkt chwytu 6 cm bliżej kołnierza) i start z Home,
który wymaga obrotu nadgarstka o ok. 180° (j4 0→180°, j5 55→245°) i przejazdu pod tablicę obok
Spota, czego PS nigdy nie wykonywał; zero-shot PS z 2F-85 z Home: 0–5/20 wciśnięć na grzybek
i głęboki kontakt ze Spotem, z `rl_start`: 13–16/20 (0.20 i 0.40 m), 2–9/20 (0.62 m);
(2) hiperparametry dostrajania (lr 3·10⁻⁵, target_kl 0.03): 430 z ok. 980 aktualizacji
zatrzymanych po pierwszej epoce, 360 po drugiej, odchylenie polityki rośnie 0.54 → 0.62.
Takie ustawienia wystarczają do korekty działającej polityki, nie do nauki nowego manewru.
Ocena końcowego modelu (n=20, d=0, start Home, 2F-85): sukces 0/20, 1/20, 0/20 przy 0.20, 0.40,
0.62 m; średnio 0.7–0.9 z 5 grzybków na epizod (`logs/board_6dof/ph85_quick/`).

**Ramię P85.** Start `arm_ps` 146 123 552, **+8M**, cel 154 123 552
(`training/configs/arm_p85.yaml`); jedyna zmiana względem PS: chwytak 2F-85. Start `rl_start`,
dojazd do niego zapisanymi akcjami nuc → Home → `rl_via` → `rl_start` (przejechany na sprzęcie
19.11). Instancja `kinova-arm-p85` (c2d-highcpu-32; limit projektu 32 vCPU, limit c2 8 vCPU),
32 środowiska z `n_steps` 512 — 16 384 próbek na aktualizację jak w PS (2048 × 8); `--resume`
nadpisuje teraz także `n_steps`. Porównywalność z wcześniejszymi ramionami nie jest tu celem. Kryterium zapisane przed biegiem (n=100,
h=2000 przy 8.065 Hz, limity labu, filtr, d=0, start `rl_start`, 2F-85; wysokość podstawy 0.20,
0.40 i 0.62 m): sukces ≥ 95/100 na każdej wysokości; kroki kolizji z tablicą ≤ 2.0 na epizod na
każdej wysokości; epizody z kontaktem ze Spotem ≤ 5/100; czas do sukcesu ≤ 800 kroków. d=1
i drgania raportowane. Kontrola po 2M: średnia długość epizodu oceny musi spadać.

**P85, wynik treningu (2026-11-24).** Cel 154 123 552 osiągnięty (średnio ok. 230 kroków/s).
Średnia długość epizodu oceny w trakcie treningu: 1190 (146.3M) → 853 → 505 (150.3M) → 433
(154.1M), nagroda oceny −5.3 → −0.03; kontrola po 2M spełniona. Model `models/arm_p85.zip`,
scena mostu `--scene p85`. Szybka ocena 154.12M (n=20, d=0, start `rl_start`, 2F-85; `logs/board_6dof/p85_quick/`):
0.20 m — 19/20, 296 kroków, kolizje 10.2 na epizod; 0.40 m — 20/20, 223 kroki, 2.2; 0.62 m — 19/20,
268 kroków, 3.5; kontakt ze Spotem 0/20 na każdej wysokości. Przedłużenie o kolejne 8M, cel 162 123 552, ta sama konfiguracja
i to samo kryterium.

### 6.82. Pierwsze próby z tablicą (lab 2026-11-25) i dwa błędy mostu

Ustawienie: leżący Spot, podstawa ramienia 0.195 m nad podłogą, środek środkowego grzybka 0.655 m,
oś podstawy 0.85 m od ściany (deska z Omniboardem 4 cm, czubek środkowego grzybka 16.5 cm przed deską),
tablica w ramie podstawy (0.81, −0.03, 0.46). Kalibracja odległości odstępem palca od grzybka w Home
(FK znana, symulacja 6.3 cm). Rzeczywista tablica to krzyż na słupku (puste przestrzenie między
ramionami), nie pełny blok jak w modelu. Przejazd `rl_via → rl_start` ma przy tym postoju ok. 3.5 cm
zapasu do środkowego grzybka (symulacja) — dojazd ze Spotem odsuniętym o 5 cm.

Próby (model P85 154.12M, środkowy grzybek): AIR z tablicą przesuniętą o 10 cm bliżej — poza
rozkładem treningu (cel prawie nad chwytakiem), polityka krąży; próba właściwa — chwytak 29 cm nad
grzybkiem, potem pod grzybkiem, podważanie od dołu, E-stop. Komendy ramię wykonuje wiernie
(ruch z FK zgodny z komendą z opóźnieniem ok. 1 kroku). Atrapa kinematyczna odtwarza zachowanie
sprzętu, co pozwala szukać przyczyn offline. Znalezione w moście:

1. **RefPlant z wyłączonymi WSZYSTKIMI kontaktami** — także między zamkniętymi palcami 2F-85; bez
   nich ramię w modelu porusza się ok. 3× wolniej niż w treningu (0.04 vs 0.108 m/s w 1. kroku).
   Poprawka: wyłączone tylko kontakty ze sceną; twist RefPlant zgodny z treningiem co do mm/s.
2. **Obserwacja chwytaka**: w treningu (`force_gripper_closed`) zamknięte palce drgają w kontakcie,
   prędkości stawów chwytaka w obserwacji sięgają setek; polityka silnie na nie reaguje. Stałe
   mediany są poza rozkładem. Poprawka: obserwacja z wirtualnego chwytaka RefPlant
   (`--gripper-obs plant`, domyślnie); akcje mostu identyczne z treningiem przez pierwsze kroki,
   dalej chaotyczna dywergencja.
3. Liczenie kroku RefPlant od zmierzonej prędkości liczy opóźnienie ramienia dwukrotnie;
   `--ref-vel internal` (domyślnie) startuje od własnej prędkości modelu.

Po poprawkach atrapa z opóźnieniem sprzętu: wychylenie nad grzybek 9–13 cm (przed: 24–30 cm),
ale bez dojazdu na < 3 cm w 15 s; w symulacji 2.4 s. Do dalszej pracy: atrapa z fizyką (opadanie
ramienia w `rl_start` przed startem mostu) do oceny statystycznej; wrażliwość polityki na szum
prędkości palców do usunięcia w treningu (np. maskowanie `gripper_qvel`).

### 6.83. Ramię P85B: scena uzupełniona o wnioski ze sprzętu (chmura, start 2026-11-25)

Zmiany sceny (`training/configs/arm_p85b.yaml`, nowe opcje `ButtonBoardEnv`):
`gripper_obs_const` — obserwacja chwytaka stała (palce zamknięte, prędkość 0, jak na sprzęcie)
zamiast drgających w symulacji palców; `joint_range_margin_deg: 1.5` — stawy z ograniczeniem
zawężone o margines strażnika mostu (Kortex zatrzymuje ramię na limicie); wysokość podstawy od
0.18 m (lab: tablica 0.46 m nad podstawą, P85 trenowany do 0.44). Model P85 158.12M w nowej
scenie bez dotrenowania (n=10, d=0): 10/10 przy 0.20 i 0.62 m (mediany 221 i 163 kroków), w starej
10/10 i 9/10 — polityka nie zależy od szumu palców w ujęciu statystycznym. Dotrenowanie P85
przerwane na 158 623 552; P85B od tego punktu, +8M, cel 166 623 552, `kinova-arm-p85b`
(c2d-highcpu-32, 32 środowiska). Kryterium jak dla P85, w scenie P85B. Most: `--scene p85b`
(te same stałe chwytaka; RefPlant budowany z tej samej konfiguracji). Geometria krzyża tablicy
(puste przestrzenie między ramionami) jeszcze nie zamodelowana.

**Wynik (2026-11-26).** Trening zakończony na 166 623 552 krokach (ostatnie wartości treningowe:
długość epizodu 228–237, nagroda 0.49–0.50). Ocena końcowego punktu według kryterium (n=100,
h=2000 przy 8.065 Hz, d=0, start `rl_start`, scena P85B — `gripper_obs_const` i margines stawów
wstrzyknięte nakładką `logs/board_6dof/p85b_eval/p85b_eval_wrap.py`, bo `compare_models.py` nie ma
tych opcji):

| wysokość podstawy | sukces | czas do sukcesu | kontakt z tablicą [kroki/ep] | epizody z kontaktem ze Spotem |
|---|---|---|---|---|
| 0.20 m | 99/100 | 208 kroków (25.8 s) | 1.5 (51/100 ep.) | 1/100 |
| 0.40 m | 100/100 | 170 kroków (21.0 s) | 0.3 (17/100 ep.) | 0/100 |
| 0.62 m | 99/100 | 164 kroki (20.4 s) | 0.6 (20/100 ep.) | 1/100 |

Kryterium spełnione we wszystkich punktach (≥ 95/100, ≤ 2.0, ≤ 5/100, ≤ 800 kroków). Obie porażki
to epizody do horyzontu z jednym lub dwoma niewciśniętymi grzybkami i długim kontaktem z tablicą
(24–25 kroków). W pojedynczych epizodach przy 0.20 i 0.62 m przenikanie z korpusem / kamerą Spota
do 4 cm (minimum w epizodzie), w 10. percentylu ≥ 9.5 cm. Przy 0.20 m (najbliżej warunków labu
25.11) najwięcej kontaktów z tablicą. Model na sprzęt: `models/arm_p85b.zip` (= 166.62M).

### 6.84. Okno nadzorcy (`ros2_bridge/tools/supervisor_gui.py`)

Okno PyQt5 na systemowym Pythonie z ROS Humble; most uruchamiany jako proces potomny (Python z condy)
z `--operator-topic`: komendy nadzorcy na `/rl_supervisor/cmd` (`pressed`, `skipped`, `stop`,
`target N`), stan pętli na `/rl_supervisor/status` (JSON: krok, cel, kolejność, wyniki, odległość,
kąt, |v|, |w|, wiek `/joint_states`, flagi ściany i limitów). Zawartość: obraz `/kinova_color`;
parametry mostu (scena, tablica x,y,z, kolejność, ściana, liczba kroków, `--no-send`, csv); stan na
żywo; przyciski grzybków (kolor: wciśnięty / pominięty / bieżący; kliknięcie = nowy bieżący cel);
WCIŚNIĘTY (spacja), Pomiń (N), STOP (Esc — zerowy twist i koniec pętli, po 1.5 s SIGINT; nie
zastępuje E-stopu); zapisane pozy wyłącznie po jednym odcinku trasy nuc–Home–rl_via–rl_start,
potwierdzenie odsunięcia Spota na odcinku rl_via ↔ rl_start, powrót do rl_start spoza zapisanych
póz z potwierdzeniem; zamykanie i otwieranie chwytaka (serwer akcji sterownika). Ruchy do póz
zablokowane w trakcie pracy mostu. Sprawdzone bez ekranu na atrapie kinematycznej (izolowany RMW).
Bag na max1 ręcznie, jak dotąd.

    source /opt/ros/humble/setup.bash
    /usr/bin/python3 ros2_bridge/tools/supervisor_gui.py

### 6.85. Pozycja tablicy z czerwonych grzybków (`ros2_bridge/core/cap_board.py`)

Pomiar położenia tablicy w ramie podstawy ramienia z kamery na nadgarstku Gen3, bez znacznika ArUco.
Łańcuch: T_base_board = T_base_flange (FK modelu treningowego) · T_flange_cam (URDF Kortexa) ·
T_cam_board (PnP). Kroki:

1. maska koloru czerwonego w HSV (dwa przedziały odcienia, H ≤ 10 i H ≥ 170, jak w węźle z
   praktyk `prak2_2_node.py`), otwarcie i domknięcie morfologiczne, kontury okrągłe
   (kolistość ≥ 0.55); kontury stykające się z krawędzią obrazu odrzucane — ucięty grzybek
   przesuwa środek ciężkości (8 px w teście syntetycznym);
2. rzut pięciu grzybków z pozycji wstępnej (miarka) i przypisanie najbliższych plam w bramce
   120 px z kontrolą pola plamy (promień grzybka 2 cm);
3. PnP (`SOLVEPNP_ITERATIVE` z pozycji wstępnej + `solvePnPRefineLM`) na znanym układzie 3D szczytów
   grzybków (`ObsCore.btn_offsets`); grzybek środkowy wystaje 6.3 cm przed płaszczyznę narożnych,
   więc 4–5 punktów nie jest współpłaszczyznowych;
4. przy błędzie reprojekcji > 4 px odrzucenie jednego grzybka i ponowne rozwiązanie (minimum 4);
   średnia z 20 klatek na nieruchomym ramieniu.

Wystarcza obraz kolorowy i `camera_info`; głębia (`depth_check`) służy wyłącznie do kontroli.

**Ekstrynsyka kamery.** `camera_color_frame` w `end_effector_link`: xyz (0, 0.05639, −0.00305),
rpy (π, π, 0) z `kortex_description` (gen3 6dof, `color_module`). FK łańcucha URDF porównane z FK
modelu treningowego (2026-11-26) w trzech pozach: położenie zgodne do 0.1 mm, orientacja
`end_effector_link` = kołnierz modelu obrócony o +90° wokół Z — ta sama macierz co `R_FLANGE_TOOL`
dopasowana niezależnie z twistów (6.80).

**Poza pomiarowa.** Przy leżącym Spocie (tablica 0.46 m nad podstawą) w `rl_start` kamera patrzy
poziomo 0.42 m pod tablicą — tablica poza kadrem; w `rl_via` kamera patrzy w górę, w Home jest
0.20 m od grzybka środkowego i narożne nie mieszczą się w kadrze. Wszystkie pięć grzybków w kadrze
przy najgorszym założeniu pola widzenia (65° po przekątnej, 1280×720) daje Home cofnięte o 0.25 m
wzdłuż −x podstawy (kąty ok. [0, −23.6, 196.4, 0, 50.0, 90]°, bez kolizji w modelu; przy 0.20 m
dolny rząd ucięty krawędzią). Dokładna poza nie jest potrzebna — FK zna aktualne kąty; wystarczy,
że grzybki są w kadrze. Pozycja tablicy w ramie podstawy nie zmienia się przy ruchu ramienia, więc
pomiar przed trasą do `rl_start` jest równoważny pomiarowi w `rl_start`.

**Test syntetyczny** (scena P85B, tablica laboratoryjna (0.81, −0.03, 0.46), pozycja wstępna
przesunięta o 39 mm / 3°, dwie czerwone plamy zakłócające): błąd 0.4 mm / 0.02°, reprojekcja
0.06 px; z zasłoniętym jednym grzybkiem 0.4 mm. Bag syntetyczny (tablica obrócona 4° / 2°, szum
obrazu): błąd < 1 mm / 0.2°. Rzeczywiste obrazy nie były jeszcze sprawdzane: niepewne są kolor
grzybków przy oświetleniu areny, odblaski, zasłanianie przez palce chwytaka i obciążenie środka
ciężkości przy patrzeniu pod kątem (kopuła grzybka, kilka mm).

**Użycie.**
- `ros2_bridge/tools/cap_probe.py` — pomiar na żywo lub z bagu (`/joint_states`, `/kinova_color`,
  `/kinova_color_camera_info` (nazwa w labie wg bagu z 21.11), opcjonalnie głębia), wypisuje gotowe `--board x,y,z[,rx,ry,rz]`
  i zapisuje obraz z naniesionymi grzybkami i maskę;
- most: `--board caps --board-prior x,y,z` — pomiar przed bazowaniem (z pozy widzącej tablicę);
- okno nadzorcy: przycisk „Measure (caps)” przy polu tablicy (pole = pozycja wstępna, wynik wpisany
  w pole, obraz w `logs/hw/<data>/caps_*.png`); z pozy pomiarowej (do 45° od zapisanej pozy) okno
  pozwala wrócić do najbliższej zapisanej pozy (Home) z potwierdzeniem.

Sprawdzone: test własny modułu, `cap_probe` na bagu syntetycznym, most w trybie `caps` i okno bez
ekranu na syntetycznej kamerze (izolowany RMW).

### 6.86. Test mostu z P85B na atrapie z fizyką (2026-11-26)

**Poprawka atrapy.** W `rl_start` staw j5 atrapy opadał o 15.6° w 8 s przed startem mostu (most
słusznie odmawiał startu). Przyczyna: serwo PD z ograniczonym nawinięciem (`windup` 0.01 rad)
używa tylko diagonalnego bloku bezwładności ramienia — na nadgarstku siła trzymania < 0.5 N·m —
a referencja była przeciągana za stawem, gdy zakłócenie (sprzężenie bezwładnościowe z drgającymi
palcami zamkniętego chwytaka; momenty więzów, bierne i napędów na stawach ramienia = 0) przekraczało
tę siłę. Dodany człon całkujący z momentem ograniczonym do 3 N·m (siła docisku do grzybka nadal
ograniczona): dryf 0.4° i stały.

**Diagnoza offline (bez ROS).** Obserwacja budowana przez most (`ObsCore.build`) w stanach epizodu
treningowego (P85B, podstawa 0.195 m): brak różnic > 1e-3 w żadnej składowej, różnica akcji ≤ 0.0035.
Pętla mostu (RefPlant → twist) z idealnym ramieniem w scenie z kontaktami i tablicą w miejscu
laboratoryjnym: 5/5 w 149 krokach. Warianty bez kontaktów nie są miarodajne — polityka korzysta
z oporu grzybka.

**Sposób wciskania w symulacji.** Grzybki narożne polityka wciska pod kątem 48–64° między osią
chwytaka a osią grzybka, z punktem chwytu 6–11 cm od grzybka (bokiem palców); tylko środkowy
na wprost (6–7°). Model grzybka zalicza każdy ruch wzdłuż osi; rzeczywisty E-stop wymaga pchnięcia
15–35 N z zatrzaskiem — wciśnięcie bokiem może nie zadziałać (zbieżne z podważaniem od dołu 25.11).

**Seria na atrapie** (`mock_labpy --plant sim --base-height 0.195`, opóźnienie sprzętu 60 ms + 65 ms,
most `--scene p85b --backend labpy --board 0.8169,0,0.445 --sequence 0,1,2,3,4 --press-topic
/estop_pressed --wall-x -0.015`, 12 przebiegów): 8/12 z kompletem, 51/60 wciśnięć (85 %); czas
kompletu 266–710 kroków (33–88 s, mediana ok. 48 s; w symulacji przy d=0 średnio 208 kroków).
Porażki: btn2 (lewy górny) do limitu 400 kroków w 2 przebiegach (i w pierwszym, osobnym), ze stawem
j3 bliskim wyprostu (osobliwość łokcia) i chwytakiem obróconym o 60–90°; 3 przebiegi zakończone przez
wirtualną ścianę (ramię 22–45 mm poza granicą: bok lub góra/dół), po zgubieniu orientacji (60–90°). Pętla ROS nie jest deterministyczna: pierwszy
przebieg 2/5, powtórzenie 5/5. Bez opóźnienia (2 przebiegi) 5/5.

Odniesienie w symulacji przy opóźnieniu jednego kroku (d=1, h=0.20 m, n=100, ta sama nakładka):
100/100, 267 kroków do sukcesu, kontakt z tablicą 4.1 kroku/ep (80/100 ep.), Spot 1/100. Samo
opóźnienie nie tłumaczy więc wyniku atrapy (85 % wciśnięć, mediana ok. 390 kroków); różnica leży
w wykonaniu twistu (RefPlant + serwo atrapy + TCP 0.20 m) względem OSC w treningu. Do wyjaśnienia
przed kolejnym labem; wynik atrapy jest oszacowaniem ostrożnym, nie dowodem.

### 6.87. Ramię P85S: wciskanie na wprost (chmura, start 2026-11-26)

**Uzasadnienie.** P85B wciska grzybki narożne bokiem palców (48–64° między osią chwytaka a osią
grzybka, 6.86); rzeczywisty E-stop z zatrzaskiem wymaga pchnięcia 15–35 N wzdłuż osi. Wciskanie na
wprost daje też siłę osiową na narzędziu jako sygnał wykrycia wciśnięcia (szczyt, potem spadek po
zatrzaśnięciu), bez dostępu do styków.

**Zmiana środowiska** (`press_align_max_deg`, jedyna zmiana względem P85B): gdy kąt między osią
chwytaka a osią grzybka przekracza próg, grzybek nie przesuwa się w głąb (model zaklinowanego
grzyba; w haku fizyki, w każdym podkroku, może tylko wracać na sprężynie), a wciśnięcie nie jest
zaliczane. Sama bramka zaliczenia nie wystarczała: zatrzask przy 6 mm (zaliczenie 5.9 mm)
zostawiłby grzybek wciśnięty krzywo i zaliczony później dowolnym dotykiem.

**P85B w nowej regule bez dotrenowania** (n=20 planowane, przerwane po wyraźnym obrazie;
h=2000, d=0, `rl_start`):

| próg | h 0.20 m | h 0.40 m |
|---|---|---|
| 65° | 20/20 | 20/20 |
| 45° | 8/11 | 2/8 |
| 30° | 0/7 | 0/7 |
| 20° | 0/7 (0–1 wciśnięć) | 0/7 |

**Bieg.** Start z P85B 166 623 552, +16M, cel 182 623 552, `kinova-arm-p85s` (c2d-highcpu-32);
kurikulum progu 65° → 20° przez 10M (początek = punkt startowy, więc wznowienie je kontynuuje),
potem 6M przy 20°. Ewaluacja w trakcie treningu przy 20° (na starcie bliska zera z konstrukcji).
Hiperparametry jak P85B. Próg 20° (składowa osiowa cos 20° = 0.94) jest założeniem do sprawdzenia
siłą zmierzoną na sprzęcie. Kryterium (zapisane w `training/configs/arm_p85s.yaml` przed startem):
n=100, h=2000, d=0, `rl_start`, scena P85S przy 20°, podstawa 0.20/0.40/0.62 m: sukces ≥ 95/100,
kontakt z tablicą ≤ 2.0 kroku/ep, kontakt ze Spotem ≤ 5/100 epizodów, czas do sukcesu ≤ 800 kroków;
raportowane: d=1, kąt przy każdym wciśnięciu, seria mostu na atrapie.

**Wykrywanie wciśnięcia siłą.** Sterownik labu publikuje tylko pozycje stawów.
`ros2_bridge/tools/kortex_wrench_pub.py` otwiera własną sesję Kortexa i wyłącznie odczytuje
`BaseCyclic.RefreshFeedback()` (bez komend, kod labu bez zmian): `/kinova_tool_wrench`
(siła/moment zewnętrzny na narzędziu, estymata Kortexa) i `/kinova_joint_torques` (momenty
stawów). Próg do ustalenia z nagrania wciśnięć na wprost i samych dotknięć. Sprawdzony lokalnie
w trybie syntetycznym (40 Hz).

### 6.88. Lab 2026-11-27: pomiar tablicy, kalibracja kamery, pierwszy bieg P85B na sprzęcie

**Wynik P85S.** Do ~177.6M brak sukcesów przy 20°. Długość epizodu w treningu
rosła od początku kurikulum: 244 kroki przy 65°, 395 przy 60°, 714 przy 51°, 1370 przy 47°,
~2000 (horyzont) od ~38°. Polityka nie nadążała za kurikulum na żadnym odcinku, więc restart
z punktu kontrolnego przy ~50° nie usuwa przyczyny.

**Scena.** Spot leżący, spód podstawy ramienia 18.5 cm nad podłogą. Temat `camera_info` w labie
to `/kinova_color_camera_info` (poprawione w `labpy.py` i `cap_probe.py`). Obraz 640×480,
`camera_info`: fx 653.7, fy 651.9, cx 311.8, cy 232.4.

**Poza pomiarowa.** Z Home dwa dolne i lewy górny grzybek są poza kadrem, z `nuc` oba górne.
Wszystkie pięć mieści się w kadrze w punkcie 0.22 trasy stawowej nuc→Home
(`kortex_poses.py goto-angles 0 281.0 216.1 0 324.4 90`).

**Dopasowanie bez wartości wstępnej.** Przy wartości wstępnej przesuniętej o ~10 cm zachłanne
przypisanie plam do grzybków było błędne (stały błąd reprojekcji ~64 px na ~300 klatkach).
Dodano przegląd wszystkich przypisań (SQPnP + LM, co najmniej 4 grzybki). Krzyżak jest symetryczny
co 90°, więc spośród dopasowań w progu wybierany jest obrót najbliższy wartości wstępnej. Klatka
surowa z K i kątami zapisywana do `*_raw.npz`.

**Pomiar dotykiem.** Zamknięte końcówki palców 2F-85 kolejno na szczytach grzybków, odczyt pozy
z Kortexa (TCP w Web App 0.20 m, końcówki palców 0.150 m od kołnierza; `logs/hw/2026-11-27/touch_caps.json`).
Środkowy grzybek (na wprost, oba palce): (0.669, 0.010, 0.457) m w ramie podstawy; miarka:
(0.695, 0, 0.470). Tablica dopasowana do pięciu punktów: środek tylnej ściany (0.827, 0.029, 0.458),
obrót 6° (odchylenie 5.4°, pochylenie 1.8°), residua 4–15 mm. Rozstaw grzybków zmierzony miarką
(23 cm sąsiednie, 32 cm po przekątnej) zgodny z modelem (23.1 / 32.7 cm). Tablica mieści się
w obwiedni P85B (reguła postoju dla podstawy 0.185 m: x 0.812, z 0.455).

**Błąd kamery.** `cap_probe` z ekstrynsyką z URDF i K z `camera_info` dawał środkowy grzybek
w (0.748, 0.011, 0.396), tj. ~8 cm za daleko i ~6 cm za nisko, oraz pochylenie tablicy 11–13°.
FK zgodne z Kortexem w pozie pomiarowej (1.0°, 6 mm), więc błąd nie pochodzi z kinematyki.
Dopasowanie do punktów dotyku: obrót kamery ~4.5° wokół osi x kamery i ~2° wokół osi optycznej
oraz fx ≈ 585 (−10 %); z tą poprawką tablica wychodzi 1.3 cm od pomiaru dotykiem. Poprawka
wyznaczona z jednej pozy kamery, niezweryfikowana na drugiej i niewpisana do kodu. Do potwierdzenia
fx: odczyt parametrów modułu wizyjnego (`kortex_poses.py intrinsics`, 2026-12-03) dał dla 640×480
fx 653.68, fy 651.86, dystorsja 0, czyli te same wartości co `camera_info`; fx ≈ 585 z dopasowania
nie ma potwierdzenia (z jednej pozy fx i odległość są słabo rozróżnialne).
W pozach dotyku narożnych grzybków położenie końcówek palców z FK różni się od Kortexa o 11–24 mm
(w pozie środkowego 7.7 mm) — do wyjaśnienia.

**Bieg P85B na sprzęcie** (most `--scene p85b --backend labpy --board 0.827,0.029,0.458`, 8 Hz,
nadzorca ręczny, ~12 s, 99 kroków). Twist wykonywany wiernie: wzmocnienie 0.93–0.98, zgodność
kierunku cos 0.99, opóźnienie ~1 krok; podejrzenie z atrapy (6.86) o rozbieżność w wykonaniu twistu
nie potwierdziło się. btn0: końcówki palców ~4 cm w lewo od punktu dotyku i ~3 cm za płaszczyzną
szczytu, siła 27–50 N, brak zatrzasku. btn1: krążenie 3–10 cm od grzybka, krótki styk ~23 N.
W chwili zatrzymania siła 96 N z punktem chwytu w puszkach (x 0.80); wirtualna ściana (15 mm przed
tylną płytą) nie chroni puszek, które wystają 4–8 cm przed płytę. Wynik: 0/5.

**Wciśnięcie ręczne** (Deck, środkowy grzybek, na wprost): szczyt siły 55–57 N, zatrzask zadziałał;
szum siły w spoczynku ~3 N, w ruchu swobodnym 5–10 N. Siła z `tool_external_wrench` Kortexa jest
wyrażona w ramie podstawy (nacisk wzdłuż osi narzędzia = +x podstawy pojawił się jako −55 N na x);
etykieta w `kortex_wrench_pub.py` poprawiona na `base`. Końcówki palców przy tym wciśnięciu
i przy styku btn0 w biegu P85B wypadały w y ≈ 0.05 m, przy pomiarze dotykiem y = 0.010 m —
możliwe przesunięcie tablicy lub Spota po pomiarze dotykiem, niesprawdzone.

Do zrobienia: stop siłowy w moście (próg wzdłuż osi narzędzia), wolne wciśnięcia do wyznaczenia
progu zatrzasku, wciśnięcia pod kątem (~30°, ~50°), weryfikacja poprawki kamery na drugiej pozie.

### 6.89. Ramię P85A: mapa wykonalności wciśnięcia na wprost i kurikulum adaptacyjne (2026-11-29)

Bieg P85S (6.87) zakończono na 182.63M bez sukcesów przy 20°. Sprawdzono, czy przyczyną jest
geometria: dla każdej wysokości podstawy (0.18–0.65 m, 10 punktów) i każdego grzybka szukano IK
(gałąź „przednia”, ze startu rl_start) dla osi chwytaka odchylonej od osi grzybka o 0–60° co 5°
(azymut co 45°), z końcówkami palców na grzybku, w granicach stawów, bez kolizji ze Spotem
i tablicą. Minimalne wykonalne odchylenie [°], btn0…btn4:

| wysokość [m] | btn0 | btn1 | btn2 | btn3 | btn4 |
|---|---|---|---|---|---|
| 0.18 | 5 | 10 | 10 | 10 | 5 |
| 0.25 | 5 | 10 | 5 | 10 | 10 |
| 0.30 | 0 | 0 | 0 | 0 | 0 |
| 0.35 | 0 | 0 | 0 | 0 | 0 |
| 0.40 | 5 | 10 | 10 | 10 | 10 |
| 0.45 | 5 | 0 | 5 | 5 | 10 |
| 0.50 | 0 | 0 | 0 | 15 | 40 |
| 0.55 | 0 | 0 | 0 | 20 | 20 |
| 0.60 | 0 | 0 | 0 | 40 | 25 |
| 0.65 | 0 | 0 | 0 | 40 | 30 |

Do ~0.45 m wciśnięcie w granicach 10° jest wykonalne dla wszystkich grzybków; przy wysokiej
podstawie dolne narożne grzybki (btn3, btn4) wymagają 20–40°. Stały próg 20° był więc dla części
epizodów niewykonalny, a harmonogram 65→20° w 10M nie czekał na politykę (od ~41° epizody
dochodziły do horyzontu). Wartości są górnymi oszacowaniami (siatka 5°/45°, skończona liczba
startów IK).

Zmiany w P85A (`training/configs/arm_p85a.yaml`, start arm_p85b 166.62M, budżet +20M):
- **podłoga per grzybek** `press_align_floor_deg`: próg dla grzybka i = max(próg globalny,
  podłoga(i, wysokość)), podłoga = minimum z mapy + 10°, interpolacja liniowa po wysokości;
  efektywnie dotyczy tylko btn3/btn4 powyżej ~0.45 m (np. 50°/37° przy 0.62 m);
- **kurikulum adaptacyjne** (`PressAlignAdaptive`): próg startuje od 65° i maleje o 2.5° tylko,
  gdy ≥ 80 % z ostatnich 400 epizodów treningowych kończy się sukcesem; poniżej 30 % rośnie
  o 2.5° (nie ponad start). Stan zapisywany w `checkpoints/press_align_state.json` (synchronizowany z GCS razem z checkpointami), `--resume` go podejmuje.

Kryterium (zapisane przed biegiem, n=100, h=2000 przy 8.065 Hz, d=0, scena P85A: 20° + podłoga,
wysokości 0.20/0.40/0.62): sukces ≥ 95/100 na każdej wysokości, kontakt z tablicą ≤ 2.0 kroku/ep,
kontakt ze Spotem ≤ 5/100, czas do sukcesu ≤ 800 kroków. Reguła postępu: próg ≤ 45° w ciągu +6M
kroków, inaczej bieg zatrzymany. Test dymny lokalnie (2 envy, okno 2 epizodów): próg 65→55°
w ~6k kroków, wznowienie podejmuje próg z pliku stanu.

**Przebieg P85A** (VM c2d-highcpu-32, 29–30.11): próg 65→50° w 1.3M kroków (sukces w oknie 0.99→0.82),
następnie 7.5M kroków przy 50° (sukces 0.70–0.75), 47.5° przy 175.4M, 45° przy 178.6M. Ewaluacja przy 20°
z podłogą (n=20, h=2000): każdy epizod do horyzontu. 23 % aktualizacji PPO przerywanych przez `target_kl`
już w pierwszej epoce (P85S 26 %, P85B 5 %). Reguła postępu niespełniona (przy +6M próg 50°), bieg
zatrzymany przy 180.62M; checkpointy w `gs://…/arms/arm_p85a/`.

### 6.90. Ramię P85K: shaping kierunku podejścia (2026-11-30)

P85A pokazało, że sam próg zaliczenia (wciśnięcie liczy się tylko przy osi w granicy) daje sygnał
o wyrównaniu wyłącznie w chwili udanego wciśnięcia. P85K dodaje do P85A jeden człon: shaping
potencjałowy kierunku podejścia

Φ = k · exp(−d / 0.10 m) · exp(−max(0, α − α_min,i) / 10°),  r_dir = Φ(s′) − Φ(s),

gdzie d to odległość punktu chwytu od szczytu bieżącego grzybka, α to kąt osi chwytaka do osi
grzybka, α_min,i to podłoga geometryczna grzybka przy danej wysokości (6.89). Przy zmianie celu
różnica nie jest naliczana. Człon jest potencjałowy, więc nie zmienia polityki optymalnej; płaci
za wyrównywanie osi w pobliżu grzybka. k = 25 = premia za wciśnięcie.

Skala zmierzona na P85B przy progu 45° (4 epizody, h=2000): przy k=10 Σr_dir = 2–5 na epizod wobec
surowej nagrody −400 … −1340; ujemną część dominuje kara za zmiany akcji (~1000–1200 na epizod),
kontakt z tablicą 85–230, Spot 0. Kąty wciśnięć P85B przy progu 45°: 18–46°, narożne grzybki
41–46°. Stąd k podniesione do 25.

Config `training/configs/arm_p85k.yaml`: start arm_p85b 166.62M, budżet +20M, kurikulum
adaptacyjne i podłoga jak w P85A. Kryterium i reguła postępu (≤45° w +6M) jak w P85A.

### 6.91. Lab 2026-12-03: kąt zatrzasku, FK względem Kortexa, kamera

**Zatrzask pod kątem.** Trzy powolne wciśnięcia środkowego grzybka (btn0) z Decka, siła z `kortex_wrench_pub`
(`logs/hw/2026-12-03/2026-12-03_sila`); kąt między osią chwytaka a osią grzybka, siła wzdłuż osi grzybka:

| kąt [°] | szczyt siły [N] | zatrzask |
|---|---|---|
| 3 | 61 | tak |
| 30 | 43 | tak |
| 52 | 34 | tak |

Próg 20° przyjęty w P85S/P85A/P85K (6.87) był założeniem i nie ma potwierdzenia w tym pomiarze.
Druga seria (`2026-12-03_sila2`): cztery wciśnięcia przy 47–52°, pchnięciem i z przesuwaniem palców, szczyt siły
~30–50 N, wszystkie z zatrzaskiem. Razem 7/7, w tym 5/5 przy 47–52°. Przed zatrzaskiem siła utrzymywała się na
~20–25 N, więc próg 40 N pominąłby część wciśnięć. Ograniczenia: tylko btn0, sterowanie ręczne. Przy wciśnięciu na wprost
końcówki palców weszły ~27 mm za szczyt przy skoku ~6 mm, więc tablica lub Spot ustąpiły pod naciskiem.

**Tablica z dotyku.** Środek (0.847, −0.003, 0.461) m, obrót ~5°, rms 9 mm. W trakcie pomiaru ramię
przeważyło leżącego Spota (dojazd do btn3); btn0 przed i po korekcie różni się o 8 mm.

**FK względem Kortexa.** Różnica pozycji TCP 7 mm przy btn0 i 8–27 mm przy narożnych (do 3.5°). Stałe offsety
stawów (−0.59, 1.03, −0.32, −0.45, 1.41, 0.10)° zmniejszają ją do 1–5 mm, także w walidacji krzyżowej
27.11 ↔ 3.12, ale nie poprawiają dwóch póz z 18.11. Offsety niewpisane do mostu.

**Kamera.** Kortex podaje to samo K co `camera_info` (fx 653.68). Z ośmiu póz (`2026-12-03_calib`) tablica
wychodzi ~2 cm od dotyku z offsetami FK i ~5 cm bez nich; błąd reprojekcji ~5 px, w pozach bocznych większy.
Poprawka niegotowa do użycia. Środek czerwonej plamy narożnego grzybka nie jest jego szczytem (widać bok).

**Sprostowanie do 6.88.** P85B jechał 27.11 z tablicą z dotyku (bez obrotu), więc pudła ~4 cm przy btn0
nie tłumaczy kamera; przyczyna niewyjaśniona.

### 6.92. Pierwsze wciśnięcie grzybka przez politykę na sprzęcie i ogranicznik siły (2026-12-03)

**Korekta tablicy.** W `rl_start` FK mostu zawyża pozycję TCP o 20 mm w pionie (łącznie 22.7 mm); offsety stawów
wyznaczone z samych dotknięć (6.91) zmniejszają błąd do 2.7 mm w pozie spoza dopasowania. W okolicy grzybków błąd
jest stały (−7, −1, +20) mm, więc tablicę podano w ramie FK: `--board 0.840,-0.004,0.482,-0.0681,0.0035,0.0506`.
Bieg 27.11 celował przez to ~2 cm za nisko i został przerwany po 43 krokach na btn0; w symulacji (P85B, podstawa
0.185 m, d=0, limit 700 kroków) btn0 jest wciśnięty do 43. kroku w 3/10 epizodów (mediana 51, maks. 123),
a komplet w 10/10.

**Bieg** (`run2.csv`, P85B, 8.065 Hz, 138 kroków, nadzór ręczny): btn0 zatrzaśnięty po 9.2 s (szczyt 76 N).
Przy btn1 palce minęły grzybek o ~5 cm i zaklinowały się przy puszce; siła 128 N, Spot przesunięty, brak zatrzasku.
btn2 rozpoczęty, bieg zatrzymany. Przyczyna wysokiej siły: w treningu OSC ustępuje pod kontaktem, a sterownik
labu wykonuje twist sztywno.

**Ogranicznik siły** (`core/force_guard.py`, `--force-limit`, domyślnie 70 N): od 40 N składowa prędkości w stronę
kontaktu maleje, przy 70 N jest zerowa, ruch od kontaktu i wzdłuż niego pozostaje; od 100 N koniec biegu. Siła z
`kortex_wrench_pub.py` (40 Hz), filtr działa także między krokami polityki. Bez tematu siły most nie rusza
(`--force-limit 0` wyłącza; potrzebne na atrapie). Sprawdzony testem jednostkowym, nie na ramieniu. Przy btn1 siła
rosła z 40 do 100 N w 0.22 s, więc możliwe jest zatrzymanie biegu zamiast samego spowolnienia.

**Drugi bieg** (`run4.csv`, tablica zmierzona ponownie: kamera i dotyk zgodne do 5 mm, 0.5 cm od postoju treningowego,
ogranicznik siły włączony): przy btn0 palce weszły obok grzybka i oparły się o puszkę i ramię krzyża; szczyt 74 N
(poprzednio 128 N), siła spadła poniżej 30 N w ~0.15 s, mimo to leżący Spot się przesunął. Ruch ramienia opóźniony
względem komendy o 120 ms (jeden krok, w zakresie treningu [0, 1]), wzmocnienie 0.95. Podstawa w symulacji jest
nieruchoma, a na sprzęcie przesuwa się przy siłach zbliżonych do potrzebnych do zatrzasku (30–61 N).

### 6.93. Kalibracja ramienia i kamery na stanowisku (2026-12-03)

Plik `ros2_bridge/core/lab_calib.py` zawiera dwie poprawki wyznaczone z dotknięć grzybków i zdjęć z nadgarstka:

- **Offsety stawów** (−0.46, 1.05, −0.29, −0.41, 1.45, 0.22)°: różnica FK–Kortex spada z maks. 27 mm do 4–9 mm
  w grupach pominiętych w dopasowaniu (wyjątek: dwie pozy z 18.11, 9 → 11 mm). Most dodaje je do kątów zmierzonych.
- **Kamera**: obrót ~3.8° i przesunięcie (9, −8, −19) mm względem montażu z URDF; środek czerwonej plamy leży
  13 mm za szczytem grzybka. Dopasowanie na jednym ustawieniu tablicy.

Błąd położenia btn0 z `cap_probe` względem dotyku (ustawienia nieużyte w dopasowaniu): 48 → 12 mm i 54 → 9 mm
(3.12), 111 → 29 mm (27.11, inna poza ramienia). Parametry z Kortexa potwierdzają fx 653.68 (6.91).

`cap_probe` i `--board caps` podają tablicę w ramie prawdziwej; wartości z 6.92 (`0.840,…`, `0.816,…`) były podane
w ramie FK bez offsetów i nie pasują do nowego kodu. Wartość początkowa obrócona o ponad 30° jest ignorowana,
a wynik obrócony o ponad 30° odrzucany. Atrapa: `--mock` (bez offsetów i ogranicznika siły). Sprawdzone na atrapie
kinematycznej; nieuruchomione na ramieniu.

**Siła uderzeń polityki w symulacji** (P85B, podstawa 0.185 m, d=1, 10 epizodów, limit 700 kroków): komplet 10/10,
szczyt siły ramienia na tablicę i grzybki mediana 137 N, maks. 200 N. Spowolnienie akcji do 30 % w odległości 15 cm
zmniejsza szczyt do 81 N, ale komplet spada do 1/10; do 50 % w odległości 10 cm: komplet 8/10, szczyt bez zmian
(mediana 136 N, maks. 355 N).

### 6.94. Poprawka atrapy i siła uderzeń polityki z ogranicznikiem (2026-12-03)

Palce zamkniętego chwytaka w `mock_labpy` drgały w kontakcie ze sobą (do 47 rad/s) i szarpały ramieniem do pierwszego
kontaktu z grzybkiem; są teraz sztywne, a atrapa publikuje siłę kontaktu. Wpływ na serię z 6.86 (85 %) niesprawdzony.

Polityka P85B na tej atrapie (podstawa 0.185–0.205 m, grzybki 0–2, 12 układów, błąd tablicy ±1 cm, limit 40 s na
grzybek): z ogranicznikiem siły 12/36 wciśnięć, 9/12 biegów przerwanych przez próg 100 N; bez ogranicznika 30/36,
mediana szczytu siły 114 N. Polityka nie była trenowana z ograniczeniem siły.

### 6.95. Śledzenie tablicy przy przesuwającym się Spocie (2026-12-03)

Skalibrowana kamera nadgarstka wskazała btn0 z różnicą ~6 mm względem palców ustawionych przy grzybku. W trakcie biegów
polityki co najmniej 4 grzybki nie były widoczne w żadnej klatce, więc kamera ta nie śledzi tablicy w ruchu. Przednie
kamery leżącego Spota widzą podłogę. Leżącego Spota przesunięto ręką: ruch boczny z obrotem odometria wykryła (różnica
przewidywanego położenia btn0 względem kamery ~8 mm), przesunięcia do tyłu o ~32 mm nie wykryła wcale. Nacisk na
grzybek odpycha Spota właśnie do tyłu, więc po wciśnięciu tablicę trzeba mierzyć ponownie. Stojący Spot niesprawdzony.

**Sprawdzenie na pięciu grzybkach** (nowe ustawienie, `touch_caps4.jsonl`): różnica kamera–dotyk 4–6 mm dla btn0
i 18–24 mm dla narożnych (granica przyjęta przed pomiarem: 15 mm, spełniona tylko dla btn0). Same dotknięcia narożnych
odbiegają od znanej geometrii tablicy o 7–17 mm. Kamera zawyża skręt tablicy o 5–7° w trzech ustawieniach, ale stała poprawka,
oceniana na ustawieniu pominiętym w dopasowaniu, pomogła tylko w jednym z trzech, więc nie została wprowadzona.

### 6.96. Ramię P85F: trening w obwiedni mostu (przygotowane 2026-12-03)

Na sprzęcie palce wchodziły obok grzybka, opierały się o puszkę i odpychały Spota (6.92). Do środowiska dodano te same
ograniczenia, które ma most:

- `target_wall`: punkt chwytu nie wchodzi głębiej niż 2 cm za szczyt bieżącego grzybka, a prędkość w jego stronę jest
  ograniczona do odstęp / 0.25 s; za ścianą ramię jest wycofywane 5 cm/s;
- `force_guard`: ogranicznik siły 40–70 N z opóźnieniem 0.1 s; siła powyżej progu kończy epizod jako porażkę;
- `ForceStopAdaptive`: próg 150 → 80 N, o 5 N w dół tylko przy ≥ 85 % sukcesów w 200 epizodach.

P85B bez treningu w tym środowisku (n=8, h=1200, d∈[0,1], bez progu kończącego):

| wariant | komplet | szczyt siły (mediana) |
|---|---|---|
| bez ograniczeń | 8/8 | 132 N |
| ogranicznik | 8/8 | 113 N |
| ogranicznik + ściana 3.5 cm | 8/8 | 97 N |
| ogranicznik + ściana 2 cm | 7/8 | 60 N |

Na atrapie ze sztywnym serwem (12 układów, grzybki 0–2, próg 100 N) sama ściana dała tylko 11/36 → 16/36 wciśnięć:
ramię w treningu (OSC) ustępuje pod kontaktem bardziej niż sterownik labu, więc wynik treningu trzeba ocenić także tam.
Config `training/configs/arm_p85f.yaml` (start arm_p85b 166.62M, +6M, kryterium w nagłówku). Test dymny wykonany, trening nieuruchomiony.

### 6.97. Zanik stawów ramienia przy działającym sterowniku Spota (2026-12-03)

Przy włączonym sterowniku Spota `/joint_states` z ramienia zanika na ok. 3,0 s (8 razy w nagraniach 86 s i 50 s). Bez sterownika
Spota przerw nie było, także z działającym `kortex_wrench_pub` (obserwacje po ~13 s). Przyczyna niepotwierdzona. Most kończy bieg,
gdy dane stawów są starsze niż 300 ms. Biegi wykonuje się z wyłączonym sterownikiem Spota; na zawodach oba muszą działać razem.
Szczegóły i sposób sprawdzenia: `docs/PROBLEM_spot_driver_joint_states.md`.

**Pomiar tablicy bez dotyku.** `cap_probe` zakłada, że tablica stoi prosto przed ramieniem (tolerancja obrotu 2°) i odrzuca pomiar
z ponad 55 cm od środkowego grzybka. Błąd narożnych względem dotyku: 17 → 13 mm (3.12, 14:00) i 15 → 12 mm (3.12, 16:29); środkowego
17 → 13 mm i 9 → 6 mm. Z 35–50 cm błąd środkowego wynosił 6–19 mm, z 66 cm (27.11) 38 mm. Skręt pozostaje zawyżony o 3–5°.

**Bieg P85B po kalibracji** (`run6.csv`, 2026-12-03, ściana 2 cm, ogranicznik siły, 74 kroki): 0 zatrzaśniętych grzybków. Oznaczenia
„pressed” w csv zadano ręcznie po nietrafieniach (po 47 i 25 krokach), więc nie są wciśnięciami. Według danych mostu chwytak mijał
btn0 i btn1 o 3–4 cm. Siła dochodziła do 69 N; między pomiarami przed biegiem i po nim tablica zmieniła położenie o 39 mm w bok.

**P85F: uruchomienie i ocena.** `training/run_p85f.sh` (start, wznowienie, stan, stop) oraz `training/eval_p85f.py` (kryterium z nagłówka configu).
Punkt odniesienia P85B w scenie P85F (n=8 na wysokość, h=2000, d=0, próg 80 N): 6/8, 5/8, 7/8 przy podstawie 0.20, 0.40, 0.62 m.

### 6.98. P85F: wynik treningu (2026-12-04)

Trening na PC (16 envów, 326 kroków/s) do 172.62M. Próg siły zszedł ze 150 do 105 N już na 167.85M i dalej się nie zmienił (sukces 0.76–0.80
w treningu, potrzebne 0.85), więc docelowe 80 N nie zostało osiągnięte. Ocena: n=100 na wysokość, horyzont 2000, d=0, próg 80 N, scena P85F:

| podstawa [m] | P85F sukces | P85B sukces | P85F mediana szczytu siły [N] | P85B | P85F kontakt ze Spotem | P85B |
|---|---|---|---|---|---|---|
| 0.20 | 75 | 49 | 61 | 59 | 1 | 5 |
| 0.40 | 67 | 59 | 71 | 67 | 1 | 1 |
| 0.62 | 54 | 48 | 74 | 82 | 2 | 0 |

**Kryterium niespełnione** (sukces ≥ 90/100 i mediana siły ≤ 60 N na każdej wysokości). Na sztywnej atrapie (12 biegów po btn0–btn2, podstawa
0.185–0.205 m, ściana 2 cm, ogranicznik siły, stop 100 N, limit 40 s na grzybek): P85F 28/36 wciśnięć i 5/12 biegów przerwanych siłą,
P85B 16/36 i 8/12. Dwa biegi pełnego mostu ROS na atrapie: po 3/3 grzybki zatrzaśnięte, szczyt 45–47 N; w jednym btn0 został wciśnięty przypadkowo,
gdy celem był btn1. Atrapa ma nieruchomą podstawę, więc przesuwania Spota nie odtwarza. Model: `models/arm_p85f.zip`, scena `p85f` w GUI.

### 6.99. Górne narożne grzybki: zatrzask, siła, przesunięcie Spota (2026-12-04)

Wciśnięcia ręczne z Decka, Spot leżący (`logs/hw/2026-12-04/2026-12-04_narozne`, 349 s): 5 na btn1 (prawy górny) i 6 na btn2 (lewy górny), wszystkie
z zatrzaskiem według operatora; w 7 przypadkach na nagraniu widać odblokowywanie ręką. Kąt chwytaka do osi grzybka (błąd ok. 5°): btn1 59, 33, 61, 73, 22°,
btn2 31, 29, 48, 48, 10, 61°. Razem z btn0 (6.91) zatrzask działa do ok. 70°.

**Siła.** Wiarygodna tylko w trzech wciśnięciach: 25, 24 i 19 N. W pozostałych ośmiu (9–13 N) łokieć był prawie wyprostowany (j3 w granicach ok. ±7°,
najmniejsza wartość osobliwa jakobianu ≤ 0.02) i estymata siły Kortexa jest tam zaniżona. W biegach polityki 3.12 j3 wynosił od −144° do −73°, więc
ogranicznik siły w moście pracował poza tym obszarem.

**Przesunięcia.** (1) 126–129 s: podczas płynnego ruchu (prawdopodobnie zapisana pozycja) palce zaczepiły o btn1, siła wzrosła do ok. 84 N, potem palce się
ześlizgnęły; tablica względem ramienia przesunęła się o ok. 11 mm. (2) 145–149 s, pierwsze wciśnięcie btn2: ok. 25 mm w bok przy tej samej pozycji ramienia.
Przesuwa się też tło, więc ruszył się Spot, a nie sama tablica.

**Wykrywanie grzybków.** „Measure” nie znalazł tablicy (12:34): w innym świetle odcień grzybków wypadał poza próg. Nowe progi (H ≤ 6 lub ≥ 160, S ≥ 110,
V ≥ 25) znajdują tablicę na 23/23 zapisanych obrazach z 3.12 i 4.12 (poprzednie 19/23).

**Ocena ustawienia Spota.** „Measure” porównuje zmierzoną tablicę z zakresem treningu (`ObsCore.placement`: odległość, bok, wysokość) i pokazuje w GUI „OK”
albo potrzebne przesunięcie Spota. Granica skrętu 10° jest przyjęta, nie zmierzona (w treningu tablica nie była obracana). „OK” oznacza warunki jak w treningu,
a nie gwarancję wciśnięcia. Lista czynności przed biegiem: `docs/CHECKLISTA_bieg.md`.

### 6.100. Pierwsze biegi P85F na sprzęcie (2026-12-04)

**run2** (kolejność 0–4, 40 s): zatrzaśnięte btn0 (19 s) i btn1 (3 s) według operatora; btn2–btn4 nie, choć w csv mają znacznik „pressed” (zadany ręcznie).
Ramię wykonywało ok. 94 % zadanej prędkości. **run3** (27 s, 0 wciśnięć) jest nieważny: most zadawał ok. 0.19 m/s, a ramię jechało z 21 % prędkości
z run2 i szarpało. Prawdopodobna przyczyna: niezablokowany Steam Deck wysyłający równolegle zerowe komendy. Symulacja zer przy 20 Hz daje 20 % prędkości
i podobny rytm; bez nagrania tematu komend nie jest to potwierdzone.

**Bieg o 13:19** (`run3_1319.csv`, bag `2026-12-04_2118_p85f`; nadpisał `run3.csv` z biegu nieważnego): btn0 niewciśnięty przez 30 s, zatrzymany ręcznie.
Komendy wykonane w ok. 94 %. Tablica stała tam, gdzie zakładał most (środkowy grzybek do ok. 1 cm, z kamery), więc pudła nie wynikają z pomiaru. Polityka
przez cały czas jechała z ok. 0.19 m/s: 18 przejść bliżej niż 5 cm od grzybka, zwykle 1–4 cm obok osi. Raz (20.2 s) palce trafiły w środek, ale się z niego
zsunęły (33 N, bez zatrzasku). Dwa razy oparły się o obudowę obok grzybka (12 s: 65 N, 26 s: 61 N); po drugim razie tablica względem ramienia przesunęła
się o ok. 2.5 cm w bok (Spot się zsunął). Ogranicznik siły zeruje nacisk dopiero przy 70 N, więc temu nie zapobiegł.

Na sztywnej atrapie ten sam model wcisnął btn0 w 9/9 prób (limit 30 s, mediana 6.3 s, maks. 18.2 s); z błędem pomiaru ±15 mm lub skrętem 4–7° 6–9 z 9,
z przyciskiem 35 N 8/8. Atrapa jest więc łatwiejsza od sprzętu, a przyczyna różnicy nie jest ustalona.

### 6.101. Śledzenie tablicy kamerą w ruchu, ślizg Spota i strefa wolna – P85G (2026-12-05)

**Powód.** W biegu z 4.12 (13:19) położenie tablicy mierzono raz przed biegiem. Oparcie się chwytaka o obudowę przy 61–65 N przesunęło leżącego Spota o ok. 2,5 cm, a polityka dalej celowała w pozycję sprzed przesunięcia. Podobne podejście innego zespołu (percepcja w pętli, trening z ruchomością Spota) wskazało kierunek: kamera nie wchodzi do polityki, ale na bieżąco aktualizuje położenie celu względem ramienia.

**Śledzenie (`ros2_bridge/core/cap_track.py`).** Filtr Kalmana na przesunięciu tablicy d w układzie bazy ramienia; obrót pozostaje z pomiaru początkowego. Każda klatka z kamery nadgarstka koryguje d na podstawie widocznych czerwonych grzybków (często jednego). Znacznik czasu obrazu to chwila publikacji, nie wykonania zdjęcia, więc pozycję kamery liczy się ze stawów sprzed LAG = 0,24 s (dopasowanie na bagach z 4.12). Model dryfu 0,008 m/√s; przy 0,02 pojedynczy grzybek pozwalał filtrowi uciec o 5 cm wzdłuż promienia widzenia w 0,3 s. Przesunięcie ograniczone do 6 cm.

Weryfikacja offline na bagach z 4.12:
- nagranie kontrolne: odcinki z jednym grzybkiem w granicach 3 mm od pomiaru wielu klatek;
- bieg 13:19: zgodność z dopasowaniem okienkowym do ok. 1 cm, grzybki użyte w ok. 90 % klatek; ślizg Spota (60 N, 26,5 s) widoczny po ≤ 0,5 s jako −21…−22 mm (dopasowanie okienkowe −24 mm);
- przez cały bieg tablica znajdowała się 1,2–1,8 cm wyżej, niż wskazał pomiar początkowy;
- ścieżka mostu (`board.track_step`) daje te same wartości; ok. 5 ms na klatkę.

W moście: `--board caps --track`. Pełny test przez ROS nie został wykonany (bag zawiera tylko obraz skompresowany, most czyta surowy `/kinova_color`).

**Środowisko.** Dwie nowe opcje, domyślnie wyłączone:
- `board_slip`: siła nacisku ramienia na tablicę, przyciski lub ścianę powyżej progu losowanego na epizod z 35–65 N (pomiary ślizgu leżącego Spota) przesuwa tablicę poziomo wzdłuż nacisku o 5–15 mm, łącznie najwyżej 4 cm; obserwacja celu nadąża z opóźnieniem 2–4 kroków (0,25–0,5 s, jak śledzenie);
- `slow_zone`: prędkość punktu chwytu ograniczona w promieniu od przycisku docelowego; ten sam filtr w moście (`--slow-zone`, domyślnie z konfiguracji sceny).

**P85F zero-shot w nowej obwiedni** (n=20 na wysokość, h=2000, d=0, próg siły 80 N; podstawa 0,20 / 0,40; próg przed biegiem: ≥ 50 % sukcesu):

| wariant | 0,20 | 0,40 |
|---|---|---|
| bez zmian | 15/20 | 15/20 |
| tylko ślizg | 15/20 | 16/20 |
| ślizg + strefa 0,06 m/s, 8 cm | 3/20 | 6/20 |
| ślizg + strefa 0,08 m/s, 5 cm | 8/20 | 13/20 |
| ślizg + strefa 0,10 m/s, 5 cm | 10/20 | 18/20 |

Sam ślizg nie pogarsza P85F; strefa wolna tak. Wybrano 0,10 m/s w promieniu 5 cm.

**Kryterium P85G** (zapisane przed biegiem; n=100, h=2000 przy 8,065 Hz, d=0, start rl_start, env P85G ze ślizgiem i strefą, próg siły 80 N; podstawa 0,20, 0,40, 0,62): sukces ≥ 90/100 na każdej wysokości; mediana szczytowej siły ≤ 60 N; kontakt ze Spotem ≤ 5/100; mediana kroków do sukcesu ≤ 800. Raportowane, bez wpływu na ocenę: d=1, ten sam punkt bez ślizgu, seria na atrapie btn0. Reguła stopu: brak średniego sukcesu ewaluacji ≥ 0,6 w ciągu +3M kroków.


**Wynik P85G (2026-12-08).** Trening na laptopie, 8 środowisk, ok. 66 kroków/s, 172,62M → 178,62M (~25 h). Próg siły od początku 80 N. Ewaluacja w trakcie (n=20) 0,40–0,90 bez wyraźnego trendu. Ocena wg kryterium (ostatni punkt 178,62M; te same ziarna dla P85F w tym samym środowisku; n=100, h=2000, d=0, env P85G, próg 80 N):

| podstawa | P85G sukces | P85F sukces | P85G zatrzymania siłą | P85G mediana siły | P85G kontakt ze Spotem | P85G mediana kroków |
|---|---|---|---|---|---|---|
| 0,20 | 76/100 | 52/100 | 22 | 54 N | 0 | 286 |
| 0,40 | 79/100 | 74/100 | 20 | 57 N | 1 | 219 |
| 0,62 | 64/100 | 56/100 | 32 | 66 N | 2 | 218 |

Kryterium niespełnione: sukces poniżej 90/100 na każdej wysokości, mediana siły powyżej 60 N przy 0,62. Spełnione: kontakt ze Spotem i liczba kroków. Względem P85F w tej samej obwiedni poprawa +24 / +5 / +8 punktów; największa przy leżącym Spocie (0,20), dla którego zaprojektowano zmiany. Główną przyczyną porażek pozostaje przekroczenie 80 N (20–32 epizodów na 100). Model: `models/arm_p85g.zip`, scena p85g w moście i GUI; na sprzęcie nie testowany.

### 6.102. Przyczyna zatrzymań siłą P85G i ściana na wciśniętych przyciskach (2026-12-09)

**Diagnoza** (P85G, env P85G, h=2000, d=0, ziarna 10000–10099; podstawa 0,20: 22 zatrzymania, 0,62: 32). W chwili przekroczenia 80 N mediana 2–2,5 kroku od zmiany celu; chwytak 16–20 cm od nowego celu, palce na grzybku lub podstawie przycisku dopiero co wciśniętego, nowy cel niewciśnięty. Po zatrzaśnięciu ściana `target_wall` i strefa wolna przeskakują na następny cel i nic nie hamuje ruchu w zatrzaśnięty przycisk.

**Zmiana.** `target_wall.pressed_radius`: wciśnięty przycisk, przy którym chwytak jest bocznie bliżej niż promień, ogranicza ruch do przodu na poziomie zatrzaśniętego grzybka. Ten sam filtr w moście (`--pressed-wall`, domyślnie z konfiguracji sceny; grzybek zatrzaśnięty liczony 6 mm w głąb).

**Test zero-shot P85G** (kryterium przed testem: zatrzymania siłą co najmniej o połowę mniej, sukces nie niższy; n=50, h=2000, env P85G; podstawa 0,20 / 0,62): bez filtra 40/50 i 32/50, zatrzymania 10 i 17, mediana siły 54 i 66 N; z filtrem (4 cm) 42/50 i 34/50, zatrzymania 8 i 14, mediana siły 47 i 55 N. Kryterium niespełnione (27 → 22 zatrzymań). Filtr obniża medianę siły o ok. 10 N bez strat w sukcesie.

**Przebieg siły** przed pozostałymi zatrzymaniami (12 epizodów, podstawa 0,62, z filtrem): w 4 z 12 1–3 kroki po zatrzaśnięciu, w pozostałych 26–170 kroków później. Siła rośnie od 40 do 80 N w 14–290 ms, zwykle szybciej niż opóźnienie ogranicznika (0,1 s), więc ogranicznik nie zdąży zareagować. Nie są to impulsy jednego podkroku. Na sprzęcie zatrzaśnięcie wymagało 20–25 N (6.99).


**Test mostu na żywym ROS (2026-12-09)**, izolowana domena, `ros2 bag play` baga z 4.12 (`/joint_states`, `/kinova_color/compressed`), most `--no-send --track`:
- opóźnienie obrazu względem najnowszych stawów 0,00–0,07 s, wartości śledzenia jak offline;
- wykryto dwa problemy i je naprawiono:
  - w głównym wykonawcy ROS stawy (~300 Hz) zagładzały wywołanie kamery, klatki obsługiwane do 18 s później; kamera ma teraz własny węzeł i wątek;
  - czasy obrazu i stawów brane są ze znaczników nagłówków, czyli z jednego zegara na max1;
- śledzenie domyślnie używa `/kinova_color/compressed`, bo surowy obraz to ok. 13 MB/s przez Wi-Fi labu;
- klatki starsze niż 1 s są pomijane, a status pokazuje `lag` obrazu.

Checklista: `docs/CHECKLISTA_p85g.md`.

### 6.103. Lab 9.12: P85G na sprzęcie i ograniczenie bramki śledzenia (2026-12-09)

**Wynik** (P85G, horyzont 2400 kroków, ok. 8 Hz, Spot leżący, `--track`, Measure z `rl_look`): **7/11 celów** w 4 biegach. Bieg 3 to 3/3 w 27 s; btn0 wciśnięty w każdym biegu. Bagi: `logs/hw/2026-12-09/2026-12-09_23{34,54,58}_p85g*`, `2026-12-10_0031_p85g_4` (nazwy według zegara NUC, +8 h), csv `g2`–`g4`.

| bieg | sekwencja | btn0 | btn1 | btn2 |
|---|---|---|---|---|
| 1 | 0,1,2 | ✓ 59 s | ✓ 47 s | ✗ |
| 2 | 0,1,2 | ✓ 19 s | ✗ (10 obcięć siły 42–83 N) | – |
| 3 | 0,1,2 | ✓ 4 s | ✓ 19 s | ✓ 3,5 s |
| 4 | 0,1,2,3,4 | ✓ 23 s | ✗ (60 s, śledzenie w złym miejscu) | – |

**Przyczyny porażek:** kontakt powyżej ok. 40 N przesuwa leżącego Spota (zsunięcia 2–5 cm w każdym biegu); z bliska chwytak zasłania grzybki i kamera widzi 0–1 z nich; narożne przyciski podchodzone pod kątem 45–70°.

**Błąd śledzenia w biegu 4.** Po 7 s bez widocznego grzybka niepewność filtra urosła, bramka wyszukiwania przekroczyła 400 px, a jedyny widoczny grzybek został wzięty za sąsiedni (residuum ok. 390 px). Tablica skoczyła o 35 mm w głąb i most trzymał błędną pozycję do końca biegu.

**Zmiana:** bramka ograniczona do 200 px (`CapTracker(gate_max_px=200)`). Sprawdzone przez odtworzenie trackera na 4 bagach; odtworzenie zgadza się ze statusem mostu z dokładnością do kilku mm. Wyniki:
- 200 px usuwa błędny skok z biegu 4 i zachowuje dwa zsunięcia potwierdzone rzutem grzybków na obraz (bieg 1 w 40,6 s, bieg 4 w 14 s);
- 120 px opóźnia wykrycie zsunięcia w biegu 1 o 2,7 s;
- odrzucanie korekt większych niż 15 mm z jednego grzybka gubi zsunięcie w biegu 4 całkowicie; odrzucone.

**Ogranicznik siły 70 → 50 N** (domyślnie w moście i nowe pole `force limit [N]` w GUI). Ogranicznik zwalnia od 28,5 N, przy 50 N zatrzymuje ruch w kontakt, a przy 80 N kończy bieg; wcześniej było to 40 / 70 / 100 N. Powód: kontakty powyżej ok. 40 N przesuwały leżącego Spota. Zatrzaśnięcia 9.12 przy 25–44 N, jedno (btn1, bieg 1) przy 76 N. Zmiana nie była testowana w symulacji ani na sprzęcie.

Dokładności śledzenia w liczbach nie da się podać: klatki z 3 grzybkami dają niejednoznaczne PnP (błędy rzędu metrów), a z 4–5 grzybkami w biegu jest ich za mało.

### 6.104. Start z innej pozy, pętla z pomiarem przed każdym przyciskiem i kurikulum P85H (2026-12-10)

**Ogranicznik 50 N w symulacji** (P85G, n=100, h=2000, env P85G, baza 0,20, d=0; kryterium przed biegiem: spadek co najwyżej 5 punktów): 70 N 76/100, 50 N 77/100; zatrzymania siłą 22 i 21, mediana szczytu 54 i 51 N. Kryterium spełnione.

**Start z pozy pomiarowej.** Z `rl_look` (Web App [0, 328.1, 216.7, 0, 11.5, 90]°) P85G zero-shot daje 1/100: 93 zatrzymania siłą, kontakt ze Spotem w 46. Kamera nadgarstka patrzy wzdłuż osi narzędzia; w `rl_start` i `rl_look` narzędzie celuje w tablicę (+x), różnica to wysokość (ok. 45 cm) i obrót chwytaka wokół osi o 90°. Poza z obrotem jak w `rl_start` (IK) widzi tylko 3–4 grzybki, bo j3 dochodzi do limitu.

**Pozy pośrednie** na prostej w stawach `rl_start` + α(`rl_look` − `rl_start`), P85G, ogranicznik 50 N, baza 0,20:

| α | n | sukces | zatrzymania siłą | kontakt ze Spotem |
|---|---|---|---|---|
| 0 | 100 | 77 | 21 | 0 |
| 0,2 | 50 | 34 | 14 | 3 |
| 0,4 | 50 | 25 | 22 | 2 |
| 0,6 | 50 | 35 | 14 | 0 |
| 0,6 | 100 | 55 | 39 | 5 |
| 0,7 | 50 | 31 | 15 | 1 |
| 0,8 | 50 | 21 | 18 | 6 |
| 0,9 | 50 | 4 | 37 | 19 |
| 1 | 100 | 1 | 93 | 46 |

**Pętla z pomiarem przed każdym przyciskiem** (`training/eval_loop.py`). Po każdym zatrzasku ramię wraca do pozy startowej w spoczynku, filtry poleceń i kolejka opóźnienia są zerowane, obserwowana tablica równa się prawdziwej (zsunięcie widziane = zsunięcie wykonane), a błąd percepcji losowany jest od nowa. Czas powrotów nie liczy się do horyzontu. Kryterium przed biegiem: pętla z `rl_s` (α=0,6) co najmniej 72/100.

| wariant (n=100, te same ziarna) | sukces | przycisków | zatrzymania siłą | mediana szczytu siły | kontakt ze Spotem |
|---|---|---|---|---|---|
| ciągły, `rl_start` | 77 | 4,3 | 21 | 51 N | 0 |
| ciągły, α=0,6 | 55 | 3,6 | 39 | 62 N | 5 |
| pętla, α=0,6 | 49 | 3,4 | 22 | 29 N | 4 |
| pętla, `rl_start` | 94 | 4,8 | 6 | 25 N | 0 |

Kryterium dla `rl_s` niespełnione. Pętla z `rl_start` podnosi sukces o 17 punktów i obniża medianę szczytu siły o połowę. Większość porażek biegu ciągłego zaczyna się więc od stanu po poprzednim przycisku (ramię przy tablicy, nowy cel), a nie od samego celu.

**Most i GUI.** `--done` (przyciski zatrzaśnięte wcześniej, dla ściany na wciśniętych). Przycisk Loop w GUI: dla każdego przycisku `rl_look` → Measure → Home → rl_via → rl_start → most z jednym celem i `--retreat 0.10` → rl_start → rl_via → Home → rl_look. Do wyboru jest też `rl_s` jako poza startowa (Web App [0, 14.5, 222.7, 72.0, 320.6, 126.0]°, dojazd tylko z `rl_look`). Logikę sprawdzono w GUI offscreen z atrapami goto, Measure i mostu.

**P85H: kurikulum pozy startowej** (`training/configs/arm_p85h.yaml`, `training/run_p85h.sh`, PC, 16 envów). Start z P85G (178.62M), ogranicznik 28,5/50/80 N, `pressed_radius` 0,04. Poza startowa = `rl_start` + α(`rl_look` − `rl_start`): połowa epizodów na froncie [α_max − 0,1, α_max], reszta w [0, α_max]; α_max rośnie o 0,1 po 100 epizodach frontu z sukcesem ≥ 0,6, spada poniżej 0,2. Ocena w trakcie zawsze z `rl_look`. Pozy pośrednie bez kontaktu ze Spotem i tablicą (α co 0,1). Kryterium: start z `rl_look`, baza 0,20, n=100, h=2000: sukces ≥ 85/100, kontakt ze Spotem ≤ 5/100. Stop: α_max < 0,5 po +6M. Budżet +16M (start 10.12, ok. 260–360 kroków/s).

**Wynik P85H** (przerwany 11.12 ok. 6:11 przez awarię WSL na PC, ostatni checkpoint 188.42M, +9,8M): α_max 0,9 po ok. 1M kroków, potem do końca wahania 0,9 ↔ 1,0 (na `rl_look` sukces frontu poniżej 0,2). Ocena w trakcie z `rl_look` (48 × 20 epizodów): 0–5 %. Start z `rl_start` (n=100, h=2000, env P85G, baza 0,20, 50 N): pętla 86/100, ciągły 70/100, wobec P85G 94 i 77. Kryterium niespełnione, model gorszy od P85G także ze `rl_start`; biegu nie wznowiono. Ostatni krok do `rl_look` to obrót chwytaka o 90° wokół osi, którego polityka się nie nauczyła.

### 6.105. Lab 11.12: pętla z pomiarem na sprzęcie, górne narożne i rola śledzenia (2026-12-11)

**Ustawienia:** P85G, horyzont 2400 kroków, ok. 8 Hz, Spot leżący. Tryb pętli z GUI (6.104): przed każdym przyciskiem Measure z `rl_look`, start z `rl_start`, jeden cel na bieg mostu, `--retreat 0.10`. Ogranicznik siły 50 N (biegi p1–p7) i 40 N (p8–p14). Bagi: `logs/hw/2026-12-11/2026-12-11_{2017…2208}_loop` (zegar NUC, +8 h), csv `p1_b*`–`p14_b*`. Plik `p7_b0`/`p7_b2` nadpisał bieg przy 40 N (p8); wyniki pierwotnego p7 dla btn0/btn2 są tylko w logu GUI.

**Wyniki według przycisku** (✓ = zatrzask potwierdzony przez operatora):

| przycisk | ze śledzeniem `--track`, 50 N | bez śledzenia, 40 N |
|---|---|---|
| btn0 (środek) | 4/4 (p1, p3, p4, p5), każdy ok. 4,2 s | 1/4 (p10 ✓ 4,4 s; p9, p13, p14 ✗) |
| btn1 (góra lewo) | 1/3 (p3 ✓ 20,5 s; p4, p5 ✗) | 0/1 (p10) |
| btn2 (góra prawo) | 0/1 (p7: Spacja bez zatrzasku, PRESSED w logu fałszywe) | 0/1 (p8: zatrzymanie siłą 70 N) |
| btn3 (dół prawo) | 1/1 (p7, 29,4 s) | – |
| btn4 (dół lewo) | 1/1 (p7, 11,3 s) | – |

Bieg p2 nie jest liczony (btn0 został zatrzaśnięty z p1). Żaden bieg nie dał 5/5. Kryterium serii zapisane przed biegami (3 × 5 przycisków w pętli) nie zostało zrealizowane, bo serie przerywały błędy kodu i przesunięcia tablicy.

**Błędy kodu poprawione w trakcie:**
- przy zamykaniu `rclpy` sesja zenoh czasem nie zamyka się w terminie (`RuntimeError: Failed to close the session`); most i `cap_probe` kończyły się kodem 1 mimo ukończonego biegu lub pomiaru, a pętla stawała. `rclpy.shutdown()` w moście, `cap_probe` i GUI w `try/except`; GUI rozlicza bieg po linii `[operator] btnX: PRESSED/SKIPPED`, nie po kodzie wyjścia;
- pole `latched` w GUI: przyciski zatrzaśnięte przed startem pętli (wznowienie przerwanego biegu, przekazywane jako `--done`).

**Tablica przesuwa się przy narożnych.** Measure przed kolejnymi przyciskami w p7: y tablicy +0,004 → −0,041 (po btn2) → −0,001 (po btn3) → +0,060 m z przechyłem 9,3° (po btn4, poza zakresem treningu). Mocowanie tablicy nie wytrzymuje bocznego pchania; pętla dzięki pomiarowi przed każdym przyciskiem wciska mimo to dolne narożne.

**Górne narożne: pudło przy pierwszym podejściu.** Położenie chwytaka względem grzybka btn1 (układ tablicy, z Measure i FK) w chwili pierwszego podejścia: p3 [−17, 31, −21] mm, p5 [−19, 19, −31] mm, p10 [−22, −30, 8] mm. Chwytak trafia 2–3 cm obok kopułki (promień ok. 2 cm); kolejne próby schodzą 3–7 cm poniżej i za płaszczyznę grzybka, podważają go od spodu i przesuwają tablicę. Przyczyna nieustalona.

**Test dotykowy (13:36).** Czubek chwytaka ustawiony Cart. Joystickiem na środku kopułki, różnica FK − grzybek z Measure: btn0 6 mm wzdłuż normalnej, 11 mm w bok; btn1 5 mm i 23 mm. Przy wyzerowanym yaw tablicy (zmierzony 5,5–6,4° przez cały dzień, roll −3,4° bez zmian) 8 i 8 mm. Bieg z wyzerowanym yaw (p13) chybił btn0; p14 ze zmierzonym yaw też chybił, więc test nie rozstrzyga.

**Śledzenie kamerą przy btn0.** W każdym podejściu do btn0 tracker w krokach 15–25 przesuwa tablicę o ok. [6, −19, −7] mm (powtarzalne między biegami); biegi p9–p14 bez śledzenia. Odległość chwytaka od grzybka btn0 w y w kroku 30: ze śledzeniem +9…+10 mm (p3–p5), bez +22, +27, +64, +38 mm (p9, p10, p13, p14). Siła przy udanych zatrzaskach rośnie do 44–65 N w krokach 28–30; w p13/p14 kontakt przychodzi 1–2 kroki później i narasta wolno (szczyt 61 i 29 N), bez zatrzasku. Wniosek: pozycja z Measure z `rl_look` i z kamery z bliska różnią się przy btn0 o ok. 2 cm, a korekta trackera sprowadzała trasę na grzybek. Źródło różnicy (kalibracja kamery, FK w różnych pozach) nieustalone. Przy btn1 tracker dawał do 56–60 mm korekty, ale pudło występuje także bez niego.

**Siła 40 vs 50 N.** Przy 40 N btn0 zatrzasnął się raz (33 N); zatrzymanie siłą (70 N) zakończyło p8 przy btn2. Danych za mało, by przypisać porażki samemu progowi.

**P85H na PC.** Wznowienie zaplanowane rano nie doszło do skutku (urwane połączenie). Wznowione 11.12 ok. 16:30 z 188.42M, z poprawkami kurikulum (krok 0,02 od α = 0,8; 20 % epizodów z `rl_start`), 8 envów × 2048 (ten sam batch 16 384). WSL ma 15 GB, a 16 envów potrzebuje ok. 18 GB; możliwa przyczyna nocnej awarii, niepotwierdzona. Cel 212.62M.

**Otwarte:** przyczyna pudła przy górnych narożnych; rozbieżność ok. 2 cm między pomiarem z `rl_look` a widokiem z bliska; sztywne mocowanie tablicy.

### 6.106. P85H: luźna siła do osiągnięcia `rl_look` (2026-12-12)

**Obserwacja.** Po wznowieniu z 188.42M α_max doszło do 0,92 przy 196.85M i nie ruszyło się przez kolejne ok. 6M kroków (sukces na froncie 0,22–0,26 przy progu 0,5). Wraz z przesuwaniem startów w stronę `rl_look` rosła siła kontaktu (okna po 200 epizodów, limit zatrzymania 80 N):

| krok | sukces | przekroczenia 80 N | mediana szczytu siły |
|---|---|---|---|
| 178.69M (początek P85H, starty prawie tylko z `rl_start`) | 0,80 | 0,20 | 49 N |
| 186–190M | ok. 0,55 | ok. 0,41 | ok. 68 N |
| 198–202M (α_max 0,92) | ok. 0,42 | ok. 0,51 | ok. 81 N |

Epizod z przekroczeniem bez wciśnięcia liczy się jako porażka, więc limit siły hamował kurikulum startu. W P85H zmieniono naraz dwie rzeczy względem P85G: pozę startową i progi zwalniania ogranicznika siły (28,5/50 N zamiast 40/70 N).

**Zmiana (wznowienie z 202.72M, α_max 0,92).** Kolejność trudności jak w P85F: najpierw start z `rl_look` przy luźnym limicie, potem zaostrzanie siły. Limit zatrzymania startuje od 150 N i schodzi krokami 5 N do 80 N (sukces ≥ 0,85 w oknie 200 epizodów) dopiero, gdy α_max osiągnie 1,0 (`force_stop_adaptive.after_start_curriculum`). Progi zwalniania 40/70 N jak w P85G. Środowisko ewaluacyjne nadal zatrzymuje przy 80 N. Cel budżetu bez zmian: 212.62M.

**Wynik (koniec 13.12 07:17, 212.62M, env P85H, h=2000).** α_max nie przekroczyło 0,92 na stałe: dwa razy doszło do 0,94 (210.6M, 211.9M) i wróciło do 0,92; sukces na froncie 0,31–0,54. Sukces w rolloutach (mieszanka startów, limit 150 N) wzrósł z ok. 0,44 do 0,64–0,74. Przekroczenia limitu 150 N: 0,20–0,35 na okno, mediana szczytu 62–82 N, czyli luźny limit nie obniżył sił kontaktu. Limit nie zaczął schodzić do 80 N, bo α_max nie doszło do 1,0. Ewaluacja okresowa ze startu w `rl_look` (n=20 na punkt, limit 80 N, 25 punktów od 202.9M): 0–1/20. Kryterium (≥85/100 z `rl_look`) nie spełnione; formalnej oceny n=100 nie przeprowadzono.

### 6.107. Geometria tablicy: symulacja a pomiary z labu; przygotowanie P85Z od zera (2026-12-13)

**Układ grzybków.** Sztywny układ 5 grzybków z symulacji dopasowano ponownie do zdjęć z 11.12 (wszystkie z `rl_look`). Błąd reprojekcji jest powtarzalny: btn1 i btn4 ok. 5–7 px (ok. 4–5 mm), pozostałe ok. 1–3,5 mm. Błąd wzdłuż osi kamery nie jest w ten sposób mierzalny.

**Obrót tablicy.** W dotychczasowych treningach tablica była zawsze prosta (R = I), w labie kamera mierzyła yaw ok. 4–9°. Dodano losowy obrót tablicy w epizodzie (`board_rot_noise`); obserwacje środowiska i mostu przy tym samym obrocie są zgodne do 0,1 mm.

**Wpływ na P85G** (pętla z `rl_start`, n=100, h=2000, env P85G, baza 0,20, d losowe 0–1, te same ziarna resetu):

| wariant | sukces | zatrzymania siłą |
|---|---|---|
| tablica prosta, błąd pozycji ±15 mm na oś (jak w treningu) | 96/100 | 4 |
| yaw 6°, roll −3° (poprawnie zmierzone) | 97/100 | 3 |
| tablica prosta, błąd pozycji ±30 mm na oś | 90/100 | 10 |

Poprawnie zmierzony obrót nie pogarsza P85G. Większy błąd pozycji daje umiarkowany spadek. Żaden z tych czynników nie odtwarza w symulacji skuteczności górnych narożnych z labu; przyczyna pudła 2–3 cm pozostaje otwarta.

**P85Z, etap A** (`training/configs/arm_p85z.yaml`, `training/run_p85z.sh`): trening od zera ze startem w `rl_look`. Od początku obowiązują: pętla 8 Hz, limity twist, martwy czas, EMA, `target_wall`, `slow_zone`, obrót tablicy ±10/5/5° i błąd pozycji ±25 mm. W etapie A luźne są: prędkość stawów 2,0 rad/s, przycisk 5 N, zatrzymanie siłą 150 N, kara za zmianę akcji 0,02, wysokość bazy 0,18–0,25 m, bez przesuwania tablicy. Przejście do etapu B: ≥ 70/100 z `rl_look` (n=100, h=2000, env etapu A, baza 0,20, d=0). Stop: brak sukcesu w każdym punkcie ewaluacji (n=20) do 12M kroków. Budżet 20M. Kolejne etapy zaostrzają po jednym warunku. Kryterium końcowe: ≥ 85/100 w pełnej obwiedni, Spot ≤ 5/100. Koniec eksperymentu najpóźniej 27.12.2026.

**Wynik etapu A (2026-12-14, punkt 12.8M).** Pierwszy sukces w ewaluacji przy 1.6M kroków, od 3.2M sukces 0,85–1,0 (n=20 na punkt). Ocena: n=100, h=2000, d=0, start w `rl_look`, baza 0,20, bieg ciągły bez powrotów:

| środowisko | sukces | kroki (mediana) | mediana / p90 szczytu siły |
|---|---|---|---|
| etap A (przycisk 5 N, stawy 2,0 rad/s) | 99/100 | 98 | 47 / 102 N |
| etap A + stawy 0,873 rad/s | 98/100 | 94 | 48 / 100 N |
| etap A + przycisk 10/20/5 N | 76/100 | 512 | 63 / 143 N |

Bramka etapu A (≥ 70/100) spełniona. Start w `rl_look` jest więc wyuczalny od zera, choć fine-tuning z `rl_start` (P85H) do niego nie doszedł; warunki obu biegów różnią się też limitami, więc porównanie nie jest czyste. Grzybki narożne są wciskane pod kątem 51–65° (mediana, etap A). Limit stawów nie kosztuje nic, dlatego etap B łączy go z siłą przycisku (`arm_p85z_b.yaml`, bramka ≥ 85/100).

**Wynik etapu B (2026-12-14, punkt 20.8M, koniec budżetu).** Start z punktu 12.8M etapu A. Reguła stopu przy 16.8M spełniona (średnia z 5 ewaluacji 0,86, próg 0,5). Ocena: n=100, h=2000, d=0, start w `rl_look`, baza 0,20, bieg ciągły:

| punkt | środowisko | sukces | zatrzymania siłą | Spot | mediana / p90 szczytu siły |
|---|---|---|---|---|---|
| 20.8M | etap B (stop 150 N) | 81/100 | 14 | 2 | 67 / 167 N |
| 20.8M | etap B ze stopem 80 N | 60/100 | 37 | 2 | 67 / 142 N |
| 19.7M (wstępnie) | etap B (stop 150 N) | 86/100 | 13 | 2 | 69 / 164 N |
| 19.7M (wstępnie) | etap B ze stopem 80 N | 61/100 | 38 | 2 | 69 / 135 N |

Bramka etapu B (≥ 85/100 w punkcie końcowym) **nie jest spełniona**. Punkt 19.7M oceniono przed końcem biegu, na tych samych ziarnach, więc nie zastępuje oceny końcowej; różnica 81 i 86 mieści się w rozrzucie przy n=100. Dominującą przyczyną niepowodzeń jest siła, nie położenie. Etap D (`arm_p85z_d.yaml`): stop siłą obniżany adaptacyjnie ze 150 do 80 N, kara za zmianę akcji 0,02 → 0,3 w 2M kroków, learning rate 5e-5; bramka ≥ 85/100 przy 80 N, stop przy średniej z 5 ewaluacji < 0,5 w punkcie 24.8M.

Etap D uruchomiono od punktu 20.8M mimo niespełnionej bramki B, jako świadome odstępstwo od planu: krzywa ewaluacji etapu B stoi od 16.8M (średnia z 5 ewaluacji 0,87–0,89), a większość niepowodzeń to zatrzymania siłą, którym poświęcony jest etap D. Zatrzymanie siłą obniża się dopiero przy sukcesie ≥ 85 % w treningu, więc początek etapu D jest w praktyce przedłużeniem etapu B z mniejszym learning rate.

Etap E (`arm_p85z_e.yaml`, start z punktu 28.8M etapu D): pełna obwiednia, czyli przesuwanie tablicy pod naciskiem jak w P85G i wysokość bazy 0,18–0,65 m. Zatrzymanie siłą kontynuuje stan z końca etapu D (cel 80 N), kara za zmianę akcji 0,3. Etap E uruchamia się automatycznie po zakończeniu etapu D (`training/chain_p85z_e.sh`). Kryterium końcowe: n=100 na wysokość, h=2000, d=0, start w `rl_look`, środowisko etapu E, stop 80 N, bazy 0,20 / 0,40 / 0,62: sukces ≥ 85/100 na każdej wysokości, kontakt ze Spotem ≤ 5/100. Stop: średnia z 5 ewaluacji < 0,5 w punkcie 32.8M. Budżet +8M.

**Etap D, przebieg do 24.9M i kara za siłę (2026-12-15).** Zatrzymanie siłą zeszło ze 150 do 95 N do punktu 22.0M i dalej nie schodziło: sukces w treningu 0,76–0,79 (próg obniżenia 0,85), 21–24 % epizodów zatrzymanych siłą, mediana szczytu siły bez zmian ok. 63 N. Polityka nie zmniejszała siły; niższy limit zamieniał tylko ogon rozkładu w zatrzymania. Reguła stopu w punkcie 24.8M spełniona (średnia z 5 ewaluacji przy 80 N: 0,64, próg 0,5). Kara za zmianę akcji osiągnęła 0,3 w punkcie 22.8M bez widocznej zmiany sukcesu i siły.

Dodano karę za siłę (`force_cost: {above: 40, k: 10}`): w każdym kroku sterowania −k·(F − 40)/40, F = szczyt filtrowanej siły kontaktu w kroku, ograniczone do 3. Przycisk wymaga 20 N, zatrzask w labie łapał przy ok. 20–25 N, więc do 40 N kara nie działa. Dla modelu z 24.8M (n=48, h=2000, d=0, `rl_look`, baza 0,20) przy k=1 mediana kary w udanym epizodzie wynosiła 0,37 pkt (p90 4,6), dlatego k=10: krok przy 80 N kosztuje 10 pkt, 0,4 premii za wciśnięcie. Etap D wznowiono od 24.9M z tą karą, etap E ma ją od początku. Regułę stopu przesunięto do 26.9M (ten sam test), budżet bez zmian (28.8M).

**Etapy D i E, wynik końcowy (2026-12-16).** Kara za siłę nie zmieniła przebiegu etapu D: do końca (28.8M) zatrzymanie siłą stało na 95 N, mediana szczytu siły 62–70 N, średnia z 5 ostatnich ewaluacji 0,70. Etap E uruchomił się automatycznie (28.8M → 36.8M). Limit cofnął się do 100 N i dalej nie schodził. Sukces w treningu wynosił 0,72–0,74 od 30M, a ok. 26 % epizodów kończyło zatrzymanie siłą. Reguła stopu w punkcie 32.8M spełniona (0,62).

Ocena końcowa punktu 36.8M według kryterium zapisanego przed biegiem (n=100 na wysokość, h=2000, d=0, start `rl_look`, środowisko etapu E, ziarna 10000+):

| Baza | Stop 80 N: sukces | zatrzymania siłą | Spot | szczyt siły med / p90 | Stop 100 N: sukces |
|---|---|---|---|---|---|
| 0,20 m | 60/100 | 38 | 1 | 64 / 127 N | 71/100 |
| 0,40 m | 72/100 | 29 | 1 | 62 / 106 N | 82/100 |
| 0,62 m | 45/100 | 55 | 21 | 85 / 195 N | 50/100 |

Kryterium (≥ 85/100 na każdej wysokości, Spot ≤ 5/100) nie jest spełnione w żadnym punkcie. Główną przyczyną porażek jest siła, a przy bazie 0,62 m także kontakt ze Spotem.

Dla porównania P85G (punkt 178.62M, model mostu) oceniono w tym samym środowisku etapu E i tym samym protokołem, ale ze startem w `rl_start`, na którym był trenowany. Przy stopie 80 N uzyskał 89 / 84 / 68 na 100 (bazy 0,20 / 0,40 / 0,62 m). Zatrzymań siłą było 10 / 14 / 28, kontaktów ze Spotem 0 / 1 / 2, a mediana szczytu siły wyniosła 45 / 52 / 59 N. P85G jest lepszy na każdej wysokości i naciska słabiej o 10–25 N w medianie. P85Z, uczony od zera ze startu `rl_look` (36.8M kroków w etapach A–E), nie zastępuje więc P85G jako modelu na sprzęt. Porównanie nie jest w pełni symetryczne, bo modele startują z różnych pozycji. Z kolei w pętli mostu P85G i tak rusza z `rl_start`.

### 6.108. Odwrócony nadgarstek, ocieranie o grzybki i P85GF (2026-12-16)

**Gałąź nadgarstka.** Dla tej samej pozy narzędzia ramię 6DOF ma dwa rozwiązania nadgarstka: (j4, j5, j6) i (j4 + π, −j5, j6 + π). Pozycja `rl_look` [0; −0,557; −2,501; 0; 0,201; 1,571] i jej odwrotność [0; −0,557; −2,501; π; −0,201; −π/2] dają identyczną pozę chwytaka i obraz kamery w dłoni (sprawdzone w symulacji). Sterowanie prędkością narzędzia (OSC w symulacji, twist na sprzęcie) przy braku nadmiarowego stawu utrzymuje gałąź startową przez cały epizod; zmiana gałęzi wymaga przejścia przez osobliwość j5 = 0. P85G pracuje w gałęzi `rl_start` (j4 ≈ π), P85Z w gałęzi `rl_look` (j4 = 0). W gałęzi P85Z nadgarstek dotyka grzybków i podłoża (n=24, baza 0,20 m: 126 kroków fizyki z siłą ≥ 60 N na nadgarstku, P85G: 0). Hipoteza, niesprawdzona: z tego samego powodu zawiódł P85H (kurikulum startu z `rl_start` do `rl_look`, czyli do drugiej gałęzi).

P85G ze startu z odwróconego `rl_look` bez douczania (n=48, h=2000, d=0, środowisko etapu E P85Z, stop 80 N): 39 / 33 / 19 na 48 przy bazie 0,20 / 0,40 / 0,62 m (81 / 69 / 40 %); dla porównania z `rl_start` 89 / 84 / 68 na 100.

**Ocieranie.** W nagraniach (`videos/p85z_vs_p85g_2026-12-16` na PC, skrypt `training/record_compare.py`) P85Z przesuwa chwytak po grzybkach do skutku zamiast odjechać i podejść ponownie. Pomiar (n=24, baza 0,20 m): P85Z odjeżdża od tablicy na > 3 cm przed wciśnięciem przy 46 % celów, P85G przy 84 %. Najdłuższy odcinek drogi chwytaka wzdłuż tablicy przy sile kontaktu ≥ 8 N, mediana na epizod (n=48): P85Z 108 / 97 mm, P85G 72 / 62 mm (baza 0,20 / 0,62 m). Ocierają się więc oba modele, P85Z dłużej. Na sprzęcie takie zachowanie jest niedopuszczalne (podważanie narożnych grzybków 11.12 może mieć to samo źródło).

**Ograniczenie `rub_guard`.** Droga chwytaka w płaszczyźnie tablicy (y-z świata) sumuje się w krokach z siłą kontaktu ≥ 8 N; krok bez kontaktu zeruje sumę; odcinek dłuższy od progu kończy epizod jako porażkę (koszt jak przy zatrzymaniu siłą). Próg maleje liniowo 150 → 40 mm przez 4M kroków (`RubStopCurriculum`). Ten sam test da się zrobić w moście z siły i pozy narzędzia Kortexa. Przy 40 mm obecne modele kończyłyby prawie każdy epizod (P85Z 98 %, P85G 96 % przy bazie 0,20 m).

**P85GF** (`arm_p85gf.yaml`, `training/run_p85gf.sh`): P85G (178.62M) douczany ze startu z odwróconego `rl_look` w środowisku etapu E P85Z (błąd percepcji 25 mm, obrót tablicy, wciśnięte grzybki jako ściana) z `rub_guard`; stop siłą 80 N, bez kary za siłę (jak P85G), lr 3e-5. Uruchomiony na PC 16.12 ok. 16:20, +8M (do 186.62M), ok. 207 kroków/s. Kryterium końcowe: n=100 na wysokość, h=2000, d=0, start z odwróconego `rl_look`, to środowisko z progiem ocierania 40 mm i stopem 80 N, bazy 0,20 / 0,40 / 0,62: sukces ≥ 70/100 na każdej wysokości, kontakt ze Spotem ≤ 5/100. Reguła stopu: średnia z 5 ostatnich ewaluacji < 0,3 w punkcie 182.62M. Na sprzęcie wymaga zapisania nowej pozycji patrzenia i sprawdzenia, że j4 i j6 nie mają ograniczeń (w modelu symulacji są ciągłe). Przygotowano też alternatywę `arm_p85z_f.yaml` (P85Z od 36.8M z tym samym ograniczeniem), nieuruchomioną.

**P85GF: wynik i błędy (2026-12-17).** Bieg zatrzymano regułą stopu w punkcie 182.62M: ewaluacje przy progu 40 mm 0/20 przez cały bieg, sukces w treningu spadł z 0,5 do 0,02, 92 % epizodów kończyło ocieranie. Znaleziono dwa błędy przygotowania. (1) Licznik ocierania brał szczyt siły z całego kroku sterowania (124 ms): dotknięcie na początku kroku i odjazd w bok liczyły się jako ocieranie, czyli karane było także odejście od grzybka; 36 % zliczonej drogi przypadało na kroki bez kontaktu na końcu kroku. Poprawka: krok liczy się, gdy siła ≥ 8 N jest na obu końcach kroku. (2) Start miał j6 = −π/2 zamiast +3π/2. Obserwacja zawiera surowe kąty stawów, więc dla polityki to inne stany: P85G z odwróconego `rl_look`, baza 0,20 m, n=56, h=2000, d=0, stop 80 N: 50/56 przy +3π/2, 39/56 przy −π/2 (mediana kroków 252 wobec 542).

Ocieranie po poprawce (najdłuższy odcinek w epizodzie, mediana / p90, n=56, bez progu): P85G z odwróconego `rl_look` 32 / 47 mm (baza 0,20 m), 27 / 48 mm (0,62 m); P85Z z `rl_look` 43 / 101 mm i 46 / 82 mm. Próg 40 mm kończyłby 27 % / 23 % epizodów P85G i 59 % / 59 % P85Z. Ok. 60 % drogi w kontakcie to przesuw po grzybku docelowym (rozkład liczony przy j6 = −π/2).

**P85GF2** (`arm_p85gf2.yaml`, `ARM=arm_p85gf2 bash training/run_p85gf.sh`): ponowienie z obiema poprawkami, próg ocierania 80 → 40 mm przez 4M kroków; uruchomiony na PC 17.12 ok. 13:00, sukces w treningu na starcie 0,71, ok. 227 kroków/s. Kryterium i reguła stopu jak w P85GF.

**Wynik P85GF2 (18.12).** Bieg doszedł do 186.64M bez zadziałania reguły stopu (średnia 5 ewaluacji przy 182.62M: 0,43). Od osiągnięcia progu 40 mm (182.62M) ewaluacje (n=20) wahały się w zakresie 0,40–0,65 bez trendu, a mediana najdłuższego odcinka ocierania w treningu pozostała na poziomie 30–35 mm; spadek sukcesu w treningu (0,64 → ok. 0,5) wynikał z przerywania epizodów, nie z krótszego ocierania. Ocena końcowa (n=100, h=2000, d=0, start z odwróconego rl_look, env P85GF2, próg ocierania 40 mm, siła 80 N), P85GF2 wobec P85G w tych samych warunkach:

| baza | model | sukces | przerwania: ocieranie / siła | Spot | najdłuższe ocieranie mediana / p90 |
|---|---|---|---|---|---|
| 0.20 | P85GF2 | 71/100 | 16 / 11 | 2 | 27 / 41 mm |
| 0.20 | P85G | 63/100 | 19 / 16 | 1 | 28 / 41 mm |
| 0.40 | P85GF2 | 50/100 | 32 / 20 | 1 | 30 / 45 mm |
| 0.40 | P85G | 53/100 | 22 / 25 | 3 | 28 / 45 mm |

Kryterium ✗ (0.40: 50/100 < 70). Ocenę przerwano przed bazą 0.62, ponieważ wynik przy 0.40 rozstrzygał kryterium. Dotrenowanie nie skróciło ocierania: rozkład najdłuższego odcinka jest praktycznie taki sam jak u P85G, a różnice w sukcesie mieszczą się w rozrzucie n=100. Sam próg przerwania epizodu okazał się niewystarczającym sygnałem do zmiany zachowania przy 8M kroków dotrenowania.

**Most: scena `p85g_flip`.** P85G z pozycją startową `rl_look_flip` [0, 328.1, 216.7, 180, 348.5, 270]° (`init_qpos_override` w scenie; rozwijanie j4/j6 kotwiczone na j6 = +3π/2), poza `rl_look_flip` w `labpy.py` (droga tylko z i do `rl_look`), w GUI pozycja pętli `rl_look_flip` (tylko ze sceną `p85g_flip`). Offline: z kątów Kortexa most odczytuje j6 = 4,712, poza chwytaka różni się od `rl_look` o 0,7 mm. Atrapa (`mock_labpy --plant sim --base-height 0,195`, most `--scene p85g_flip --board nominal`, bieg ciągły bez pętli, 3 przebiegi): 1/5, 4/5, 4/5 wciśnięć; dwa przebiegi zakończone siłą 95–99 N; odchyłka startu ≤ 0,44°, żaden staw przy limicie. Checklista: `docs/CHECKLISTA_lab_2026-12-17.md`.

**Most: scena `p85gf2` (2026-12-21).** Konfiguracja `arm_p85gf2.yaml`, model `models/arm_p85gf2.zip`, start `rl_look_flip`; w GUI pozycja pętli `rl_look_flip` jest dozwolona ze scenami `p85gf2` i `p85g_flip`. Test okablowania sceny na atrapie z modelem P85G (baza 0,195 m, `--board nominal`, po 1 przebiegu): btn0 wciśnięty po 3,6 s, btn3 zakończony siłą 86 N; nie jest to ocena P85GF2. Checklista: `docs/CHECKLISTA_lab_2026-12-21.md`.

### 6.109 P85GL: trening w pętli pomiarowej mostu

Na sprzęcie każdy przycisk to osobny przejazd: powrót do pozycji patrzenia (akcja Kortexa), Measure kamerą, start polityki. Dotychczasowy trening prowadził ramię od przycisku do przycisku bez powrotu, więc polityka uczyła się innego zadania niż wykonywane w labie. Ocieranie przestaje być celem; celem jest skuteczność i krótszy czas na pojedynczym przycisku.

**Tryb pętli w środowisku** (`loop_reset` w `envs/button_board.py`): po zatrzaśnięciu celu, a także po `btn_steps` krokach bez zatrzaśnięcia (ponowienie tego samego celu), ramię zostaje ustawione w pozycji startowej w spoczynku. Ruch powrotny wykonuje Kortex, nie polityka, i nie liczy się do horyzontu. Tablica przesuwa się o losowy krok 0–15 mm w losowym kierunku (ruch Spota; najwyżej 50 mm od pozycji z początku epizodu; lab 11.12: tablica przesuwała się o 4–6 cm), po czym jest mierzona na nowo: obserwowane położenie = rzeczywiste, nowy błąd systematyczny percepcji i osi. Filtr komend, kolejka opóźnienia i filtrowana siła startują od zera; szczyt siły i przerwanie przez siłę obowiązują dla całego epizodu. Kroki na przycisk (z ponowieniami) i liczba ponowień trafiają do `info` i do TensorBoard (`loop/btn_steps_median`, `loop/btn_steps_p90`, `loop/retry_per_ep`). Ocena: skrypt `lq.py` (n epizodów, statystyki na przycisk).

Kara za każdy krok czasu nie została dodana: przy horyzoncie 2000 kroków i koszcie przerwania przez siłę równym jednemu wciśnięciu taka kara mogłaby uczynić celowe przekroczenie siły opłacalnym. Pośpiech wymusza dyskonto γ = 0,99 i limit kroków na przycisk.

**P85G w pętli bez dotrenowania** (n=100, h=2000, d=0, start z odwróconego rl_look, env P85GL, siła 80 N):

| baza | sukces | przerwania przez siłę | Spot | kroki na przycisk mediana / p90 | za pierwszym podejściem |
|---|---|---|---|---|---|
| 0.20 | 91/100 | 9 | 0 | 46 / 114 (5,7 s) | 0,99 |
| 0.40 | 71/100 | 30 | 0 | 53 / 99 (6,6 s) | 0,99 |
| 0.62 | 25/100 | 73 | 1 | 65 / 163 (8,1 s) | 0,92 |

Pętla podnosi skuteczność P85G z odwróconego rl_look (bez pętli przy 0.20: 50/56). Porażki to prawie wyłącznie przekroczenia siły 80 N, rosnące z wysokością bazy.

**P85GL** (`arm_p85gl.yaml`, `ARM=arm_p85gl bash training/run_p85gf.sh`): dotrenowanie P85G (178.62M) w trybie pętli, +8M kroków, siła 80 N, bez licznika ocierania; uruchomiony na PC 18.12 ok. 01:45. Kryterium (te same warunki, n=100 na bazę): sukces ≥ 90 / 80 / 50 przy bazach 0.20 / 0.40 / 0.62, Spot ≤ 5/100; obok podawana mediana kroków na przycisk względem P85G. Reguła stopu: średnia 5 ostatnich ewaluacji (n=20) poniżej 0,40 przy 182.62M.

**Wynik P85GL (18.12).** Bieg doszedł do 186.64M (zakończony 12:28); reguła stopu nie zadziałała (średnia 5 ewaluacji przy 182.62M: 0,77). Ewaluacje (n=20, losowa wysokość) 0,60–0,85 w pierwszej połowie, 0,70–0,90 w drugiej. Ocena końcowa (n=100, h=2000, d=0, pętla, start z odwróconego rl_look, env P85GL, siła 80 N), P85GL wobec P85G w tych samych warunkach:

| baza | model | sukces | przerwania przez siłę | Spot | szczyt siły mediana | kroki na przycisk mediana / p90 |
|---|---|---|---|---|---|---|
| 0.20 | P85GL | 93/100 | 7 | 0 | 39 N | 46 / 110 (5,7 s) |
| 0.20 | P85G | 91/100 | 9 | 0 | 44 N | 46 / 114 |
| 0.40 | P85GL | 84/100 | 16 | 0 | 40 N | 46 / 93 (5,7 s) |
| 0.40 | P85G | 71/100 | 30 | 0 | 53 N | 53 / 99 |
| 0.62 | P85GL | 74/100 | 26 | 1 | 58 N | 56 / 104 (6,9 s) |
| 0.62 | P85G | 25/100 | 73 | 1 | 99 N | 65 / 163 |

Kryterium ✓ (≥ 90 / 80 / 50, Spot ≤ 5). Zysk pochodzi z mniejszej siły nacisku: przerwania przez siłę spadły o połowę przy 0.40 i z 73 do 26 przy 0.62. Mediana kroków na przycisk spadła o 0 / 7 / 9 kroków (do 1,2 s), p90 przy 0.62 z 163 do 104. Przy 0.20 wynik nie różni się od P85G w granicach rozrzutu n=100.

Model: `models/arm_p85gl.zip`. Scena mostu `p85gl` (`ros2_bridge/core/obs_core.py`): konfiguracja i model P85GL, start z odwróconego rl_look; w GUI łączona z pozycją pętli `rl_look_flip`. Tryb pętli i licznik ocierania są w środowisku mostu wyłączone (`NOMINAL_OVERRIDES`). Sprawdzenie offline: scena buduje się, start j = [0, −0.5568, −2.5011, π, −0.2007, 3π/2], `loop_reset` = None. Test na atrapie: niżej (21.12); na ramieniu: nie wykonany.

**Dopasowanie mostu do P85GL (21.12).** Most ma inny limit siły niż trening: zwalnia od 28,5 N, przy 50 N nie dociska, przerywa przy 80 N (trening: 40 / 70 / 80 N). P85GL z limitem mostu w symulacji (h=2000, d=0, pętla, start z odwróconego rl_look, env P85GL): 91/100 przy bazie 0.20 (z limitem treningowym 93/100, te same ziarna), 34/42 przy 0.40, 28/42 przy 0.62. Limit 50 N pozostaje. Droga powrotna (cofnięcie o 10 cm wzdłuż osi x, potem prosta w przestrzeni stawów do rl_look_flip), sprawdzona kinematycznie w tych samych biegach: 665 powrotów, 0 kontaktów z tablicą, Spotem i otoczeniem. W jednym powrocie staw miał do pokonania ponad 360°; Kortex może wtedy wybrać krótszą drogę, której to sprawdzenie nie obejmuje.

GUI: wybór sceny ustawia pozycję pętli (`p85gl`, `p85g_flip` → `rl_look_flip`), Auto start jedzie do pozycji startowej sceny, a przycisk Retry (R) kończy próbę i po nowym Measure ponawia ten sam przycisk, jak limit 400 kroków w treningu (decyzja operatora). Logika GUI sprawdzona z atrapami Qt i ROS; okno na laptopie otwiera się (bez ekranu), a wybór sceny ustawia właściwą pozycję pętli. Bieg na atrapie sterownika: `ros2_bridge/tools/dummy_run.sh`. Checklista: `docs/CHECKLISTA_lab_p85gl.md`.

**Korekta z 22.12.** W P85GL i P85GF2 procesy Measure, mostu i atrapy mogły niezależnie losować obrót geometrii przycisków. Wspólne `NOMINAL_OVERRIDES` wyłącza teraz `board_rot_noise`. GUI zachowuje zmierzoną orientację. Wynik P85GL na atrapie poniżej oraz wcześniejsze oceny śledzenia z 22.12 wymagają powtórzenia. Wynik treningowej symulacji P85GL 93/100 przy bazie 0,20 m pozostaje bez zmian.

**P85GL na atrapie (21.12, laptop).** `dummy_run.sh`, scena `p85gl`, baza 0,195 m, `--board nominal`, limit 50 N, do 2400 kroków, bieg ciągły bez powrotu i Measure, 3 przebiegi: 5/5, 2/5, 2/5 (razem 9/15, tyle samo co P85G ze sceną `p85g_flip`, tam bez pętli i przy innych przebiegach). Oba przerwania: siła 88 i 82 N, 3–6 kroków po zatrzaśnięciu btn1, przy przejściu do btn2. W pętli po każdym przycisku następuje cofnięcie o 10 cm, więc takie przejście nie występuje; pętla na atrapie nie była sprawdzana.

### 6.110. P85GL na Spocie — pięć potwierdzonych przycisków w sześciu próbach (22.12.2026)

Bag `2026-12-23_0010_p85gl` rozpoczął się 22.12 o 16:10:53 CET według czasu zapisu. Data w nazwie pochodzi z NUC. Telefon `PXL_20261222_151034034.mp4` obejmuje też czas poza analizowanym oknem. Wszystkie czasy poniżej liczone są od początku baga. Pomiary `caps_*_raw.npz` wykonano o 16:10:57, 16:11:44, 16:12:28, 16:13:18, 16:15:20 i 16:16:21.

Operator potwierdził **5/5 różnych przycisków**, **4/5 za pierwszym podejściem** i **5/6 prób**. To jedna sekwencja sprzętowa. Wynik 93/100 z symulacji w §6.109 ma inny mianownik. Numer po kropce oznacza numer próby danego przycisku. Okno próby zaczyna pierwszy status `running` z krokiem 0 i kończy komenda operatora. Dystans pochodzi z mostu, a siła jest normą surowego wektora XYZ z `/kinova_tool_wrench` przed tarowaniem i filtrowaniem przez most.

| Próba | Okno [s] | Czas [s] | Statusy | Min. dystans [mm] | Maks. siła [N] | Decyzja |
|---|---:|---:|---:|---:|---:|---|
| B0.1 | 29,1–38,5 | 9,3 | 76 | 15,3 | 62,0 | pressed |
| B1.1 | 75,8–81,4 | 5,6 | 46 | 18,1 | 11,6 | pressed |
| B2.1 | 119,0–131,7 | 12,6 | 102 | 51,1 | 75,1 | pressed |
| B3.1 | 169,6–253,7 | 84,1 | 678 | 45,4 | 19,7 | skipped |
| B3.2 | 291,8–302,9 | 11,1 | 90 | 21,9 | 62,8 | pressed |
| B4.1 | 353,1–375,3 | 22,2 | 180 | 33,2 | 29,3 | pressed |

![Potwierdzenia i czas prób](img/p85gl_0010/completion.png)

Do ostatniego potwierdzenia upłynęło **375,3 s**. Przed pierwszą próbą minęło 29,1 s, pięć przerw zajęło 201,2 s (53,6%), B3.1 zajęła 84,1 s, wszystkie próby zakończone potwierdzeniem 60,9 s. Przerwy obejmują powroty, Measure, uruchamianie procesów i oczekiwanie. Obecny zapis nie pozwala przypisać im osobnych czasów. Usunięcie samej B3.1 i przerwy przed B3.2 pozostawiłoby około 253 s przy pozostałych czasach bez zmian.

[Wykres telemetrii](img/p85gl_0010/telemetry.png) · [Dane prób](img/p85gl_0010/attempts.csv) · [Podpisy angielskie i odtwarzanie](thesis_notes_en.md#hardware-run-0010)

- B1.1 stanowi odniesienie dla płynności dojazdu. Krótka próba i mała surowa siła same w sobie nie dowodzą centralnego nacisku.
- Na początku wszystkich prób maksymalna korekta Z w pierwszych 2 s wyniosła +29 do +32 mm. Już pierwszy status zawierał +19 mm. Powtarzalność uzasadnia badanie różnicy między `rl_look` i `rl_look_flip`, czasu obrazu i kinematyki. Nie wyznacza poprawki J5 ani stałego przesunięcia kamery.
- Przy końcu B2.1 tracker podał zmianę (+12, −41, −4) mm. Kolejny Measure dał zmianę pozycji B0 o (+12, −38, −3) mm. To przesłanka ruchu względnego. Oba oszacowania korzystają z tej samej kamery, a zmiana yaw wpływa również na B0.
- B3.1 zawiera 25 lokalnych minimów dystansu przy wyrazistości co najmniej 45 mm i odstępie co najmniej 6 próbek (SciPy `find_peaks(-distance_mm, prominence=45, distance=6)`). To miara oscylacji, nie liczba fizycznych kontaktów. W treningu ponowienie następowało po 400 krokach. Na sprzęcie operator zakończył tę próbę po 678 statusach. Między pomiarami przed B3.1 i B3.2 położenie B0 zmieniło się o około 3 mm.
- Film B4.1 sugeruje docisk okolicą nadgarstka. Miejsce kontaktu jest częściowo zasłonięte. Zaliczyć potwierdzenie operatora, jakość kontaktu oznaczyć jako niezweryfikowaną. Nie wyliczać liczby czystych wciśnięć z samych komend.

### 6.111. Dotrenowanie P85GL i przebieg uczenia w TensorBoard (22–27.12.2026)

**W walidacji E2 ukończył 144 ze 150 sekwencji B0–B4, ale na B3 żadne ze 146 świeżo zaliczonych wciśnięć nie spełniało obu warunków precyzji.** Dlatego osobno raportujemy ukończenie zadania, miejsce i sposób nacisku oraz wycofanie ramienia.

Numeracja nawiązuje do rozdziałów 6.104–6.110 w wersji eksperymentalnej z commitu `416fef9`. Punktem odniesienia jest P85GL. W przejeździe 0010 z 22 grudnia operator potwierdził pięć różnych przycisków w sześciu próbach. Do ostatniego potwierdzenia minęło 375,3 s. Po każdym celu Spot może zmienić położenie, więc pętla ponawia pomiar tablicy. Pozycje `rl_start_flip_20/40/62` umożliwiają pomiar i rozpoczęcie ruchu z tej samej pozy przy trzech wysokościach podstawy.

**Etapy A–D.** W A dobierano pozę startową do wysokości, w B dodano koszty związane z kontaktem, w C karę za brak postępu i odchodzenie od celu, w D większe zaburzenia w części epizodów. Kolejne etapy dziedziczyły wcześniejsze zmiany. Na odłożonych scenach z nowymi startami (ziarna 14000–14099, po 100 na wysokość) P85GL, C i D uzyskały odpowiednio 236, 263 i 277 ukończeń na 300. Mediany aktywnego ruchu wyniosły 34,0, 21,5 i 21,0 s. Pomiary i fizyczne powroty nie wchodzą do tych czasów.

![TensorBoard A–D. W toku treningu rośnie udział pełnych sekwencji i spada liczba kroków na zaliczony przycisk.](img/flip_ef/tb_abcd.png)

*Rys. 6.111a.* Od P85GL do D przybyło 50 036 736 kroków. Dolny wykres pokazuje medianę i 90. percentyl liczby kroków na zaliczony cel, z ponowieniami. Średnia z pierwszych 20 zapisanych median w A wynosiła 49,3 kroku, z ostatnich 20 w D wynosiła 33,0. Wygładzanie zaczyna się od nowa na granicy każdego etapu. Pominięto pojedynczy wpis przerwanego startu A. [PDF](img/flip_ef/tb_abcd.pdf)

**Etap E.** Z C uruchomiono niezależnie E0 jako kontrolę dalszego treningu i E1 z dodatkową karą za nacisk poza końcówką i opuszką. E2 kontynuował E1, dodając koszty kąta i odległości od osi. Współczynnik uczenia wynosił 0,000015 dla E0 i E1 oraz 0,000010 dla E2. Dane zbierało osiem środowisk po 2048 kroków.

| Etap | Start | Dodane kroki PPO | Zapisy treningowe | Oceny po 20 epizodów | Średnia skuteczność w ocenach | Zakres ocen |
|---|---|---:|---:|---:|---:|---:|
| E0 | C | 4 014 080 | 245 | 20 | 91,75% | 80–100% |
| E1 | C | 4 014 080 | 245 | 20 | 92,25% | 85–100% |
| E2 | E1 | 6 012 928 | 367 | 30 | 92,33% | 75–100% |

![TensorBoard E0–E2. Skuteczność utrzymuje się blisko 90 procent, a poziom nagrody zmienia się po dodaniu kar.](img/flip_ef/tb_e.png)

*Rys. 6.111b.* Każdy panel zaczyna się od początku danego etapu. Turkusowe linie pokazują `rollout/success_rate` i `rollout/ep_rew_mean` oraz ich średnie kroczące z 20 zapisów. Pomarańczowe punkty to `eval/success_rate` i `eval/mean_reward` co 200 tys. kroków. Jeden epizod zmienia wynik oceny o 5 punktów procentowych. [PDF](img/flip_ef/tb_e.pdf) · [Dane z TensorBoard](img/flip_ef/tensorboard.csv)

Średnia z ocen okresowych różniła się między wariantami najwyżej o 0,58 punktu procentowego. Średnie z zapisów nagrody treningowej wyniosły 0,716, 0,625 i 0,546. Zmiana funkcji nagrody utrudnia bezpośrednie porównanie tych liczb. O jakości końcowych polityk więcej mówią wspólne sceny i metryki fizycznego kontaktu.

### 6.112. Skuteczność i precyzja w 2250 epizodach (27–28.12.2026)

Na każdy model przypadało 300 epizodów z losową kolejnością (ziarna 16000–16099) i 150 z kolejnością B0–B4 (17000–17049). Każde ziarno powtórzono na 20, 40 i 62 cm. W obrębie serii modele otrzymały tę samą geometrię początkową i kolejność celów. Horyzont wynosił 2000 kroków po 124 ms, opóźnienie akcji 0 kroków, próg przerwania 80 N. Symulacja modelowała powrót do pozy startowej i ponowny pomiar. Wyniki dotyczą końcowych checkpointów.

| Model | 5/5 losowo | 5/5 B0–B4 | B0–B4 bez dodatkowych naruszeń | Precyzyjne wciśnięcia B0–B4 | W tym B3 |
|---|---:|---:|---:|---:|---:|
| C | 269/300 | 137/150 | 136/150 | 41/726 | 0/144 |
| D | 265/300 | 141/150 | 140/150 | 43/725 | 0/142 |
| E0 | 263/300 | 133/150 | 128/150 | 39/719 | 1/141 |
| E1 | 266/300 | 140/150 | 138/150 | 49/724 | 2/143 |
| E2 | 268/300 | 144/150 | 143/150 | 51/738 | 0/146 |

Kolumna „bez dodatkowych naruszeń” wymaga pięciu nowych zatrzaśnięć bez ponowienia, przerwania siłowego, kontaktu ze Spotem ani ostrzeżenia na modelowanym powrocie. Dwie ostatnie kolumny liczą pojedyncze świeżo zaliczone wciśnięcia. Przerwanie sekwencji może zmniejszyć liczbę prób na dalszych przyciskach.

**Robocza definicja precyzji** wymaga jednocześnie odchyłki wypadkowego nacisku od osi ≤10 mm oraz ponad połowy impulsu osiowego od końcówki palca i opuszki łącznie. Odchyłkę ważymy impulsem do pierwszego fizycznego zatrzaśnięcia. Dystans punktu chwytaka wyznaczony z kinematyki nie mierzy miejsca nacisku. Kąt raportujemy pomocniczo. W ręcznych próbach na sprzęcie 3 grudnia B0 zatrzasnął się 7/7 razy przy kątach do 52°, a 4 grudnia B1 i B2 łącznie 11/11 razy przy 10–73° (6.91 i 6.99). Te obserwacje nie uzasadniają obowiązkowej granicy 15°.

![Udział wciśnięć z przewagą końcówki i opuszki oraz udział spełniający dodatkowo próg 10 mm. Najniższe wyniki dotyczą B3.](img/flip_ef/contact_fixed.png)

*Rys. 6.112.* Stała kolejność celów. Skale kolorów różnią się między panelami. Komórki podają odsetki wśród świeżo zaliczonych wciśnięć danego przycisku. [PDF](img/flip_ef/contact_fixed.pdf) · [Liczności i progi 10, 15 i 20 mm](img/flip_ef/contacts.csv)

**Wniosek.** W obu seriach łącznie nowe kryterium spełniło 668/10 565 wciśnięć (6,32%), w tym 8/2087 na B3 (0,38%). Żaden epizod nie spełnił go na wszystkich pięciu celach. W E2 przy stałej kolejności mediana odchyłki na B3 wyniosła 21,09 mm przy promieniu grzybka 22 mm. Dwa trafienia w promieniu 10 mm i dziewięć z przewagą końcówki i opuszki to rozłączne grupy. Skuteczność zadaniowa pozostała wysoka, lecz sposób nacisku na B3 nadal wymaga poprawy.

### 6.113. Kontrola P85GL na atrapie ROS 2 i pilot F10 (28.12.2026)

Pętlę ROS 2 oceniano osobno. Do ukończenia wymagano pięciu fizycznych zatrzaśnięć właściwych przycisków i pięciu potwierdzonych wycofań. Na każdą komórkę przypadają tylko dwa przebiegi. Wspólny wariant mostu miał progi siły 28,5/50/80 N i zadane wycofanie 100 mm.

| Model | 20 cm | 40 cm | 62 cm |
|---|---:|---:|---:|
| P85GL | 0/2 | 0/2 | 0/2 |
| C | 0/2 | 0/2 | 0/2 |
| D | 0/2 | 0/2 | 0/2 |
| E0 | 2/2 | 0/2 | 0/2 |
| E1 | 2/2 | 1/2 | 0/2 |
| E2 | 1/2 | 0/2 | 0/2 |

P85GL na 20 cm raz zatrzasnął pięć przycisków, ale wycofał się prawidłowo po czterech. Na 62 cm raz przeszedł B0 z wycofaniem. W C–E na tej wysokości wszystkie próby zakończyły się na B0. Niepowodzenia dotyczą też modelu sprawdzonego na sprzęcie. Taka próba nie rozdziela wpływu polityki, mostu i dynamiki atrapy.

**Diagnostyka wycofania.** W 24 nieukończonych biegach C–E po osiem przerwań przypadało na limit siły podczas sterowania, limit przy powrocie i brak potwierdzenia wycofania. W siedmiu z ostatnich ośmiu ramię wciąż się poruszało. Po zmianie obsługi komendy zerowej w kopii mostu P85GL uzyskał 15 potwierdzonych wycofań przy 21 zatrzaskach wobec 8 przy 13 wcześniej. Obie serie zakończyły się wynikiem 0/6.

W kontrolowanych próbach bez PPO po dłuższym docisku ruch w ciągu 0,65 s od zadania zera wynosił 4,26–78,93 mm. Po wyłączeniu członu całkującego regulatora atrapy wynosił 0,17–0,27 mm. W trzech kolejnych biegach P85GL z tą zmianą potwierdzono wszystkie 10 rozpoczętych wycofań. Każdy bieg przerwał limit siły na B3 lub B4. Szczyty 105,25–194,39 N dotyczą symulatora. Brakuje kalibracji pozwalającej przeliczyć je na siły na ramieniu.

**Pilot F10.** Od C wykonano na laptopie jedną partię 16 384 kroków PPO z twardą bramką precyzji i bez składników nagrody za kąt. Pierwsze zatrzaśnięcie poza kryterium kończyło epizod bez premii. Bramka zaakceptowała 15/343 świeżych zatrzaśnięć, w tym zero na B3. W 334 ukończonych epizodach nie było 5/5. TensorBoard zawiera jeden zapis treningowy i żadnej oceny okresowej. To próba działania bramki przed oceną nowej polityki.

**Dalsze prace.** Przed doborem progów zweryfikować model zamkniętego chwytaka i dynamikę kontaktu (§6.114). P85GL pozostaje punktem odniesienia w laboratorium. Żadnej zmiany nie wdrożono na sprzęt. [Raport kontroli, logi i ograniczenia odtwarzania na dwóch komputerach](FLIP_F_kontrola_20261228.md).

### 6.114. Chwytak w symulacji nie jest zamknięty jak w laboratorium (28.12.2026)

**Problem.** Mediana odchyłki nacisku od osi grzybka wynosi ok. 20 mm niezależnie od kąta podejścia. Przy podejściu do 15° było to 19,8 mm (12% ≤10 mm), przy 60–90° 20,9 mm (3%). Korelacja odchyłki z kątem wynosi 0,12. Dane obejmują 10 565 zaliczonych wciśnięć z §6.112. Słaba korelacja uzasadnia osobny pomiar błędu celowania i geometrii palców.

**Przyczyna.** Model `Robotiq85Gripper` w robosuite nie zawiera więzów mechanizmu czworoboku. Napędzane są tylko dwa stawy (`finger_joint`, `right_outer_knuckle_joint`), a stawy pośrednie (`inner_knuckle`, `inner_finger`) mają sprzężenie przez cięgna, które dopuszcza ruch względem napędu. Przy wymuszonym zamknięciu (`force_gripper_closed`) napęd dochodzi do ok. 0,41 z 0,8 rad, a palce składają się niesymetrycznie i inaczej w każdym epizodzie. W 30 epizodach E2 z kolejnością B0–B4 lewa końcówka palca leżała średnio 12,8 ± 10,4 mm w poprzek i −17,4 ± 12,3 mm wzdłuż osi od punktu chwytu, w zakresie od −5 do +43 mm w poprzek. Dla P85GL zakres wyniósł od −64 do +50 mm. W pierwszej sondzie mediany promienia punktów kontaktu wyniosły 21–22 mm przy promieniu grzybka 22 mm. Mediany odległości punktu chwytu od osi wyniosły 26 mm dla E2 i 36 mm dla P85GL. Sonda próbkowała punkty kontaktu po kroku polityki, przez co dłuższe kontakty i kontakty wielopunktowe miały większą wagę.

**Laboratorium.** Weryfikacja surowego baga `2026-12-23_0010_p85gl` dała jedną wartość `finger_joint` w 766 738 wiadomościach przez 393,886 s, dokładnie 0,7895196676254272 rad, również przy szczycie 75,075 N. Pozostałe pięć kanałów powtarza ten sam moduł z różnymi znakami. Pozycja napędu w telemetrii była stała. Do oceny biernego ugięcia palców potrzebny jest niezależny pomiar końcówek. Odległości 27, 37, 72, 35 i 76 mm dla B0–B4 pochodzą ze statusów 78–184 ms po komendzie operatora. Dystans 3D podczas potwierdzenia nie wyznacza miejsca ani czasu nacisku. Film B4.1 sugeruje docisk okolicą nadgarstka, częściowo zasłoniętą w kadrze.

**Blokada kinematyczna.** W kopii eksperymentalnej środowiska dodano opcję `gripper_lock_q`. W każdym kroku fizyki ustawia ona stawy chwytaka według mimiki 2F-85 (knuckle +q, inner finger −q) i zeruje ich prędkości. Domyślnie jest wyłączona. Przy q = 0,8 szczelina między opuszkami wynosi 0,9 mm, a końcówki leżą ±3,9 mm od osi bez rozrzutu. Przy kącie z baga środki tych samych brył leżą ±4,53 mm od osi. Bez ponownego treningu wyniki wynoszą (30 epizodów, kolejność B0–B4, progi siły 28,5/50/80 N):

| Model | Zatrzaśnięte bez blokady | Z blokadą 0,8 | Sprzęt 22.12 |
|---|---:|---:|---:|
| E2 | 147/150 | 26/150 | — |
| P85GL | 142/150 | 15/150 | 5/5 przycisków w 6 próbach |

[Pierwsza sonda i logi](../experiments/gripper_lock_20261228/) liczą zatrzaśnięte przyciski. W nowej serii 30 układów dla 0,8 rad otrzymano 146 → 25 dla E2 i 133 → 16 dla P85GL. Przyczyna rozbieżności pozostaje otwarta. Wyniki poniżej porównują warianty w obrębie jednej serii.

**Test stałego napędu z baga.** Przy q = 0,78952 rad narzucona mimika daje współrzędną każdego cięgna 3,9476 poza zakresem [−1, 1] oraz przenikanie dwóch par brył o 11,324 mm. Obie polityki kończyły 30/30 epizodów przerwaniem siłowym. Wyłączenie tylko tych dwóch kolizji nie zmieniło wyniku. Po przesunięciu zakresu i długości spoczynkowej cięgien przy zachowanej blokadzie P85GL ukończył 7/30 sekwencji, E2 21/30. Po obu zmianach było to odpowiednio 10/30 i 16/30. Wariant z blokadą napędów i tłumionymi sprężynami na pozostałych stawach dał 7/30 i 19/30. Wciąż występują częste przerwania siłowe. Ten test potwierdza wpływ ograniczeń symulatora. Nie pozwala określić podatności sprzętu.

**Celowanie w chwili zatrzaśnięcia.** Osobno odtworzono wszystkie 150 epizodów stałej kolejności E2 z §6.112, z identycznymi wynikami, liczbami kroków i szczytami siły. Wśród 738 wciśnięć mediana błędu celowania wyniosła 23,7 mm, a promienia nacisku 20,4 mm. Na B3 było to 32,1 i 21,1 mm. Spośród 146 wciśnięć B3 siedem miało punkt chwytu do 10 mm od osi, dwa miały tak mały promień nacisku, a żadne nie spełniało obu warunków.

![B3 w chwili zatrzaśnięcia w E2](img/flip_ef/grip_b3.png)

*Rys. 6.114.* Pierwsze świeże zatrzaśnięcie B3, E2, 20 cm, ziarno 17000. Zapisany stan MuJoCo wskazuje kontakt bocznych elementów lewego palca i przegubu. [PDF](img/flip_ef/grip_b3.pdf) · [Dane i kryteria przed F](FLIP_grip_20261228.md)

**Wniosek.** Twarda bramka F10 pozostaje wstrzymana. W danych historycznych 44,4% wciśnięć mieściło się w promieniu 20 mm, 29,0% po dodaniu przewagi palców. Najpierw należy zweryfikować geometrię mechanizmu przy stałym napędzie i odpowiedź siłową P85GL, a następnie ponownie wyznaczyć progi w tej scenie.

### 6.115. Sim2real · stała geometria narzędzia i rozpoczęcie treningu F (28.12.2026)

**Od obserwacji do modelu.** W przejeździe 0010 odczyt napędu był stały, a zadanie nie wymagało otwierania chwytaka. W F przyjęto więc jedną konfigurację zamkniętego 2F-85. Lokalne obroty członów przy 0,78952 rad zapisano w modelu przed kompilacją MuJoCo, zachowując ich masy i bezwładności. Narzędzie porusza się jako część nadgarstka. W ten sposób znikają sprzeczne ograniczenia cięgien z §6.114 i reakcje kontaktowe wewnątrz narzędzia. Końcówki pozostają symetryczne przy ±4,53 mm. Wewnętrzne powierzchnie opuszek rozszerzono o 1,03 mm każdą do osi chwytu. Styk opuszek i pełna sztywność są założeniami wymagającymi pomiaru na sprzęcie. Zachowano 120-elementową obserwację E2, siedem wyjść i stały blok obserwacji chwytaka. Zmiana dotyczy fizyki treningu i ewaluacji F.

**Kontrola przed uczeniem.** Na 24 sparowanych scenach na wariant przy trzech wysokościach zmieniono drugi parametr `solref` jawnie zdefiniowanych kontaktów palców z 0,25 na 1,0. P85GL poprawił wynik z 11 do 17 pełnych sekwencji przy spadku liczby przerwań siłowych z 12 do 6. E2 poprawił wynik z 22 do 24 przy dwóch przerwaniach wcześniej i zerze po zmianie. Do eksperymentu wybrano 1,0. Wciąż występują różnice względem sprzętu, w tym maksimum 142,43 N w P85GL. Symulator filtruje siłę ze stałą czasową 20 ms, a w bagu analizowano surową normę siły na narzędziu. Te wartości nie są bezpośrednio porównywalne.

![Porównanie sił P85GL i E2 przed treningiem F](img/flip_ef/f_contact.png)

*Rys. 6.115.* Szczyty siły przed treningiem F. Każdy odcinek łączy pomiary tej samej sceny. Linia przerywana oznacza 80 N. Skale pionowe są różne. [PDF](img/flip_ef/f_contact.pdf) · [Pary pomiarów](img/flip_ef/f_contact_pairs.csv) · [Wyniki według wysokości](img/flip_ef/f_contact.csv)

**Wniosek dla transferu.** W wybranej scenie E2 ukończył 24/24 sekwencje, ale poprawnie nacisnął środkiem i palcami tylko 6/120 razy, w tym 0/24 na B3. Stała geometria usuwa swobodę przypadkowego składania się palców. Sama nie rozwiązuje problemu celowania. Rozróżnienie skuteczności, geometrii kontaktu i przerwań siłowych pozostaje konieczne także po zmianie modelu.

**Przebieg F.** Trening od E2 rozpoczęto 28.12 o 19:00 CET, budżet 6 mln kroków. Początkowy promień 20 mm obejmował 45/120 wciśnięć. Zastosowano płynną premię bez przerwania epizodu za nacisk na rant. Po 2 i 4 mln kroków środek przedziału premii przechodzi na 15 i 10 mm, a waga udziału końcówki z opuszką wzrasta z 0 do 3 i 6. Dwie kolejne oceny poniżej 45/60 zatrzymują trening. Po ukończeniu zaplanowano porównanie P85GL, E2 i F na 150 scenach na model. [Konfiguracja, kryteria i odtwarzanie](FLIP_F_start_20261228.md). Wyniki kontroli powyżej dotyczą modeli sprzed dotrenowania.

## 7. Napotkane problemy techniczne i rozwiązania

Ta sekcja dokumentuje problemy implementacyjne — materiał do rozdziału o implementacji.

### 7.1. Robosuite `edit_model_xml` przepisuje ścieżki assetów (krytyczne)
Robosuite szuka segmentu "robosuite" w ścieżkach mesh/tekstur i przepisuje je na
katalog zainstalowanego pakietu. Katalog projektu nazywa się `robosuite`, więc ścieżki
własnych assetów były niszczone. **Rozwiązanie:** override `edit_model_xml` w każdym
env — przepisywane są tylko ścieżki zaczynające się od katalogu pakietu.

### 7.2. Jednostki meshy STL (pułapka)
`linear_board.stl`, `50mm_pipe.stl` — w milimetrach (scale 0.001); **`Omniboard.stl`
i `Emergency stop.stl` — w metrach (scale 1)**. Załadowanie grzybka ze scale 0.001
dawało obiekt o rozmiarze 0.07 mm — "niewidzialny" bez komunikatu błędu. Wniosek:
zawsze weryfikować bbox mesha (parsing STL: 80 B nagłówka + rekordy 50 B:
12×float32 + 2 B atrybutu).

### 7.3. Mesh E-Stopa jako jedna bryła
`Emergency stop.stl` zawiera obudowę i grzybek w jednej bryle → nie da się nim pokazać
ruchu części ruchomej. **Rozwiązanie:** przycisk zbudowany z prymitywów (box + walce),
wizualnie 1:1 ze zdjęciem z RoboCup.

### 7.4. Samokolizja grzybek–obudowa
Walce kolizyjne grzybka i obudowy przenikały się konstrukcyjnie → kontakt wypychał
grzybek 5.3 mm poza zakres (przy progu aktywacji 12 mm!). **Rozwiązanie:** maski
`contype/conaffinity` (2/1 i 4/1) — patrz 4.3. Po poprawce spoczynek = 0.0 mm.

### 7.5. `duplicate_collision_geoms` zasłania wizuale
Robosuite domyślnie duplikuje geomy kolizyjne jako widoczne szare bryły — zasłaniały
mesh boardu i przyciski. **Rozwiązanie:** `duplicate_collision_geoms=False` dla
obiektów mających własne geomy wizualne.

### 7.6. Segfault w `PPO.load` — konflikt TensorFlow ↔ `torch._dynamo`
Import `stable_baselines3` ciągnie przez tensorboard cały TensorFlow (obecny w conda
env); załadowany TF psuje późniejszy lazy-import `torch._dynamo` wykonywany przy
tworzeniu optymalizatora Adam wewnątrz `PPO.load` → **segmentation fault**. Świeże
`PPO()` w treningu przeżywało przez inną kolejność importów. Diagnoza:
`python -X faulthandler` + testy izolacyjne (torch.load sam ✓, sb3+dynamo ✗).
**Rozwiązanie:** `sys.modules["tensorflow"] = None` przed importem SB3 (tensorboard
używa własnego stuba) — we wszystkich skryptach używających SB3.

### 7.7. Randomizacja per epizod w `_load_model`
Robosuite z `hard_reset=True` (domyślne) wywołuje `_load_model` przy każdym resecie —
dzięki temu losowanie pozycji boardu w `_load_model` działa per epizod. Przy
`hard_reset=False` ta randomizacja by zamarła (pułapka na przyszłość).

### 7.8. Kamery w arenie
Kamerę trzeba dodać do worldbody areny **przed** utworzeniem `ManipulationTask`
(merge XML); po kompilacji pozę kamery można zmieniać przez
`sim.model.cam_pos/cam_quat` (kwaternion wxyz).

### 7.9. Conda przykrywa Pythona ROS-a (Webots/ROS 2)

`ros2 launch` kończył się pętlą: `Ros2Supervisor` padał, `reset_handler`
respawnował węzły, nowy driver dostawał `refusing connection attempt from another
extern controller`, i tak w kółko (78 osieroconych procesów z jednego wybuchu).
Przyczyna w tracebacku supervisora:

```
File "/home/.../miniconda3/lib/python3.11/importlib/__init__.py", line 126
ModuleNotFoundError: No module named 'rclpy._rclpy_pybind11'
The C extension '..._rclpy_pybind11.cpython-311-...so' isn't present
```

ROS Humble jest zbudowany pod Pythona 3.10, a aktywne środowisko `conda base`
podstawia 3.11 (`miniconda3/bin` na początku `PATH`). Drivery `Gen3` i `Spot` to
binarki C++ i łączyły się poprawnie — padał wyłącznie `ros2_supervisor.py`, co
maskowało przyczynę. Rozwiązanie: `conda config --set auto_activate_base false`,
do robosuite `conda activate robosuite` jawnie. **Trwałe ograniczenie workflow:
robosuite wymaga condy, ROS wymaga jej nieobecności — dwa osobne terminale.**

### 7.10. Stary workspace przykrywa pakiety z apta

`~/.bashrc` sourcował `ros2_ws/install/setup.bash`, gdzie leżał
`webots_ros2_driver` zbudowany ze źródeł (era R2023b) **oraz druga kopia
`webots_ros2_spot` na gałęzi `main`, bez Kinovy**. Overlay wygrywał z wersją
2025.0.0 z apta. Objawy były trzy, pozornie niezwiązane:

1. `refusing connection` (patrz 7.9 — kaskada po padnięciu supervisora),
2. `AttributeError: 'NoneType' object has no attribute 'getSFVec3f'` w
   `spot_driver.py:153` — `getFromDef("Spot")` zwracało `None`, mimo że
   `DEF Spot Spot` jest w świecie (linia 575, `supervisor TRUE`). To była
   niezgodność API między driverem z R2023b a Webotsem R2025a,
3. ryzyko uruchomienia `spot_launch.py` z gałęzi `main`, czyli świata bez Gen3.

Po wyłączeniu tej linii wszystkie trzy zniknęły bez dotykania kodu. Wniosek
ogólny: **overlay ROS-owy z porzuconego workspace'a jest cichym źródłem awarii,
które wyglądają na błędy świata albo modelu.**

Pozostałe drobiazgi z tego samego uruchomienia:

- `webots_spot_msgs` nie było zbudowane w workspace projektu, bo `colcon build`
  uruchomiono **wewnątrz katalogu pakietu** (brak `src/`), więc zbudował się sam
  `webots_spot`. Trzy zależności deklaruje `webots_ros2_spot.repos`.
- `ros2 node list` zwracało pustkę mimo działających węzłów — nieświeży
  `ros2 daemon`, wystartowany pod starym środowiskiem. `ros2 daemon stop` albo
  `--no-daemon`.
- Ostrzeżenie `Contact joints ... only the 10 deepest contact points instead of
  all the 66` powtarza się co krok fizyki, bo `WorldInfo` nie ma **żadnego**
  węzła `ContactProperties`, więc obowiązuje domyślny wpis z
  `maxContactJoints 10`. Nieszkodliwe przy pozie spoczynkowej, ale istotne przy
  docisku płaskiej wkładki chwytaka do kapturka. MuJoCo nie ma takiego obcięcia
  i modeluje kontakt inaczej (`solref`/`solimp` zamiast złączy ODE) — **kontakt
  w obu symulatorach nie będzie identyczny i nie da się tego wystroić do
  zgodności**; to realna luka sim2sim, do nazwania wprost w pracy.
- Tekstury o wymiarach niebędących potęgą dwójki Webots przeskalowuje
  (`landolt.png` 92×92 → 128×128). Znaczniki ArUco robić w 256×256 lub 512×512,
  bo przeskalowanie rozmywa krawędzie, a ArUco żyje z ostrych krawędzi.
- `end_effector_link` w PROTO Gen3 ma węzeł `Physics` bez `boundingObject`, więc
  Webots wstawia **1 kg z jednostkową macierzą bezwładności** na bezmasową ramkę
  TF. Do usunięcia (ramka ma zostać ramką), bo zmienia dynamikę nadgarstka.


## 8. Narzędzia pomocnicze

- `training/watch_board.py` — podgląd polityki: okno na żywo albo `--record plik.mp4`
  (render offscreen EGL + ffmpeg, działa bez ekranu/przez SSH); auto-wybór modelu
  (best_model → najnowszy checkpoint), `--random`, `--episodes N`,
  `--robot Kinova3_6DOF`, `--activation-depth`, `--horizon` (modele 6DOF etapu 1
  wymagają 2000 — domyślne 1000 ucięłoby epizod), `--seed` (parowanie jak
  w `compare_models.py`: epizod *k* dostaje `seed+k`, więc można odtworzyć
  konkretny epizod z CSV ewaluacji — zweryfikowane co do kroku).
- `training/compare_models.py` — ewaluacja/porównanie na parowanych epizodach;
  `--robot`, `--activation-depth`, `--horizon`, `--free-gripper`, `--csv`,
  test Fishera dla dwóch modeli, rozbicie **wciśnięć per przycisk** (bez niego
  problem btn3 jest niewidoczny w zbiorczym success rate). **`--free-gripper`
  jest obowiązkowe dla modeli uczonych z wolnym chwytakiem** (wszystkie biegi
  6DOF od `v4like` wzwyż) — bez niego pomiar zaniża wynik kilkukrotnie
  (rozdz. 6.16).
- `tensorboard --logdir logs/tensorboard` — krzywe uczenia.
- Wznawianie treningu: `python training/train_board.py --resume <checkpoint> --timesteps N`
  (uwaga: N = liczba **dodatkowych** kroków; SB3 zapisuje w checkpointach też stan
  optymalizatora, wznowienie jest czyste w obrębie tej samej wersji env/obs).

## 9. Dalsze kroki

1. Reward v2 (rozdz. 4.6) + trening od zera (~5.5 h).
2. Ocena: success rate w eval (nie sam reward), wideo z `--record`.
3. Kalibracja szumu percepcji do zmierzonego błędu rzeczywistego systemu (AprilTag/YOLO).
4. Pipeline sprzętowy: estymacja pozy boardu → mapowanie obs → polityka → OSC Kinovy;
   detekcja wciśnięcia z siły+kinematyki; maszyna stanów nadzorcy.
5. ~~Retrening 6DOF od zera na poprawionej geometrii~~ — **zrobione**
   (rozdz. 6.16, 6.17). 6DOF osiąga **80/100** przy nominalnym progu 12 mm.
   Wyniki 6.8–6.14 pozostają nieaktualne: dotyczyły zadania z czterema
   usterkami geometrii i chwytaka.
   ~~**Kolejny etap = zacieśnianie** fine-tunem na gotowej polityce~~ —
   **zrobione** (rozdz. 6.18): zamknięty chwytak + bramka palcowa + pełne kary
   v2.3 dały **52/100** przy kolizyjności **4.7× niższej** (8.8 zamiast 41.6
   kroku/ep). Przewidywany koszt zamknięcia chwytaka (~32 pp) się potwierdził.
   Bieg **kolapsuje po ~2.5M kroków** — do powtórzenia z wygaszaniem
   `depress_shaping_k` albo `collision_cost = 2.0`, budżet 3M (punkt 11).
6. Powtórzyć na poprawionej geometrii pomiary, które opierały się na starej:
   skan `base_x_offset` (dawne „0.50 m od ściany = optimum"), porównanie
   manipulowalności 6DOF vs 7DOF, oraz baseline 7DOF przy **wolnym** chwytaku
   — bez tego porównanie 6DOF/7DOF pozostaje niekontrolowane.
7. Rozważyć tryb montażu „na podłodze" z regulaminu jako drugi wariant
   w domain randomization.
8. (Opcjonalnie) porównanie AprilTag vs YOLO jako rozdział pracy.
9. ~~**Obniżyć kolizyjność 6DOF**~~ — **zrobione rewardem** (rozdz. 6.18):
   `collision_cost` 0.5 → 5.0 zbiło kolizyjność 41.6 → 8.8 kroku/ep. To jedyny
   przypadek w projekcie, w którym naprawa zachowania rewardem się udała —
   w odróżnieniu od prób z rozdz. 6.5–6.6 chodziło o kontakt **ramienia**
   z tablicą, a nie o gracji ruchu, i kara nie dotykała kontaktu chwytaka
   z celem. Limit siły/prędkości TCP w `SafetyLayer` pozostaje potrzebny jako
   druga warstwa (pozostałe 8.8 kroku/ep + artefakt QACC z 6.18).
10. Wpiąć model 6DOF w nadzorcę sim2real zamiast modelu 7DOF. Kandydaci:
    `logs/board_6dof/s2/best_model/best_model.zip` (**74/100 przy h = 1500**,
    zamknięty chwytak + bramka palcowa = **protokół sprzętowy**, rekomendowany)
    albo `logs/board_6dof/depress_ft/ppo_board_final.zip` (80/100 przy h = 1000,
    ale wolny chwytak i 41.6 kroku kolizji/ep). Uwaga: **obs 120 vs 128**,
    modele nie są przenośne, `SimIO` wymaga przełącznika robota
    (`training/eval_supervisor.py` tworzy dziś na sztywno `robot="Kinova3"`).
    Test akceptacyjny nadzorcy powtórzyć przy h = 1500, nie 1000.
11. ~~**Powtórzyć etap zacieśniania bez kolapsu** przez obcięcie nagrody~~ —
    **zrobione, WYNIK NEGATYWNY** (rozdz. 6.20): bieg s3 zdegradował się tak
    samo jak s2, tylko szybciej, a model ze szczytu jest nierozróżnialny od
    punktu startowego (p = 1) przy **wyższej** kolizyjności. Hipoteza
    o konflikcie shaping-vs-kara obalona. Sufit ~52 % przy pełnym v2.3 jest
    odporny na strojenie rewardu — dalsze próby tą drogą **nie mają
    uzasadnienia** (to już trzecia u 6DOF i szósta w projekcie).
13. **Kolejny krok ma być STRUKTURALNY, nie rewardowy.** Kandydaci:
    ~~(a) dłuższy horyzont~~ — **zrobione i WYCZERPANE** (rozdz. 6.21, 6.23):
    51 → 74 → **85/100** przy h = 1000 / 1500 / 2000. Dalsze wydłużanie nie ma
    sensu **zadaniowego** (2000 kroków = 100 s wobec 75 s nadzorcy z retry),
    choć rozkład formalnie wciąż dotyka limitu (max 1926);
    (b) inna poza bazy / `base_x_offset` — skan nigdy nie został powtórzony
    na poprawionej geometrii (patrz punkt 6); (c) parametry OSC (sztywność,
    limit prędkości), które wpływają na precyzję docisku bez dotykania
    rewardu. **(b) i (c) pozostają nietestowane.**
14. **Rozważyć zamknięcie tematu na obecnym modelu.** `s2/best_model` =
    **74/100 przy h = 1500** (85/100 przy h = 2000; 51/100 przy nieaktualnym
    już h = 1000) przy zamkniętym chwytaku, bramce palcowej i pełnych karach
    jest modelem sprzętowo poprawnym; nadzorca ma warstwę retry, która u 7DOF
    podniosła 90/100 → 92/100 przy 75 s (rozdz. 5.1). Do pracy inżynierskiej
    wynikiem jest **udokumentowana ścieżka i uczciwie zmierzone ograniczenie**,
    a nie koniecznie wyższy procent.
12. Zmierzyć od nowa modele z 6.16–6.18 w środowisku ze ścianą (6.19).
    **Zrobione dla `s2/best_model`**: 51/100 przy 15.4 kroku kolizji/ep
    (sukces bez zmian, kolizyjność +75 % — pomiar w rozdz. 6.19). Pozostaje
    `depress_ft/ppo_board_final.zip` (80/100 bez ściany), jeśli będzie
    potrzebny do porównań w pracy.

15. **Geometria przeniesiona na wymiary z Webots (2026-09-01, rozdz. 6.24).**
    `BOARD_Z` 0.60 → 0.64, `KINOVA_BASE_Z` 0.65 → 0.62, promień gniazd
    0.120 → 0.107, szum percepcji ~3× w górę, nowa oś `base_z_noise = 0.03`.
    Do zrobienia w kolejności:
    - fine-tune 2M z `s2/best_model`
      (`training/configs/ppo_board_6dof_webots_ft.yaml`); kryterium: jeśli
      w ciągu 1M sukces nie wróci powyżej ~20 %, potrzebny scratch;
    - zmierzyć `s2/best_model` w NOWYM env **przed** startem fine-tunu, żeby
      mieć uczciwe „przed dostrojeniem" (bez tego nie ma z czym porównać);
    - sprawdzić rozbicie per przycisk — przy `base_z_noise = 0.03` skrajny
      przycisk potrafi leżeć 21 cm powyżej bazy i osiągalność nie jest
      zweryfikowana; kandydat na zawężenie do 0.02;
    - **zmierzyć miarką realną tablicę na uczelni** (wysokość montażu, promień
      gniazd, wysunięcie i skok grzybka). To rozstrzyga spór Webots↔robosuite
      zamiast go arbitrażować i jest samodzielnym wkładem do pracy:
      „geometria zmierzona" zamiast „geometria przyjęta".

16. **Przyciski w Webots nie mają fizyki** (rozdz. 6.24) — do zbudowania na
    każdym z pięciu gniazd: `Solid` z `boundingObject` i `physics`,
    `SliderJoint` ze sprężyną i tłumieniem, `PositionSensor` do odczytu
    głębokości. Odpowiednik naszego `<joint type="slide">` z `button.xml`.
    Dopiero po pomiarze realnego przycisku, żeby nie odwzorowywać wymiarów
    równie niepotwierdzonych jak obecne.

17. **Model na sprzęt zmieniony (2026-09-07, rozdz. 6.25).** Zamiast
    `s2/best_model` (53/100 @h=1500) obowiązuje
    `logs/board_6dof/sweep/ft_sc1_v23_long/ppo_board_final.zip` —
    **70/100 @h=1500** (77/100 @h=2000), średni sukces 24.8 s zamiast 44.6 s,
    kroki kolizji 6.6 zamiast 37.6, gładkość 1.229 zamiast 2.884. Przyczyną
    poprawy jest `log_std_max` (jeden callback), nie zmiana nagrody ani
    geometrii. Do zrobienia:
    - przemierzyć nadzorcę (rozdz. 5.1) na nowym modelu — retry przy 75 s
      powinien dać więcej niż wcześniejsze 92/100, bo epizody są 1.8x krótsze;
    - zbadać `stuck` 1 → 6: obejrzeć te epizody przez `watch_board --record`
      i sprawdzić, czy to jeden powtarzalny tryb awarii;
    - **przetrenować 7DOF z `log_std_max`** dla porównania — dotychczasowy
      baseline 7DOF jest z innej geometrii (6.22) i z polityką o `std` 13.7,
      więc porównanie 6DOF/7DOF nadal jest niekontrolowane;
    - rozważyć `log_std_max` jako domyślną wartość w `train_board.py`, a nie
      opcję — żaden bieg bez niego nie uniknął eksplozji.

18. **Nadzorca: wyzwalacz retry oparty na limicie `j4` (2026-09-07, rozdz. 6.25).**
    Diagnoza `stuck` dała mierzalny sygnał, którego nadzorca dziś nie używa:
    `j4` w granicach ok. 3° od limitu (`[-2.10, +2.10]` rad) przez N kolejnych
    kroków. Utknięcia spędzają tak 73.6 % epizodu, sukcesy 20 % (p = 0.0031).
    `joint_states` Kinovy podaje `j4` wprost, więc detektor jest identyczny
    w symulacji i na sprzęcie. Do zrobienia:

    - **Dodać `wrist_limit` jako drugi wyzwalacz w `RetryManager`** obok
      istniejącego `timeout=10 s`. Obecny wyzwalacz czeka 200 kroków bezczynnie;
      detektor `j4` wykryje blokadę w kilkadziesiąt kroków, oszczędzając budżet
      nadzorcy.
    - **Zmienić strategię odjazdu.** `RetryManager.update()` ustawia waypoint na
      `btn_top - press_axis * retreat_dist`, czyli **prosto w tył wzdłuż osi
      wciskania**. Ramię wraca tą samą linią i najpewniej ląduje w tej samej
      konfiguracji, więc `j4` znów oprze się o limit. Retry musi **zmieniać
      konfigurację**, nie tylko odsuwać TCP: odjazd w bok albo przez pozycję
      pośrednią o innym znaku `j4`.
    - **Zweryfikować zysk.** 9 z 24 porażek to utknięcia, więc pułap idealnego
      retry to **~85/100**, nie 100/100. Zmierzyć `supervisor/` na nowym modelu
      i porównać z 76/100 bez nadzorcy.
    - **Sim2real:** `percep_pos_bias` jest w symulacji stały na epizod, więc
      retry go nie zmienia. Na sprzęcie ArUco przeliczy pozę po odjeździe, ale
      tylko przy **zmianie punktu obserwacji** — retry z tej samej pozy kamery
      odtworzy ten sam błąd. Odjazd powinien więc zmieniać także widok kamery
      nadgarstkowej.
    - **Rozważyć naprawę przyczyny, nie skutku:** sprawdzić, czy przy montażu
      Gen3 na Spocie da się obrócić bazę ramienia tak, żeby `j4` pracował dalej
      od limitu w typowej pozie roboczej. To usunęłoby blokadę zamiast ją
      obchodzić.

19. **Sim2sim warstwa B2 — zamknięcie pętli (rozdz. 6.27).** Warstwy A, B0 i B1
    są domknięte: kontroler, obserwacja i polityka odtwarzają robosuite.
    Do zrobienia w kolejności:
    - `action_to_target()` — pozycja `eef_pos + action[0:3] * 0.05`, orientacja
      na razie bez zmian. **Odjąć `GRIP_OFFSET` wzdłuż lokalnej osi Z**:
      `read_tcp()` zwraca punkt chwytu, a `/compute_ik` oczekuje kołnierza,
      więc bez tego ramię celuje 14.5 cm za daleko. Delty orientacji **nie
      składać przez kąty Eulera** — to nie jest złożenie obrotów; poprawnie
      robi się to na kwaternionach, po domknięciu pozycji.
    - **Przeliczyć rzeczywistą pozę omniboardu z Webotsa do ramki bazy.**
      Most podaje dziś geometrię treningową (`button_pose()` zwraca stałe
      z robosuite). Kształt płyty w obu symulatorach jest zgodny, nieznana jest
      poza bazy względem niej. Bez tego ramię minie przycisk o kilka centymetrów
      i będzie to wyglądać na błąd polityki.
    - `pick_target()` — dziś stałe 0. Wykrycia wciśnięcia w Webots **nie da się
      zrobić**, bo przyciski nie mają fizyki (punkt 16), więc przełączanie celu
      musi na razie iść z nadzorcy po czasie albo po dystansie.
    - **Wymienić chwytak w Webots z 2f_140 na 2f_85** przed jakimikolwiek
      pomiarami kontaktu — w laboratorium jest Robotiq 85.
    - Odczytać rzeczywisty stan chwytaka zamiast stałych, gdy tylko sprzęt na to
      pozwoli. Polityka reaguje na ten blok nieproporcjonalnie mocno
      (rozdz. 6.27).

20. **Sim2sim B2 — sufit regulatora (rozdz. 6.29).** Obie ścieżki wykonawcze
    kończą na `/kinova_joint_trajectory_controller/joint_trajectory`, który
    realizuje ok. 1/3 zadanego punktu. To wąskie gardło, nie IK i nie Servo.
    Do zrobienia, w tej kolejności:
    - **Sterownik prędkościowy lub momentowy w Webots** zamiast położeniowego.
      To usuwa sufit u źródła, ale wymaga ingerencji w driver MASKOR.
    - **Fine-tune z randomizacją wzmocnień w robosuite** — opakowanie skalujące
      osie akcji przed OSC, współczynniki losowane na epizod (0.3–1.2).
      NIE w Webots: nie ma tam fizyki przycisków, więc nagroda jest
      nieobliczalna, a 1M kroków przy 20 Hz to ~14 h zegara.
    - Przeliczyć realną pozę omniboardu (punkt 19) — nadal nierobione, most
      celuje w geometrię treningową.
    - Zmienione w repozytorium MASKOR: `moveit_joint_limits.yaml`,
      `max_acceleration` 0.7→10.0 (stawy 1–3) i 1.5→15.0 (4–6). Oryginał
      zapisany w nagłówku pliku.

## 10. Źródła

Wszystko, na co powołują się liczby w tym dokumencie, z zaznaczeniem **gdzie dokładnie**
w źródle i **do czego** zostało użyte. Kolejność: sprzęt, oprogramowanie, literatura.
Przy każdym źródle rozdział, w którym jest wykorzystane.

### 10.1. Dokumentacja sprzętu

| źródło | co z niego wzięte | gdzie użyte |
|---|---|---|
| **Kinova, *User Guide Gen3 R07***, <https://www.kinovarobotics.com/uploads/User-Guide-Gen3-R07.pdf> — tab. 46 (limity ogólne), tab. 48 i 49 (przyspieszenia, sekcja 6 DoF), tab. 50 (momenty) | prędkości 1.39 / 1.22 rad/s; przyspieszenia **twarde** 5.2 (j1–3) i 10.0 (j4–6) rad/s²; rozróżnienie: 1.0 rad/s² z tab. 49 dotyczy **tylko** angular joystick / joint trajectory, nie toru twist; momenty 39 / 9 N·m; „acceleration will max out at acceleration limit" (robot nie faultuje) | 6.37, 6.44, 6.48 |
| **`ros2_kortex`**, `kortex_description/arms/gen3/6dof/config/joint_limits.yaml` oraz `twist_limits.yaml` | 0.8727 rad/s dla wszystkich 6 stawów (= 50°/s, limit admitancji); twist 0.5 m/s i 1.74 rad/s | 6.31, 6.32, 6.37 |
| **Karta katalogowa E-stopu** (grzybek Ø 22/30 mm, parametry producenta) | skok **5 mm**, rozwarcie styku 2 mm, siła **25 N**, zatrzask przy pełnym skoku | 4.3, 6.33 |
| **Robotiq 2F-85** (chwytak laboratoryjny, zgodny z symulacją; w Webots jest 2F-140) | zgodność modelu chwytaka; stałe `GRIPPER_*_MED` w moście | 6.27, 6.41 |

### 10.2. Oprogramowanie i jego dokumentacja

| źródło | co z niego wzięte | gdzie użyte |
|---|---|---|
| **MuJoCo, *Computation / Numerical integration***, <https://mujoco.readthedocs.io/en/stable/computation/index.html> | „mjData.qacc holds the velocity difference (v+ − v)/h rather than the continuous-time acceleration"; „the same state yields a different qacc under a different timestep"; dla integratorów jednokrokowych (Euler — nasz) „finite-differenced accelerations will not correspond to the continuous-time acceleration" | **6.48** — nazywa nasz błąd pomiarowy |
| **MuJoCo, *XML reference***, <https://mujoco.readthedocs.io/en/stable/XMLreference.html> | `armature` jako dodatkowa bezwładność stawu (nasz j5 ma 0, stąd setki rad/s² z resztkowego momentu); `solref`, `jnt_range` | 6.34, 6.48 |
| **robosuite — `LinearInterpolator`**, `robosuite/utils/traj_utils.py:25`, podłączany w `controllers/parts/arm/osc.py` jako `interpolator_pos` / `interpolator_ori`; <https://robosuite.ai/docs/simulation/controller.html> | `total_steps = ceil(ramp_ratio · controller_freq / policy_freq)`, domyślnie 0.2; własny mechanizm frameworka do ograniczania przyspieszenia **zadanej** trajektorii, wiązany w dokumentacji z wykonalnością na sprzęcie | 6.48, **6.49** — po treningu dołożyć się nie da (0/8); dla j1–j3 obniża p99 z ~20 do 3.3–6.7 |
| **MASKOR / FH Aachen, `webots_ros2_spot`**, <https://github.com/MASKOR/webots_ros2_spot>, gałąź `kinova_gen3` — `protos/Spot.proto`, `protos/Kinect.proto`, `resource/moveit_servo_config.yaml`, `resource/moveit_joint_limits.yaml` | geometria korpusu Spota i kamery przeliczona do ramki ramienia; TF `base_link → gen3_base_link` = [0.256, 0, 0.112]; `publish_period`; limity planera | 6.24, 6.29, 6.41, 6.42 |
| **`goldengeko/robosuite_training_examples`**, <https://github.com/goldengeko/robosuite_training_examples> | punkt wyjścia konfiguracji treningu | 6.7 |

### 10.3. Literatura

| źródło | co z niego wzięte | gdzie użyte |
|---|---|---|
| **Fujita, Maeda, *Clipped Action Policy Gradient*, ICML 2018**, <https://arxiv.org/abs/1802.07564> | „policies are usually optimized as if the actions are not clipped"; agent „receives the same reward for any sampled action that falls outside the bounds"; kara za normę akcji poza zakresem jako znane obejście; estymator gradientu świadomy przycinania | **6.47, 6.48** — dokładnie nasz problem zerowego gradientu przy przycinaniu, opisany od 2018 |
| **Aljalbout, Frank, Karl, van der Smagt, *On the Role of the Action Space in Robot Manipulation Learning and Sim-to-Real Transfer*** (arXiv 2312.03673), <https://arxiv.org/abs/2312.03673> | 250 agentów, 13 przestrzeni sterowania (w tym OSC) i ich wpływ na spełnianie ograniczeń przy transferze | 6.48 |
| ***Non-Prehensile Throwing: A Reinforcement Learning Perspective***, <https://www.alphaxiv.org/abs/2609.00771> | ta sama architektura częstotliwości (polityka 20 Hz, kontroler sprzętowy 500 Hz); kary za przyspieszenie i szarpnięcie „to keep the motion within the robot's physical limits", mierzone w skali polityki | 6.48 |
| ***Generating Realistic Arm Movements in Reinforcement Learning: A Quantitative Comparison of Reward Terms and Task Requirements***, <https://arxiv.org/pdf/2402.13949> | ilościowe porównanie członów nagrody wymuszających gładki ruch — do kalibracji wag zamiast dobierania „na oko" | 6.48 |

### 10.4. Opóźnienia w pętli sterowania (martwy czas)

| źródło | co z niego wzięte | gdzie użyte |
|---|---|---|
| **Kinova, `ros_kortex/kortex_driver/readme.md`** (gałąź `noetic-devel`), <https://github.com/Kinovarobotics/ros_kortex/blob/noetic-devel/kortex_driver/readme.md> | „The default value is **40 Hz**" (publish rate `base_feedback` i `joint_state`); „the robot's high level commands function at a rate of **40Hz**"; „**The base high level commands are treated every 25 ms inside the robot**"; „High level control cannot be achieved at a rate faster than 40 Hz for now" | **6.54** — kwantyzacja toru wysokopoziomowego: 25 ms na wejściu i 25 ms na sprzężeniu, czyli 0.5–1.0 naszego kroku sterowania |
| **`applied-ai-lab/kortex_hardware`** (interfejs `ros_control` osób trzecich), <https://github.com/applied-ai-lab/kortex_hardware> | „For position and velocity control, we currently support **high-level servoing mode, which runs at 40Hz**"; „effort (torque) control using the **low-level servoing mode**, which runs at **1KHz**" | 6.54 — niezależne potwierdzenie 40 Hz; Ethernet zalecany zwłaszcza dla momentu |
| **Katsikopoulos, Engelbrecht, *Markov decision processes with delays and asynchronous cost collection*, IEEE TAC 48(4):568–574 (2003)**, <https://www.semanticscholar.org/paper/bcbae6f03d0d36371456b90d94d86ffdaed25390> | Rozdzielenie TRZECH opoźnień: obserwacji, akcji i kosztu. Opoźnienie obserwacji i akcji **równoważne** z punktu widzenia agenta; MDP z opoźnieniami redukuje się do MDP bez opoźnień, różniącego się tylko **rozmiarem przestrzeni stanu** (rozszerzonej o **ostatnio wydane akcje**) | **6.52, 6.54** — podstawa decyzji „modelujemy opoźnieniem AKCJI"; zastrzeżenie: opoźnienie NAGRODY to trzecia, osobna kategoria |
| **Malmir, Josifovski, Klarmann, Knoll, *DiAReL*** (arXiv:2306.09010, IEEE TCST), <https://arxiv.org/abs/2306.09010> | „augmenting the state space of agents with a **finite time window of recently committed actions**" — praktyczna realizacja redukcji Katsikopoulosa dla sim2real | 6.54 — wskazuje historię akcji w obserwacji jako właściwe rozszerzenie stanu (u nas JEJ NIE MA) |
| Praktyka randomizacji opoźnienia w literaturze sim2real (m.in. przegląd <https://arxiv.org/pdf/2502.13187>) | „the discrete simulated delay is randomly sampled from the uniform distribution **U(0,m) at the beginning of each episode and kept constant** during the episode"; brak standardowego zakresu dla manipulatorów — wartości z pomiaru na platformie (33 ms; 30–70 ms; 90–290 ms jako test obciążeniowy; 0.1–0.7 s dla hydrauliki) | 6.54 — niezależne potwierdzenie naszej implementacji `action_delay_steps: [lo, hi]` losowanej per epizod |

### 10.5. Źródła odrzucone

- **Sufit ok. 13 Hz dla pętli prędkości przez gRPC wysokopoziomowe Gen3** — podaje to
  pojedyncza nakładka osób trzecich, bez metodyki pomiaru. **Nie cytować jako liczby**;
  traktować wyłącznie jako sygnał, że bywa gorzej niż deklarowane 40 Hz (6.54).
- **arXiv 2606.05236** — wynik wyszukiwania sugerował opis tętnienia prędkości stawów w MJX
  przy ciasnych limitach długości cięgien (i nieskuteczność filtru średniej kroczącej), co
  pasowałoby do 6.48. **Sprawdzony pełny tekst pracy: tego tam nie ma.** Snippet wyszukiwarki
  nie był pokryty treścią. Nie cytować.
- **PR #241 w `ros2_kortex`** (1.3963 / 1.2218 rad/s) — zmieniał tagi `<velocity>`
  w `gen3_macro.xacro`, **nie** plik limitów. Pierwotne założenie 1.6× za luźne, sprostowane
  w 6.31.
- **Nagranie z German Open** — wykorzystane tylko jako obserwacja, że wciskanie odbywa się
  zamkniętym chwytakiem. Orientacji narzędzia z nagrania **nie da się zmierzyć**, więc hipoteza
  o pozie startowej „w tablicę" pozostaje kandydatem do sprawdzenia, nie wnioskiem (6.33).
