from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

HF_OWNER = "neashton"
HF_DATASET = "ahmedml"
HF_BASE_URL = f"https://huggingface.co/datasets/{HF_OWNER}/{HF_DATASET}/resolve/main"

DEFAULT_DATASET_ROOT = Path("datasets/ahmedml")        # raw boundary_{run}.vtp
DEFAULT_DS_ROOT = Path("datasets/ahmedml_ds")          # voxel-downsampled run_{run}.npz (training input)

RUN_DIR_TEMPLATE = "run_{run}"

DEFAULT_SPLIT_SEED = 42

PRESSURE_FIELD = "pMean"
DEFAULT_VOXEL_SIZE = 0.0066

DEFAULT_DEST_ROOT = DEFAULT_DATASET_ROOT

DATASET_FILE_PATTERNS = {
    "boundary": ["boundary_{run}.vtp"],
    "volume": ["volume_{run}.vtu"],
    "surface": ["ahmed_{run}.stl"],
    "force_mom": ["force_mom_{run}.csv"],
    "force_mom_varref": ["force_mom_varref_{run}.csv"],
    "geo_parameters": ["geo_parameters_{run}.csv"],
    "common": [
        "boundary_{run}.vtp",
        "ahmed_{run}.stl",
        "force_mom_{run}.csv",
        "force_mom_varref_{run}.csv",
        "geo_parameters_{run}.csv",
    ],
}


@dataclass
class TrainConfig:
    """Все настраиваемые параметры обучения пайплайна CNF -> GINO.

    Используется в :mod:`run.train`; любое поле переопределяется одноимённым
    CLI-флагом (``--n-points``, ``--w-data`` и т.д.).
    """

    # ---- данные ----
    runs: Optional[List[int]] = None  # None -> все найденные
    n_points: Optional[int] = None    # voxel-прореживание уже фиксирует точки; None = все точки вокселей
    dataset_root: str = str(DEFAULT_DS_ROOT)  # читаем прореженные npz
    field: str = PRESSURE_FIELD
    cache_mode: str = "subsampled"  # subsampled | full | none
    coord_norm: str = "per_sample"  # per_sample (свой шар на образец) | global (единый шар по train)
    target_norm: str = "global"  # global (один mean/std по всем точкам train, как у OTNO; умолчание с 2026-10-01) | per_sample (mean/std поля каждой формы; на тесте берутся из ground truth — утечка, только для воспроизведения старых ранов)
    val_frac: float = 0.2  # доля ранов в валидацию (0 -> без валидации)
    test_frac: float = 0.0  # доля ранов в тест (только random-сплит; при split_dir берём test.txt)
    split_dir: Optional[str] = None  # папка с train_ids.txt/val_ids.txt -> фикс. сплит вместо random (паритет с OTNO)

    # ---- модель (GINO/FNO) ----
    operator: str = "fno"  # fno | sfno
    latent_encoder: str = "projector"  # projector (фикс. билинейный splat/gather, дёшево по памяти, подвыборочный градиент) | gino (обучаемый GNO, тяжелее)
    out_channels: int = 1
    normal_channels: int = 3  # вход GINO = 3 + 3 + normal_channels
    equirect_height: int = 64        # латентная сетка при expand_factor=None
    equirect_width: int = 128
    expand_factor: Optional[float] = 3.0   # alpha: latent = n_sqrt^2, n_sqrt=ceil(sqrt(alpha*N)); None -> фикс. H×W
    latent_geometry: str = "sphere"  # sphere | torus (R=1, r=0.5, как в OTNO)
    fno_modes: Tuple[int, int] = (16, 16)
    fno_hidden: int = 64
    fno_layers: int = 4
    lifting_channels: int = 256       # абсолютная ширина внутр. слоя lifting MLP (как OTNO=256)
    projection_channels: int = 256    # абсолютная ширина внутр. слоя projection MLP (как OTNO=256)
    use_channel_mlp: bool = True   # как в OTNO (поточечный нелинейный channel-MLP в блоках FNO)
    channel_mlp_expansion: float = 1.0  # как в OTNO (ширина channel-MLP = expansion * hidden)
    channel_mlp_dropout: float = 0.0  # dropout в channel-MLP блоках FNO (регуляризация; OTNO=0)
    norm: Optional[str] = "group_norm"
    norm_groups: int = 1
    factorization: Optional[str] = None
    rank: float = 1.0
    domain_padding: Optional[float] = None  # доля паддинга грида перед FFT (OTNO=0.125); None -> без паддинга
    gno_radius: float = 0.15
    cd_head: bool = False  # projector: домножить входной грид на splat(n·flow_dir) и mean-pool выход -> скаляр Cd (паритет с OTNO)
    flow_dir: Tuple[float, float, float] = (1.0, 0.0, 0.0)  # направление потока для веса n·flow_dir (DrivAerNet: вдоль x)
    cd_cross_normal: bool = False  # cd_head: нормальный признак = cross(splat(n_surf), n_sphere_grid) вместо сырой нормали (паритет с OTNO normal_features)
    splat_kernel: str = "bilinear"  # projector splat/gather: bilinear (4 угла, partition of unity) | gauss (окрестность R=ceil(3σ), острее+плотнее покрытие)
    splat_sigma: float = 0.3        # σ гауссова ядра splat (в ячейках грида); малый σ -> ближе к nearest, сохраняет high-freq
    sphere_grid: str = "equiangular"  # широтная сетка сферы (splat + SHT): equiangular (равномерно по широте, дефолт) |
    # legendre-gauss | lobatto (узлы сгущаются к полюсам, снимают полюсную сингулярность — аналог Chebyshev-узлов OTNO;
    # для legendre-gauss/lobatto SHT-квадратура точна. Ряды splat кладутся ровно на узлы SHT.)

    # ---- Surface map ----
    map_type: str = "ode"  # ode | mlp (direct pointwise endpoint prediction)
    cnf_hidden_width: int = 256   # ширина скрытых слоёв MLP velocity-поля phi(x,t)
    cnf_hidden_layers: int = 3    # число скрытых слоёв velocity-поля (hidden_dims = (width,)*layers)
    cnf_time_embed_dim: int = 64  # размерность time-embedding velocity-поля
    cnf_clip_radius: float = 3.0  # вход velocity-поля проецируется в шар |x|<=R (тождество для живых точек, |x|~1): дрейф ограничен, вылетов в inf нет; 0 = выкл (до 2026-10-08)
    ode_steps: int = 8
    ode_solver: str = "rk4"
    use_adjoint: bool = False
    cnf_offload_cpu: bool = False  # без adjoint: выгружать saved-активации ОДУ в CPU-RAM (против OOM прямого backprop)
    cnf_grad_points: int = 0  # direct backprop: граф CNF только для M случайных точек (0=все); forward всех для FNO

    # ---- веса частей лосса ----
    w_data: float = 1.0
    w_sphere: float = 1.0
    w_sphere_joint: Optional[float] = None  # вес sphere ТОЛЬКО в joint (None -> = w_sphere); >w_sphere держит карту на сфере под data-лоссом, warmup не трогает
    w_unif: float = 0.1
    data_loss: str = "rel_l2"  # rel_l2 | mse | mae (регрессия)
    task: str = "regression"   # regression (поле, rel_l2) | parcellation (классы, CE+Dice)
    unif_kernel: str = "inverse"  # inverse | gaussian
    unif_t: float = 2.0           # bandwidth gaussian-ядра uniformity-лосса
    unif_max_samples: int = 2048  # кап подвыборки точек для O(N^2) uniformity-лосса (None -> все)
    # Регуляризация CNF (FFJORD/Finlay): гасит жёсткость velocity-поля, из-за
    # которой обратная ОДУ adjoint расходится в NaN. >0 включает (только projector).
    # По умолчанию ВЫКЛ (0): нужна только в adjoint-режиме; в direct (лучший ран) не нужна.
    w_kinetic: float = 0.0  # вес kinetic-энергии  mean_t E||phi||^2
    w_jac: float = 0.0      # вес Jacobian-Frobenius mean_t E||J_phi||_F^2 (Хатчинсон)
    w_occ: float = 0.0      # вес анти-комкующего штрафа заполняемости ячеек mean(relu(масса-1)^2); 0 = выкл
    w_spec: float = 0.0     # вес спектр-штрафа: доля энергии таргета за модой spec_modes на латент-гриде
    w_triplet: float = 0.0        # триплет по полю: похожее давление -> рядом на сфере (0 = выкл)
    triplet_anchors: int = 2048   # размер подвыборки якорей M (стоимость O(M^2), только train)
    triplet_k: int = 16           # из скольких кандидатов берём positive/negative
    triplet_margin: float = 0.2   # зазор в хордовом расстоянии на единичной сфере
    spec_modes: int = 32    # порог мод для спектр-штрафа (обычно = fno_modes)
    reg_n_points: int = 4096  # подвыборка точек для регуляризации (0 -> все)
    nan_guard: bool = True   # пропускать optimizer.step() при не-finite градиенте

    # ---- оптимизация ----
    epochs: int = 100
    warmup_epochs: int = 0  # эпох разминки: учим только CNF на sphere+unif(+рег), без FNO/data
    warmup_points: int = 0  # подвыборка точек для разминки CNF (0 = все); новая каждую эпоху
    cnf_lr_scale: float = 1.0  # ЦЕЛЕВОЙ множитель lr CNF в joint-фазе (резко<1 -> карта меняется медленно, не ломается)
    # Расписание разморозки карты в joint (против срыва от шумового градиента свежего FNO):
    # первые cnf_freeze_epochs joint-эпох lr_CNF=0 (учится только FNO на фикс. карте),
    # затем линейный ramp к cnf_lr_scale за cnf_ramp_epochs эпох. 0/0 -> сразу cnf_lr_scale (как раньше).
    cnf_freeze_epochs: int = 0  # joint-эпох с замороженной картой (только FNO)
    cnf_ramp_epochs: int = 0    # joint-эпох плавной разморозки карты (lr_CNF 0 -> cnf_lr_scale)
    lr: float = 1e-3
    weight_decay: float = 1e-4  # как в OTNO (AdamW)
    grad_clip: float = 5.0      # как в OTNO
    scheduler: str = "cosine"   # cosine (наш дефолт) | steplr (родной рецепт OTNO)
    step_size: int = 50         # StepLR step (родной рецепт OTNO ShapeNet)
    gamma: float = 0.5          # StepLR gamma

    # ---- инфраструктура ----
    device: str = "cuda"  # cpu | cuda | mps (train.py авто-детектит cuda; см. main)
    seed: int = 0
    log_dir: Optional[str] = None  # None -> logs/<timestamp>
    log_every: int = 1
    ckpt_every: int = 50
    preload: bool = False  # предзагрузка всего датасета на GPU (убирает стойлы загрузки; математику не меняет)
    verbose: bool = False  # пер-сэмпл прогресс + тайминги стадий (CNF/splat/FNO/gather, backward)
    diag: bool = False  # пер-шаг проверка finite на всех стадиях (forward/loss/grad/веса); стоп на первом NaN
    detect_anomaly: bool = False  # обернуть backward в torch.autograd.set_detect_anomaly (op-уровневый traceback NaN; медленно)
    stab_log: bool = False  # лог устойчивости CNF в stab_log.jsonl (grad-норма, |flowed|, пробы поля); обучение не меняет
    stab_every: int = 200   # шагов между пробами поля скоростей
