<div align="center">

# Геометрический ML для Физики и Beyond

**Предсказание HOMO-LUMO gap на QM9 с EGNN, TDA и табличными бейзлайнами**

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![PyG](https://img.shields.io/badge/PyTorch_Geometric-3C2179?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch-geometric.readthedocs.io/)
[![QM9](https://img.shields.io/badge/Dataset-QM9-0ea5e9?style=for-the-badge)](https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.datasets.QM9.html)
[![DLS](https://img.shields.io/badge/Course-Deep_Learning_School-6366f1?style=for-the-badge)](https://deeplearningschool.ru/)

*Исследовательский итоговый проект · Deep Learning School*

<br>

| Лучший результат | EGNN (110k train) | Test MAE | Test R² |
|:--|:--:|:--:|:--:|
| **HOMO-LUMO gap** | без TDA | **0.285 eV** | **0.895** |

</div>

---

## О проекте

Молекулярные свойства зависят от **3D-геометрии** и **симметрий** пространства. В этом проекте сравниваются три подхода к предсказанию **HOMO-LUMO gap** на датасете [QM9](https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.datasets.QM9.html):

| Подход | Идея |
|:--|:--|
| **EGNN** | E(n)-эквивариантная графовая сеть — инвариантность к поворотам и перестановкам атомов |
| **TDA** | Топологические дескрипторы из Vietoris-Rips комплекса (H₀, H₁, H₂) |
| **Бейзлайны** | FCNN, Random Forest, XGBoost на табличных признаках |

Дополнительно реализован **decision pipeline**: по топологическим prior-ам (KMeans по TDA) автоматически выбирается лучшая архитектура для новой молекулы.

---

## Оглавление

- [Структура репозитория](#-структура-репозитория)
- [Архитектура пайплайна](#-архитектура-пайплайна)
- [Детали реализации](#-детали-реализации)
- [Результаты](#-результаты)
- [Быстрый старт](#-быстрый-старт)
- [Содержание notebook](#-содержание-notebook)
- [Ресурсы](#-ресурсы)

---

## Структура репозитория

```
geom-ml-qm9-homo-lumo/
├── README.md
├── report/
│   └── equivariant_neural_networks_itz.ipynb   # основной notebook (Google Colab, T4 GPU)
├── data/
│   └── qm9/                                  # датасет (не коммитить, ~330 МБ)
├── models/                                   # веса EGNN
│   ├── egnn_no_tda_best.pt
│   └── egnn_with_tda_best.pt
└── results/
    ├── comparison_results.csv                # сводная таблица метрик
    ├── final_results.json                    # метрики + история обучения + topological priors
    └── tda_architecture_pipeline.pkl         # pipeline выбора архитектуры
```

> **Примечание.** Датасет QM9 скачивается автоматически при первом запуске notebook в `data/qm9/` и не должен попадать в git (большой размер).

---

## Архитектура пайплайна

```mermaid
flowchart LR
    subgraph input [" "]
        A[("QM9<br/>3D coords + atom types")]
    end

    subgraph features ["Извлечение признаков"]
        B["TDA<br/>Vietoris-Rips + ripser"]
        C["EGNN<br/>графовая модель"]
        D["Табличные<br/>дескрипторы"]
    end

    subgraph tda_out ["TDA → 12 признаков"]
        E["H₀ / H₁ / H₂<br/>n · sum · max · mean life"]
    end

    subgraph models ["Модели"]
        F["EGNN + TDA"]
        G["EGNN"]
        H["FCNN / RF / XGB<br/>± TDA"]
    end

    subgraph eval ["Оценка"]
        J["Test: MAE · RMSE · R²"]
    end

    subgraph bonus ["Super-максимум"]
        K["KMeans → topological priors"]
        L["recommend_architecture()"]
    end

    A --> B & C & D
    B --> E
    E --> F & H
    C --> G
    D --> H
    F & G & H --> J
    E --> K --> L

    style A fill:#0ea5e9,color:#fff,stroke:none
    style J fill:#10b981,color:#fff,stroke:none
    style L fill:#6366f1,color:#fff,stroke:none
```

---

## Детали реализации

<details open>
<summary><b>1. Подготовка данных (QM9)</b></summary>

<br>

| Параметр | Значение |
|:--|:--|
| Train / Val / Test (полный split) | 110 000 / 10 000 / 10 831 |
| Train / Val / Test (честное сравнение) | 15 000 / 3 000 / 2 000 |
| Целевая переменная | `gap` — HOMO-LUMO gap (индекс 4 в QM9) |
| Нормализация | z-score по train |
| Вход EGNN | one-hot типов атомов (H, C, N, O, F) + 3D-координаты |

</details>

<details>
<summary><b>2. TDA-пайплайн</b></summary>

<br>

1. По 3D-координатам атомов строится **Vietoris-Rips комплекс** (`ripser`, `maxdim=2`).
2. Из персистентных диаграмм H₀, H₁, H₂ извлекаются **12 признаков** (по 4 на размерность):
   - число конечных точек (`n`);
   - сумма, максимум и среднее **lifetime** (birth → death).
3. Точки с `death = inf` отфильтровываются; результат проходит `nan_to_num`.
4. **EGNN + TDA:** признаки нормализуются по train и конкатенируются к one-hot вектору атома (graph-level TDA → broadcast на узлы).
5. **Табличные модели:** 12 базовых дескрипторов + 12 TDA = **24 признака**.

Базовые табличные признаки (12): число атомов, статистики атомных номеров, счётчики H/C/N/O/F, mean/std расстояний от центра.

</details>

<details>
<summary><b>3. EGNN-пайплайн</b></summary>

<br>

Собственная реализация **E(n)-Equivariant GNN** по [Satorras et al., 2021](https://arxiv.org/abs/2102.09844):

| Параметр | Значение |
|:--|:--|
| Архитектура | 4 слоя `EGNNLayer`, `hidden_dim=64` |
| Вход | one-hot [5] (+ TDA [12] в расширенной версии) |
| Сообщения | зависят от инвариантных расстояний ‖xᵢ − xⱼ‖² |
| Координаты | заморожены (`new_pos = pos`) для стабильности на QM9 |
| Оптимизация | Adam, lr=1e-3, 50 эпох (30 эпох для fair subsample) |
| Batch size | 64 |
| Метрики | MAE, RMSE, R² в eV (после денормализации) |

**Режимы обучения:**

| Режим | Train | Назначение |
|:--|:--:|:--|
| **Full** | 110k | максимальное качество, без TDA |
| **Subsample** | 15k | честное сравнение с бейзлайнами |

</details>

<details>
<summary><b>4. Бейзлайны</b></summary>

<br>

| Модель | Признаки | Обучение |
|:--|:--:|:--|
| **FCNN** | 12 или 24 | MLP, 200 эпох, Adam |
| **Random Forest** | 12 или 24 | 200 деревьев, `random_state=42` |
| **XGBoost** | 12 или 24 | 500 итераций, `max_depth=6` |

</details>

<details>
<summary><b>5. Topological priors → выбор архитектуры</b></summary>

<br>

1. TDA-признаки для **5000** молекул → нормализация → **KMeans (K=4)**.
2. Кластеры интерпретируются по H₀/H₁:
   - **cyclic-rich** — много циклов (H₁);
   - **extended** — много компонент (H₀);
   - **compact** — мало топологических особенностей.
3. На test-подвыборке для каждого кластера сравниваются ошибки EGNN и табличных моделей.
4. Строится `recommend_architecture(pos)` → сохраняется в `tda_architecture_pipeline.pkl`.

</details>

---

## Результаты

Метрики на **test**-выборке. Split **15k** — общая подвыборка 15k/3k/2k; **full** — train 110k.

### Сводная таблица

| Модель | TDA | Split | MAE ↓ | RMSE ↓ | R² ↑ |
|:--|:---:|:-----:|------:|-------:|-----:|
| 🏆 **EGNN (110k)** | — | full | **0.285** | **0.391** | **0.895** |
| EGNN | ✓ | 15k | 0.309 | 0.419 | 0.879 |
| EGNN | — | 15k | 0.472 | 0.602 | 0.751 |
| Random Forest | ✓ | 15k | 0.734 | 0.944 | 0.387 |
| XGBoost | ✓ | 15k | 0.743 | 0.963 | 0.362 |
| FCNN | — | 15k | 0.924 | 1.085 | 0.190 |
| FCNN | ✓ | 15k | 0.943 | 1.116 | 0.142 |
| Random Forest | — | 15k | 0.960 | 1.167 | 0.062 |
| XGBoost | — | 15k | 0.969 | 1.187 | 0.031 |

### Ключевые выводы

```
EGNN (110k)          ████████████████████  MAE 0.285 eV   R² 0.895   ← лучший результат
EGNN + TDA (15k)     ██████████████████    MAE 0.309 eV   R² 0.879
EGNN (15k)           ██████████████        MAE 0.472 eV   R² 0.751
RF + TDA (15k)       ████████              MAE 0.734 eV   R² 0.387
FCNN (15k)           ████                  MAE 0.924 eV   R² 0.190
```

1. **Лучшая модель** — EGNN на полном train (110k): Test MAE = **0.285 eV**, R² = **0.895**.
2. **EGNN vs FCNN** (15k, без TDA): MAE 0.472 vs 0.924 — улучшение **~49%** за счёт графовой структуры и SE(3)-инвариантности.
3. **TDA помогает табличным моделям:** RF 0.960 → 0.734, XGBoost 0.969 → 0.743.
4. **TDA улучшает EGNN на подвыборке** (0.472 → 0.309), но полный EGNN без TDA всё равно лучше — графовая модель уже «видит» геометрию напрямую.
5. **Topological priors** позволяют автоматически рекомендовать архитектуру для новой молекулы по её 3D-координатам.

---

## Быстрый старт

### Google Colab (рекомендуется)

1. Откройте [`report/equivariant_neural_networks_itz.ipynb`](report/equivariant_neural_networks_itz.ipynb) в Colab.
2. Runtime → **T4 GPU**.
3. Запустите все ячейки по порядку.
4. Артефакты сохраняются в `results/` и `models/` (в Colab — на Google Drive, см. `project_root` в notebook).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_USERNAME/geom-ml-qm9-homo-lumo/blob/main/report/equivariant_neural_networks_itz.ipynb)

> Замените `YOUR_USERNAME/geom-ml-qm9-homo-lumo` на ваш реальный путь после публикации на GitHub.

### Локальный запуск

Требуется GPU с CUDA и [PyTorch Geometric](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html):

```bash
# PyTorch + CUDA — см. https://pytorch.org/get-started/locally/
pip install torch-geometric ripser persim scikit-learn xgboost pandas matplotlib seaborn tqdm
# PyG-расширения (wheel под вашу версию torch/CUDA):
# pip install pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv -f https://data.pyg.org/whl/torch-2.x+cu1xx.html
```

---

## Зависимости

| Категория | Пакеты |
|:--|:--|
| Deep Learning | `torch`, `torch-geometric`, `torch-scatter`, `torch-sparse`, `torch-cluster`, `torch-spline-conv`, `pyg-lib` |
| TDA | `ripser`, `persim` |
| ML / Data | `scikit-learn`, `xgboost`, `numpy`, `pandas` |
| Визуализация | `matplotlib`, `seaborn` |
| Утилиты | `tqdm` |

Установка в Colab выполняется автоматически в первых ячейках notebook.

---

## Содержание notebook

| Часть | Содержание |
|:-----:|:--|
| **0** | Теория: EGNN, SO(3), TDA, Vietoris-Rips |
| **1** | Настройка Colab, установка зависимостей |
| **2** | Загрузка QM9, EDA, демонстрация симметрий |
| **3** | TDA: персистентные диаграммы, корреляции, PCA |
| **4** | Реализация EGNN (Satorras et al.) |
| **5** | Обучение EGNN без TDA (110k) |
| **6** | Обучение EGNN с TDA (15k) |
| **6.5** | Честное сравнение: EGNN без TDA на 15k |
| **7** | Бейзлайны: FCNN, Random Forest, XGBoost |
| **8** | Сравнительный анализ, таблица результатов |
| **9** | Topological priors → выбор архитектуры |
| **10** | Выводы, сохранение артефактов |

---

## Ресурсы

| Тема | Ссылка |
|:--|:--|
| Equivariant Networks | [Maurice Weiler — blog](https://maurice-weiler.gitlab.io/blog_post/cnn-book_1_equivariant_networks/) |
| EGNN (2021) | [arXiv:2102.09844](https://arxiv.org/abs/2102.09844) · [lucidrains/egnn-pytorch](https://github.com/lucidrains/egnn-pytorch) |
| TDA обзор | [arXiv:1904.11044](https://arxiv.org/pdf/1904.11044) |
| Equivariant ML | [arXiv:2104.13478](https://arxiv.org/abs/2104.13478) |
| QM9 | [PyTorch Geometric docs](https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.datasets.QM9.html) |

---

<div align="center">

**Deep Learning School** · Геометрический ML для Физики и Beyond

*HOMO-LUMO gap · QM9 · EGNN · TDA*

</div>
