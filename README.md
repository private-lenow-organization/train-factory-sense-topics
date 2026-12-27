# TrainFactory: Sense / Topics

Учебный проект: обучение BERT-подобной multilabel-модели классификации тем (русская разметка sense/topics, 18 классов).

Стек:

- **PyTorch + Transformers** — обучение sequence classification модели;
- **Hydra** — композиция конфигов и переопределение параметров из CLI;
- **ClearML OSS** — трекинг параметров, метрик, графиков; запуск через `clearml-agent`;
- **PEFT** — опциональная LoRA-адаптация;
- **Poetry** — управление зависимостями.

Задача multilabel, поэтому дефолтная функция потерь — взвешенный `BCEWithLogitsLoss` (`pos_weight` по частотам классов train). Задание занятия — заменить её на **Asymmetric Loss (ASL)** — см. [`asl.md`](./asl.md).

---

## Быстрый запуск

### Установка зависимостей

```bash
poetry install
```

`torch` объявлен в зависимостях проекта, а в `pyproject.toml` подключён отдельный источник колёс PyTorch с CUDA (`pytorch_cu130`) — при установке на Linux ставится CUDA-сборка, и обучение доступно на GPU. После установки проверьте, что torch собрал с CUDA:

```bash
poetry run python -c "import torch; print(torch.cuda.is_available())"
```

Если вывод `False`, переустановите torch из источника `pytorch_cu130` (см. секцию «GPU-обучение» ниже).

### Конфигурация ClearML

Конфиг ClearML по умолчанию лежит в `~/clearml.conf` и создаётся интерактивно:

```bash
clearml-init
```

Мастер спросит адрес ClearML server (webserver), файлы логов и credentials. После этого все команды работают без дополнительных переменных окружения.

Если по умолчанию стоит несколько профилей, переключение выполняется так:

```bash
clearml-get-context                        # список доступных профилей
clearml-get-context --switch <profile>     # переключить активный профиль
```

Либо использовать отдельный конфиг-файл и указывать его через переменную окружения. Рядом с репозиторием лежит готовый `clearml.conf` (адрес сервера + credentials); в git он не коммитится:

```bash
clearml-init --file ./clearml.conf
export CLEARML_CONFIG_FILE=./clearml.conf
```

Переменная `CLEARML_CONFIG_FILE` действует до конца сессии shell. Если её не задавать, ClearML использует `~/clearml.conf`.

> Конфиг содержит credentials — не коммитьте его в git.

### Запуск обучения

```bash
poetry run python train.py
```

По умолчанию применяется `configs/config.yaml`:

```yaml
defaults:
  - dataset: default
  - model: rumodernbert
  - trainer: default
  - _self_
```

Датасет загружается из ClearML Dataset по `dataset.dataset_id` (в нём ожидаются файлы `train.csv` и `test.csv`: колонка `text` + 18 колонок классов). Валидационная выборка нарезается из train (`dataset.val_size`, по умолчанию 20%).

---

## Параметры запуска (Hydra overrides)

### Выбор конфига из группы

```bash
# другие модели: ai-forever/rubert-base-cased, ai-forever/ruRoberta-large
poetry run python train.py model=rubert
poetry run python train.py model=ruroberta

# другой датасет (файл configs/dataset/<name>.yaml)
poetry run python train.py dataset=mysplit
```

### Изменение вложенных параметров

```bash
# параметры модели
poetry run python train.py model.use_lora=true model.lora_r=16
poetry run python train.py model.layers_to_train_count=4

# включить LLRD-оптимизатор (learning rate decay по глубине слоёв)
poetry run python train.py model.use_llrd=true model.base_lr=8e-5

# параметры обучения
poetry run python train.py trainer.learning_rate=3e-5 trainer.batch_size_train=32
```

### Пример полного набора параметров

```bash
poetry run python train.py \
  model=rumodernbert \
  model.use_lora=true \
  model.lora_r=12 \
  model.lora_dropout=0.4 \
  trainer.epochs=10 \
  trainer.batch_size_train=32
```

### Multirun

Каждая комбинация параметров создаёт отдельный прогон с собственными метриками:

```bash
poetry run python train.py -m \
  model=rubert,rumodernbert \
  model.use_lora=false,true \
  trainer.learning_rate=3e-5,5e-5
```

---

## GPU-обучение

### Локально

Если CUDA-сборка torch установлена (см. «Установка зависимостей»), GPU подхватывается автоматически — ничего настраивать не нужно. Проверка:

```bash
poetry run python -c "import torch; print(torch.cuda.is_available())"
```

### В Colab

Готовый ноутбук для обучения на GPU (Colab):
<https://colab.research.google.com/drive/12PcdQ2sa265_Ulw8Anr6IXVrfWSeDEI8?usp=sharing>

Ноутбук устанавливает зависимости, клонирует репозиторий и запускает тот же `train.py` с ClearML-логированием.

> Чекпоинты на диск не сохраняются (`trainer.save_strategy: no`) — веса и метрики уезжают только в ClearML, диск не забивается.

---

## Задание: обучение на функции ASL

Дефолтный loss — взвешенный BCE (`dataset.use_weighted_loss: true`). Нужно реализовать **Asymmetric Loss** и сравнить качество с BCE:

1. Теория и рецепты подключения — в [`asl.md`](./asl.md) (разделы «Принцип работы», «Реализация», «Рекомендации по гиперпараметрам»).
2. Добавить зависимость: `poetry add timm`.
3. Реализовать `AsymmetricLossMultiLabel`-обёртку по образцу `create_weighted_loss_func` в `src/optimize.py` и подключить её через тот же аргумент `compute_loss_func` конструктора `Trainer`. Сейчас функция потерь создаётся в `src/dataset.py::prepare_data` (переменная `loss_fn`) и передаётся в `Trainer` в `train.py` — добавьте здесь выбор BCE/ASL.
4. Завести пресет параметров loss в `configs/dataset/` (или отдельной группе) — так, чтобы выбор BCE/ASL переключался override из CLI.
5. Рекомендованные дефолты ASL: `gamma_pos=0`, `gamma_neg=4`, `clip=0.05`. Сравнить `macro_f1` / `roc_auc` на val между BCE и ASL в ClearML UI.

---

## Структура проекта

```text
.
├── train.py                     # entrypoint обучения: ClearML Task + HF Trainer
├── clearml.conf                 # ClearML config (credentials; проверить .gitignore)
├── pyproject.toml               # Poetry-проект и зависимости (torch cu130)
├── asl.md                       # теория и практика ASL (материал к занятию)
├── configs/
│   ├── config.yaml              # основной Hydra config
│   ├── dataset/default.yaml     # dataset_id, val_size, max_len, threshold, loss-веса
│   ├── model/                   # rubert.yaml, ruroberta.yaml, rumodernbert.yaml
│   └── trainer/default.yaml     # epochs, lr, batch sizes, метрики
└── src/
    ├── config.py                # structured dataclass-схемы конфигов
    ├── dataset.py               # загрузка ClearML Dataset, токенизация, взвешенный loss
    ├── modeling.py              # AutoModel + LoRA / заморозка слоёв / LLRD
    ├── metrics.py               # macro f1/precision/recall, f0.5, f2, roc_auc
    ├── optimize.py              # LLRD-оптимизатор, compute_loss_func (BCE)
    └── clearml_utils.py         # отчёты: classification report, ROC, PR curves
```

---

## Что логируется в ClearML

Скрипт `train.py`:

1. Инициализирует ClearML Task (проект `clearml.project_name`, имя — `clearml.task_name`).
2. Грузит датасет из ClearML Dataset по `dataset.dataset_id`, токенизирует.
3. Строит модель: `AutoModelForSequenceClassification` (`problem_type="multi_label_classification"`), опционально LoRA либо заморозка базы + тренировка головы / N верхних слоёв.
4. Обучает через HF `Trainer` с `report_to="clearml"`: логгируются метрики эпох (`eval_loss`, macro `f1`, `precision`, `recall`, `roc_auc`), системные метрики (GPU utilization, память).
5. После обучения делает predict на test и логирует отчёты (`generate_and_log_reports`):
   - classification report (per-class precision/recall/F1, в т.ч. псевдокласс `none`);
   - confusion matrix (co-occurrence, Plotly heatmap);
   - ROC-кривые (micro-average + per-class);
   - Precision-Recall кривые.

Порог бинаризации вероятностей — `dataset.class_threshold` (по умолчанию 0.8).

---

## Рекомендованный рабочий процесс

1. Убедиться, что `dataset.dataset_id` указывает на актуальный датасет (доступ к ClearML server из `~/clearml.conf` или `./clearml.conf`).
2. Запустить один прогон (`train.py`) и проверить задачу в ClearML UI: конфиг, кривые обучения, отчёты.
3. Менять параметры через Hydra overrides из CLI (или Clone + Enqueue через UI, как в обычном clearml-agent workflow).
4. Реализовать ASL и повторить эксперимент, сравнив val-метрики BCE и ASL.

---

## Примечания

- `clearml.conf` содержит credentials — при наличии локального `~/clearml.conf` он не нужен; следите, чтобы файл с секретами не попал в git.
- GPU в этом проекте обязателен для полноразмерных моделей (`ruRoberta-large`, fine-tuning BERT): на CPU обучение очень медленное. Для быстрых экспериментов подойдёт `model=rubert` с `model_name: cointegrated/rubert-tiny2` или LoRA.
- Если агент не видит изменения кода, проверьте доступ к репозиторию и commit на стороне агента.
