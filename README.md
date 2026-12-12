# Извлечение цены из переговоров

Модель извлекает максимальную сумму, которую покупатель готов заплатить. Ответом служит точный фрагмент реплики покупателя или `NONE`, если предложение не найдено.

## Как получить `answer.csv`

Скачайте исходные CSV из задания и положите их в `data/train.csv`, `data/val.csv` и `data/test.csv`. Ниже приведён воспроизводимый запуск CatBoost на CPU с Python 3.12. Выполните команды из корня проекта.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-catboost.txt
python -m src train --model catboost --input data/train.csv --output artifacts/catboost.cbm --threads 6
python -m src evaluate --model catboost --model-path artifacts/catboost.cbm --input data/val.csv
python -m src predict --model catboost --model-path artifacts/catboost.cbm --input data/test.csv --output answer.csv
```

Команда `evaluate` считает Macro-F1 точного извлечения цены и класса `NONE` на отложенном `val`. Выходной CSV содержит `chat_id,target_price` в порядке строк исходного файла. Для экспериментов с RuBERT установите `requirements-rubert.txt` и используйте команды ниже.

## Модели

| Параметр `--model` | Как выбирается ответ |
|---|---|
| `rules` | Эвристики по формату суммы и контексту торга. |
| `catboost` | Ранжирование кандидатов по числовым и лексическим признакам. |
| `rubert-candidate` | Отдельная оценка каждого кандидата в контексте соседних реплик. |
| `rubert-joint` | Совместная оценка кандидатов и `NONE` за один проход по диалогу. |

## Эвристические правила

Нужен Python 3.10+ и файлы CSV в каталоге `data/`. Вариант `rules` использует регулярные выражения и правила, поэтому его можно сразу запустить на CPU.

```bash
python3 -m src evaluate --model rules --input data/val.csv
python3 -m src predict --model rules --input data/test.csv --output artifacts/rules_predictions.csv
python3 -m unittest discover -s tests -v
```

Входные столбцы — `chat_id`, `vertical`, `payload`. Для обучения и оценки нужен также `target`. В `payload` сообщения покупателя имеют `side=false`. Команда `predict` для любой модели записывает CSV с заголовком `chat_id,target_price`, сохраняя порядок строк и точное написание идентификаторов, включая ведущие нули. Для загрузки на платформу назовите выбранный файл `answer.csv`. Уровень логов задаётся перед командой, например `python3 -m src --log-level DEBUG evaluate --input data/val.csv`.

## CatBoost с лексическими признаками

Лексические признаки и CatBoost обучаются на CPU. Для этого варианта используйте Python 3.10–3.12. В проекте проверен Python 3.12.

Для каждого кандидата модель использует символьные n-граммы длиной 2–5, формат суммы, позицию и ранг среди сумм, текст рядом с кандидатом и соседние реплики с ролями. Положительную метку получают варианты, которые посимвольно совпадают с `target`. Диалоги, в которых эталонная цена отсутствует среди кандидатов, исключаются из обучения классификатора и учитываются при оценке.

Фолды разделяются по `chat_id` со стратификацией по вертикали и наличию цены. Словарь n-грамм строится внутри каждого train-фолда, порог для `NONE` выбирается по совокупности прогнозов на отложенных фолдах. После выбора порога CatBoost обучается на полном `train`. Деревья, словарь и порог хранятся в одном файле `.cbm`.

## RuBERT с отдельной оценкой кандидатов

RuBERT cross-encoder получает отдельную последовательность для каждого кандидата. Сумма выделена маркерами в реплике покупателя, а предыдущая и следующая реплики помечены ролями. Обучение использует точное совпадение с `target`. Модель возвращает исходный фрагмент с максимальной вероятностью или `NONE`, если вероятность ниже порога.

По умолчанию используется [Conversational RuBERT Base](https://huggingface.co/DeepPavlov/rubert-base-cased-conversational). Для быстрого прогона задайте `RUBERT_BACKBONE=cointegrated/rubert-tiny2` и отдельный `RUBERT_RUN_DIR`. Результаты для разных энкодеров сохраняются отдельно. [Карточка rubert-tiny2](https://huggingface.co/cointegrated/rubert-tiny2).

### Перенос проекта

Подключите VPN ННГУ. Выполните из корня проекта на своём компьютере, подставив свой логин кластера. В руководстве ННГУ для SSH указан `85.143.2.188:2224`, для рабочих файлов рекомендован `/common/home/<логин>`.

```bash
RUBERT_CLUSTER_USER='ВАШ_ЛОГИН'
RUBERT_CLUSTER="${RUBERT_CLUSTER_USER}@85.143.2.188"
RUBERT_REMOTE_DIR="/common/home/${RUBERT_CLUSTER_USER}/negotiation-price-extraction"
ssh -p 2224 "$RUBERT_CLUSTER" "mkdir -p '$RUBERT_REMOTE_DIR'"
scp -P 2224 -r src scripts data requirements-rubert.txt README.md \
  "${RUBERT_CLUSTER}:${RUBERT_REMOTE_DIR}/"
ssh -p 2224 "$RUBERT_CLUSTER"
```

На кластере ННГУ используйте команды из следующего раздела. На других кластерах с доступным Python 3.11 или 3.12 можно создать `venv`. [Установка PyTorch](https://pytorch.org/get-started/locally/).

```bash
cd ~/negotiation-price-extraction
python3 -m venv .venv-rubert
source .venv-rubert/bin/activate
python -m pip install -r requirements-rubert.txt
```

### Подготовка на кластере ННГУ

По руководству ННГУ доступ в интернет есть на `master`. Установите зависимости и скачайте веса на этом узле до отправки задания. Модуль `miniconda3-py39_4.11.0` предоставляет Conda для создания отдельного окружения с Python 3.11. В примере используется PyTorch 2.6.0 с CUDA 11.8 для Linux x86-64 с glibc от 2.17 и совместимым драйвером NVIDIA. Если у кластера есть поддерживаемое окружение Python с CUDA PyTorch, можно указать его интерпретатор в `RUBERT_PYTHON`. [Сборки PyTorch](https://pytorch.org/get-started/previous-versions/#v260)

```bash
cd "/common/home/$(id -un)/negotiation-price-extraction"
module load miniconda3-py39_4.11.0
conda create --prefix "$PWD/.venv-rubert" python=3.11 pip
export RUBERT_PYTHON="$PWD/.venv-rubert/bin/python"
export PATH="$PWD/.venv-rubert/bin:$PATH"
"$RUBERT_PYTHON" -m pip install 'torch==2.6.0' --index-url https://download.pytorch.org/whl/cu118
"$RUBERT_PYTHON" -m pip install --only-binary=:all: -r requirements-rubert.txt 'transformers<5'
"$RUBERT_PYTHON" -m pip check
"$RUBERT_PYTHON" -c 'from src.training.rubert.candidate import RubertTrainer; print("RuBERT OK")'
```

Проверьте доступность Slurm и раздела A100 перед отправкой задания.

```bash
scontrol ping
sinfo -p p5gpuA100 -o '%P %a %l %D %G'
```

Если `scontrol ping` сообщает, что контроллер не отвечает, отправьте вывод администратору и попросите подтвердить актуальный узел входа и раздел для A100. Перед полным обучением проверьте, что выделенный узел видит GPU и может выполнить операцию CUDA.

```bash
srun --partition=p5gpuA100 --gres=gpu:1 --cpus-per-task=2 --time=00:05:00 \
  "${RUBERT_PYTHON:-.venv-rubert/bin/python}" -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(0)); print(torch.ones(1, device="cuda"))'
```

### Веса базовой модели

Выполните загрузку на `master` из корня проекта. Для запуска RuBERT Candidate через `scripts/rubert_cluster.sh` экспортируйте локальный путь к весам и включите автономный режим. Для RuBERT Joint скрипт автоматически использует веса из `artifacts/pretrained-rubert/` в автономном режиме.

```bash
hf download DeepPavlov/rubert-base-cased-conversational \
  --local-dir artifacts/pretrained-rubert \
  --include 'config.json' 'pytorch_model.bin' 'model.safetensors' 'vocab.txt' '*tokenizer*' 'special_tokens_map.json'
export RUBERT_BACKBONE="$PWD/artifacts/pretrained-rubert"
export HF_HUB_OFFLINE=1
```

### Обучение на train и оценка на val

Для Slurm запустите задание из корня проекта. В примерах указан раздел ННГУ `p5gpuA100`. Для другого кластера укажите его раздел и при необходимости аккаунт. На уже выделенном GPU-узле можно выполнить `bash scripts/rubert_cluster.sh benchmark`. [Параметры sbatch](https://slurm.schedmd.com/sbatch.html).

```bash
sbatch --partition=p5gpuA100 --gres=gpu:1 --cpus-per-task=4 --mem=24G --time=08:00:00 \
  --job-name=rubert-val --output=slurm-rubert-%j.log scripts/rubert_cluster.sh benchmark
```

На пяти фолдах `train` порог для `NONE` выбирается по Macro-F1 на отложенных по `chat_id` диалогах. После этого энкодер обучается на полном `train` и оценивается на отдельном `val`. Чекпойнт сохраняется в `artifacts/rubert_candidate/train/`, отчёт с Macro-F1, покрытием и срезами — в `artifacts/rubert_candidate/val_metrics.txt`. При нехватке памяти GPU можно уменьшить батч через `export RUBERT_BATCH_SIZE=16` перед запуском. Для быстрого пробного задания можно отдельно уменьшить число фолдов и эпох через `RUBERT_FOLDS` и `RUBERT_EPOCHS`.

### Дообучение на train + val и предсказания на test

После завершения первого задания запустите второй этап. Он продолжает обучение из чекпойнта `train` ещё одну эпоху на `train + val` с learning rate `5e-6` и сохраняет порог, подобранный на `train`. После включения `val` в обучение независимой оценкой остаётся отчёт первого этапа.

```bash
sbatch --partition=p5gpuA100 --gres=gpu:1 --cpus-per-task=4 --mem=24G --time=02:00:00 \
  --job-name=rubert-test --output=slurm-rubert-%j.log scripts/rubert_cluster.sh submission
```

На уже выделенном GPU-узле используйте `bash scripts/rubert_cluster.sh submission`. Новая модель записывается в `artifacts/rubert_candidate/train_val/`. Для отправки скачайте `answer.csv` с заголовком `chat_id,target_price`. CSV остальных моделей лежат в своих файлах.

```bash
# На своём компьютере, в той же оболочке, где заданы RUBERT_CLUSTER и RUBERT_REMOTE_DIR
mkdir -p artifacts/rubert_candidate
scp -P 2224 "${RUBERT_CLUSTER}:${RUBERT_REMOTE_DIR}/artifacts/rubert_candidate/answer.csv" artifacts/rubert_candidate/answer.csv
scp -P 2224 "${RUBERT_CLUSTER}:${RUBERT_REMOTE_DIR}/artifacts/rubert_candidate/val_metrics.txt" artifacts/rubert_candidate/val_metrics.txt
head -n 1 artifacts/rubert_candidate/answer.csv
wc -l artifacts/rubert_candidate/answer.csv
```

## RuBERT с совместной оценкой диалога

`rubert-joint` использует тот же базовый RuBERT и тот же генератор кандидатов, что и RuBERT Candidate. Для диалога с кандидатами модель один раз кодирует реплики с ролями и оценивает все фрагменты вместе с `NONE`. Токенизация учитывает границы исходных фрагментов, чтобы варианты вроде `12` и `12к` могли получить разные оценки. При обрезке сохраняются токены кандидатов и их роли, а оставшееся место занимает ближайший контекст с указанием говорящего. Диалоги без кандидатов сразу получают `NONE`. Словарь, данные и окружение готовятся по тем же инструкциям, что для RuBERT Candidate.

На узле входа перенесите проект и данные, подготовьте Python с CUDA-версией PyTorch и скачайте веса по инструкциям для RuBERT Candidate выше. Если окружение и `artifacts/pretrained-rubert/` уже есть, достаточно перенести обновлённые `src/` и `scripts/`. Из корня проекта отправьте задание на обучение и независимую оценку на `val`.

```bash
sbatch scripts/rubert_joint.slurm
```

Задание запрашивает одну GPU в разделе `p5gpuA100` на срок до 8 часов. Параметры можно переопределить флагами `sbatch`. Скрипт использует `.venv-rubert/bin/python` и веса из `artifacts/pretrained-rubert/`. Для других путей задайте `RUBERT_PYTHON` и `RUBERT_BACKBONE` перед запуском. Для другого локального каталога весов также задайте `HF_HUB_OFFLINE=1`.

Порог между лучшим кандидатом и `NONE` подбирается на пяти фолдах `train`. Чекпойнт сохраняется в `artifacts/rubert_joint/train/`, отчёт на `val` — в `artifacts/rubert_joint/val_metrics.txt`, журнал задания — в `slurm-rubert-joint-<job_id>.log`. Если обучение завершилось, а оценку нужно повторить, запустите `sbatch scripts/rubert_joint.slurm evaluate`. Для нового эксперимента задайте отдельный `RUBERT_RUN_DIR`.

Сравнивайте Macro-F1 и время инференса с RuBERT Candidate на том же `val`, энкодере и GPU. По умолчанию батч RuBERT Joint содержит 32 диалога, а окно — до 192 токенов. Эти параметры задаются через `RUBERT_BATCH_SIZE` и `RUBERT_MAX_LENGTH`.

После оценки запустите дообучение из чекпойнта RuBERT Joint на одну эпоху по `train + val` с сохранением порога. Скрипт также прогоняет `test`.

```bash
sbatch --time=02:00:00 scripts/rubert_joint.slurm submission
```

На уже выделенном GPU-узле используйте `bash scripts/rubert_joint.slurm` и затем `bash scripts/rubert_joint.slurm submission`. Для отправки скачайте `artifacts/rubert_joint/answer.csv` с заголовком `chat_id,target_price`. Идентификаторы сохраняются строками и в порядке `test.csv`.

### Диагностика запуска RuBERT

Проверка `check` запускает тот же Python на GPU-узле, проверяет CUDA, загружает базовые веса и выполняет один проход выбранной архитектуры. Запустите её из корня проекта перед повторной отправкой длительного задания.

```bash
RUBERT_MODEL=rubert-joint RUBERT_STARTUP_TIMEOUT=120 \
  srun -p p5gpuA100 --gres=gpu:1 --cpus-per-task=2 --mem=12G --time=00:10:00 \
  bash scripts/rubert_cluster.sh check
```

В начале лога скрипт печатает узел, модель, устройство, Python и рабочий каталог. Затем идут отдельные отметки импорта PyTorch, проверки CUDA, загрузки модели и первого шага обучения. Если один из этих шагов завис, через 600 секунд скрипт по умолчанию печатает стек Python и завершает задание с ошибкой. Лимит отдельного шага задаётся через `RUBERT_STARTUP_TIMEOUT` в секундах. Состояние завершённого задания проверяется командой `sacct -j <job_id>`, а путь к логу активного задания указан в поле `StdOut` вывода `scontrol show job <job_id>`.

## Структура проекта

| Путь | Назначение |
|---|---|
| `src/cli.py` | Команды обучения, оценки и подготовки CSV. |
| `src/core/` | Диалоги, чтение CSV, генерация денежных кандидатов и инференс. |
| `src/models/` | Эвристические правила, CatBoost и модели RuBERT. |
| `src/training/` | Обучение CatBoost и вариантов RuBERT. |
| `src/evaluation/` | Метрики, калибровка порогов. |
| `scripts/` | Запуск экспериментов на GPU и задания Slurm. |
| `tests/` | Проверки извлечения цены, формата CSV, моделей и оценки. |

## Результаты на val

| Срез | Диалогов | Macro-F1 правил | Macro-F1 CatBoost | Покрытие кандидатов |
|---|---:|---:|---:|---:|
| Все диалоги | 3 621 | 0,880 | 0,918 | 96,9% |
| Goods | 908 | 0,921 | 0,938 | 98,7% |
| Realty | 687 | 0,859 | 0,875 | 91,7% |
| Services | 593 | 0,725 | 0,750 | 91,5% |
| Transport | 1 433 | 0,862 | 0,919 | 97,6% |
| Несколько сумм | 641 | 0,713 | 0,737 | 94,1% |

| Ошибка на val | Правила | CatBoost |
|---|---:|---:|
| Извлекли цену при эталоне `NONE` | 119 | 74 |
| Вернули `NONE` при размеченной цене | 155 | 114 |
| Выбрали другой фрагмент при размеченной цене | 91 | 61 |

Macro-F1 — среднее между F1 точного извлечения цены и F1 для `NONE`. Любое расхождение в написании цены считается одновременно пропуском эталона и ложным извлечением. Покрытие — доля размеченных цен, которые дословно встречаются среди кандидатов. В срез нескольких сумм попадают диалоги с разными числовыми значениями после объединения вариантов написания одного фрагмента.

Порог правил выбран на пяти фолдах `train`. Порог 3 дал практически тот же средний Macro-F1, что и порог 2, и меньше ложных извлечений в диалогах с числовыми кандидатами и эталоном `NONE` (874 против 1 223).

Для CatBoost на пяти фолдах выбран порог 0,42 с Macro-F1 0,893 по отложенным прогнозам. На локальном CPU полный расчёт метрик на 3 621 диалоге занял 0,33 с для правил и 3,21 с для CatBoost после загрузки модели.

Один тип ошибки на `val` — покупатель спрашивает о цене из объявления. Правила принимали упомянутую сумму за предложение покупателя, хотя эталоном был `NONE`. На таких примерах CatBoost иногда возвращал `NONE` правильно. Этот тип ошибки объясняет, зачем оценивать сумму в контексте реплики и предыдущего сообщения. Всего CatBoost сократил число ложных извлечений при эталоне `NONE` со 119 до 74.
