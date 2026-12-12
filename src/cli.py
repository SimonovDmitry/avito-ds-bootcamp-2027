import argparse
import csv
import logging
from pathlib import Path

from src.core.candidates import CandidateExtractor
from src.core.data import DatasetError, write_predictions
from src.core.domain import PriceModel
from src.core.inference import Inference
from src.evaluation.metrics import Evaluation
from src.models.rules import RulesPriceModel
from src.models.rubert.startup import startup_step


logger = logging.getLogger(__name__)
_RUBERT_MODELS = ("rubert-candidate", "rubert-joint")
_MODELS = ("rules", "catboost", *_RUBERT_MODELS)
_MODEL_ALIASES = {
    "rubert": "rubert-candidate",
}


def _canonical_model(name: str) -> str:
    return _MODEL_ALIASES.get(name, name)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Извлечение максимального предложения покупателя.")
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO")
    commands = parser.add_subparsers(dest="command", required=True)

    predict = commands.add_parser("predict", help="Записать предсказания в CSV.")
    predict.add_argument("--input", type=Path, required=True, help="Датасет CSV.")
    predict.add_argument("--output", type=Path, required=True, help="Выходной CSV с chat_id и target_price.")

    evaluate = commands.add_parser("evaluate", help="Посчитать метрики на CSV с target.")
    evaluate.add_argument("--input", type=Path, required=True, help="Размеченный датасет CSV.")
    for command in (predict, evaluate):
        command.add_argument("--model", type=_canonical_model, choices=_MODELS, default="rules", help="Архитектура модели.")
        command.add_argument("--model-path", type=Path, help="Файл CatBoost (.cbm) или каталог RuBERT.")
        command.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto", help="Устройство RuBERT.")
        command.add_argument("--batch-size", type=int, default=32, help="Число кандидатов в батче rubert-candidate или диалогов в батче остальных моделей RuBERT.")

    train = commands.add_parser("train", help="Обучить модель на CSV с target.")
    train.add_argument("--model", choices=("catboost",), default="catboost")
    train.add_argument("--input", type=Path, required=True, help="Размеченный train CSV.")
    train.add_argument("--output", type=Path, required=True, help="Выходной файл модели CatBoost.")
    train.add_argument("--folds", type=int, default=5, help="Количество фолдов для выбора порога.")
    train.add_argument("--iterations", type=int, default=500, help="Число деревьев CatBoost.")
    train.add_argument("--threads", type=int, help="Количество потоков CPU.")

    rubert = commands.add_parser("train-rubert", help="Обучить или дообучить RuBERT.")
    rubert.add_argument("--model", type=_canonical_model, choices=_RUBERT_MODELS, default="rubert-candidate")
    rubert.add_argument("--input", type=Path, required=True, action="append", help="Размеченный CSV. Можно повторить при дообучении.")
    rubert.add_argument("--output", type=Path, required=True, help="Новый каталог чекпойнта.")
    source = rubert.add_mutually_exclusive_group()
    source.add_argument("--backbone", help="Идентификатор Hugging Face или локальный каталог базовой модели.")
    source.add_argument("--warm-start", type=Path, help="Чекпойнт train-rubert для продолжения обучения.")
    rubert.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    rubert.add_argument("--batch-size", type=int, default=32)
    rubert.add_argument("--max-length", type=int, help="Лимит токенов. По умолчанию 192.")
    rubert.add_argument("--epochs", type=int, help="По умолчанию 3 при обучении и 1 при дообучении.")
    rubert.add_argument("--learning-rate", type=float, help="По умолчанию 2e-5 при обучении и 5e-6 при дообучении.")
    rubert.add_argument("--folds", type=int, default=5, help="Количество фолдов для выбора порога на train.")

    check = commands.add_parser("check-rubert", help="Проверить импорты, устройство, веса и один проход RuBERT.")
    check.add_argument("--model", type=_canonical_model, choices=_RUBERT_MODELS, default="rubert-candidate")
    check.add_argument("--backbone", help="Идентификатор или локальный каталог базовой модели.")
    check.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    check.add_argument("--max-length", type=int)
    check.add_argument("--batch-size", type=int, default=1, help="Размер пробного батча.")

    return parser


def _load_model(name: str, path: Path | None, *, device: str, batch_size: int) -> PriceModel:
    if name == "rules":
        return RulesPriceModel()

    if path is None:
        raise ValueError(f"Модели {name} требуется --model-path")
    if name in _RUBERT_MODELS:
        with startup_step("Импорт модели RuBERT"):
            if name == "rubert-joint":
                from src.models.rubert.joint import JointRubertPriceModel as model_type
            else:
                from src.models.rubert.candidate import RubertPriceModel as model_type
        return model_type.load(path, device=device, batch_size=batch_size)

    from catboost import CatBoostError

    from src.models.catboost.model import CatBoostPriceModel

    try:
        return CatBoostPriceModel.load(path)
    except CatBoostError as error:
        raise ValueError(f"Не удалось загрузить модель {path}: {error}") from error


def _train(args: argparse.Namespace) -> None:
    from catboost import CatBoostError

    from src.training.catboost import CatBoostTrainer

    trainer = CatBoostTrainer(folds=args.folds, iterations=args.iterations, threads=args.threads)
    try:
        trainer.train(args.input).save(args.output)
    except CatBoostError as error:
        raise ValueError(f"Ошибка CatBoost: {error}") from error
    logger.info("Модель записана в %s", args.output)


def _rubert_trainer_type(model_name: str):
    from src.training.rubert.candidate import RubertTrainer

    if model_name == "rubert-joint":
        from src.training.rubert.joint import JointRubertTrainer

        return JointRubertTrainer
    return RubertTrainer


def _train_rubert(args: argparse.Namespace) -> None:
    if args.output.exists():
        raise FileExistsError(f"Каталог чекпойнта уже существует: {args.output}")

    with startup_step("Импорт зависимостей обучения RuBERT"):
        from src.models.rubert.candidate import DEFAULT_BACKBONE

        trainer_type = _rubert_trainer_type(args.model)
    default_epochs = 1 if args.warm_start else 3
    default_rate = 5e-6 if args.warm_start else 2e-5
    trainer = trainer_type(
        backbone=args.backbone or DEFAULT_BACKBONE, device=args.device,
        max_length=args.max_length, batch_size=args.batch_size, folds=args.folds,
        epochs=args.epochs if args.epochs is not None else default_epochs,
        learning_rate=args.learning_rate if args.learning_rate is not None else default_rate,
    )
    model = trainer.train(args.input, warm_start=args.warm_start)
    logger.info("Сохранение чекпойнта в %s", args.output)
    model.save(args.output)
    logger.info("Модель RuBERT записана в %s", args.output)


def _check_rubert(args: argparse.Namespace) -> None:
    from src.core.domain import Dialogue, Message

    with startup_step("Импорт зависимостей обучения RuBERT"):
        from src.models.rubert.candidate import DEFAULT_BACKBONE

        trainer_type = _rubert_trainer_type(args.model)
    trainer = trainer_type(
        backbone=args.backbone or DEFAULT_BACKBONE, device=args.device, max_length=args.max_length,
        batch_size=args.batch_size, epochs=1,
    )
    encoder = trainer._make_encoder()
    model = trainer._fresh_model(encoder, 0.5)
    dialogue = Dialogue("check", "Goods", (Message("Готов заплатить 500 рублей", False),))
    candidates = CandidateExtractor().extract(dialogue)
    with startup_step("Тестовый проход модели"):
        model.predict(dialogue, candidates)
    logger.info("Проверка RuBERT завершилась успешно")


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command in ("predict", "train") and args.input.resolve() == args.output.resolve():
        parser.error("--input и --output должны указывать на разные файлы")
    if args.command in ("predict", "evaluate"):
        if args.model != "rules" and args.model_path is None:
            parser.error(f"Модели {args.model} требуется --model-path")
        if args.model == "rules" and args.model_path is not None:
            parser.error("--model-path применяется к CatBoost и RuBERT")
        if (
            args.command == "predict" and args.model_path is not None
            and args.model_path.resolve() == args.output.resolve()
        ):
            parser.error("--model-path и --output должны указывать на разные файлы")

    logging.basicConfig(
        level=args.log_level, format="%(asctime)s %(levelname)s %(name)s | %(message)s"
    )
    model_name = args.model
    logger.info("Модель: %s", model_name)
    try:
        if model_name in _RUBERT_MODELS:
            with startup_step("Импорт PyTorch"):
                import torch

            logger.info("PyTorch %s, сборка CUDA %s", torch.__version__, torch.version.cuda)
        if args.command == "check-rubert":
            _check_rubert(args)
            return 0
        if args.command == "train":
            _train(args)
            return 0
        if args.command == "train-rubert":
            _train_rubert(args)
            return 0

        model = _load_model(
            args.model, args.model_path, device=args.device, batch_size=args.batch_size,
        )
        inference = Inference(model, CandidateExtractor())
        if args.command == "predict":
            rows = (
                (example.dialogue.chat_id, prediction)
                for example, prediction, _ in inference.run(args.input)
            )
            count = write_predictions(args.output, rows)
            logger.info("Записано %d предсказаний в %s", count, args.output)
        else:
            evaluation = Evaluation()
            for example, prediction, candidates in inference.run(args.input, require_target=True):
                evaluation.add(example, prediction, candidates)
            if not evaluation.overall.examples:
                raise DatasetError(f"{args.input}: нет строк для оценки")
            print(evaluation.report())
    except (OSError, ValueError, csv.Error) as error:
        logger.error("%s", error)
        return 1
    except ImportError as error:
        requirements = "rubert" if model_name.startswith("rubert") else model_name
        logger.error("Зависимости %s недоступны (%s). Установите requirements-%s.txt", model_name, error, requirements)
        return 1
    return 0
