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


logger = logging.getLogger(__name__)
_MODELS = ("rules", "catboost")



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
        command.add_argument("--model", choices=_MODELS, default="rules", help="Архитектура модели.")
        command.add_argument("--model-path", type=Path, help="Файл CatBoost (.cbm).")

    train = commands.add_parser("train", help="Обучить модель на CSV с target.")
    train.add_argument("--model", choices=("catboost",), default="catboost")
    train.add_argument("--input", type=Path, required=True, help="Размеченный train CSV.")
    train.add_argument("--output", type=Path, required=True, help="Выходной файл модели CatBoost.")
    train.add_argument("--folds", type=int, default=5, help="Количество фолдов для выбора порога.")
    train.add_argument("--iterations", type=int, default=500, help="Число деревьев CatBoost.")
    train.add_argument("--threads", type=int, help="Количество потоков CPU.")

    return parser


def _load_model(name: str, path: Path | None) -> PriceModel:
    if name == "rules":
        return RulesPriceModel()

    if path is None:
        raise ValueError(f"Модели {name} требуется --model-path")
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


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command in ("predict", "train") and args.input.resolve() == args.output.resolve():
        parser.error("--input и --output должны указывать на разные файлы")
    if args.command in ("predict", "evaluate"):
        if args.model != "rules" and args.model_path is None:
            parser.error(f"Модели {args.model} требуется --model-path")
        if args.model == "rules" and args.model_path is not None:
            parser.error("--model-path применяется к CatBoost")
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
        if args.command == "train":
            _train(args)
            return 0
        model = _load_model(args.model, args.model_path)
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
        logger.error("Зависимости %s недоступны (%s). Установите requirements-%s.txt", model_name, error, model_name)
        return 1
    return 0
