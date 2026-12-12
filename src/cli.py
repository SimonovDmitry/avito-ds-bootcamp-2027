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
_RUBERT_MODELS = (
    "rubert-candidate", "rubert-joint", "rubert-max-aware", "rubert-hierarchical", "rubert-span", "rubert-verifier",
)
_MODELS = ("rules", "catboost", *_RUBERT_MODELS)
_MODEL_ALIASES = {
    "rubert": "rubert-candidate",
    "rubert-d1": "rubert-max-aware",
    "rubert-d2": "rubert-hierarchical",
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

    compare = commands.add_parser("compare-rubert", help="Сравнить окна и пороги на одном чекпойнте RuBERT.")
    compare.add_argument(
        "--model", type=_canonical_model,
        choices=("rubert-joint", "rubert-max-aware", "rubert-hierarchical"), default="rubert-max-aware",
    )
    compare.add_argument("--model-path", type=Path, required=True, help="Каталог обученного чекпойнта.")
    compare.add_argument("--input", type=Path, required=True, help="Размеченный CSV, отложенный при обучении чекпойнта.")
    compare.add_argument("--max-length", type=int, action="append", default=[], help="Длина окна, флаг можно повторить. По умолчанию 192, 320 и 512 в пределах модели.")
    compare.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    compare.add_argument("--batch-size", type=int, default=32)
    compare.add_argument("--folds", type=int, default=5, help="Число фолдов для проверки порогов.")
    compare.add_argument("--predict-input", type=Path, help="Дополнительный CSV для предсказаний выбранным режимом.")
    compare.add_argument("--output", type=Path, help="CSV предсказаний. Используется вместе с --predict-input.")

    top3 = commands.add_parser("evaluate-top3", help="Выгрузить топ-3 Max-Aware и rubert-span и оценить точное покрытие.")
    top3.add_argument("--input", type=Path, required=True, help="Размеченный CSV, отложенный для обеих моделей.")
    top3.add_argument("--max-aware-path", "--d1-path", type=Path, required=True, help="Каталог чекпойнта rubert-max-aware.")
    top3.add_argument("--span-path", type=Path, required=True, help="Каталог чекпойнта rubert-span.")
    top3.add_argument("--output", type=Path, required=True, help="JSONL с вариантами по диалогам.")
    top3.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    top3.add_argument("--batch-size", type=int, default=16)

    for name in ("evaluate-hybrid", "predict-hybrid"):
        hybrid = commands.add_parser(name, help="Запуск Max-Aware и rubert-span с проверяющей моделью.")
        hybrid.add_argument("--input", type=Path, required=True)
        hybrid.add_argument("--max-aware-path", "--d1-path", type=Path, required=True)
        hybrid.add_argument("--span-path", type=Path, required=True)
        hybrid.add_argument("--verifier-path", type=Path, required=True)
        hybrid.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
        hybrid.add_argument("--batch-size", type=int, default=8)
        hybrid.add_argument("--top-k", type=int, default=8, help="Число различных строк от каждого генератора.")
        if name == "predict-hybrid":
            hybrid.add_argument("--output", type=Path, required=True)
            hybrid.add_argument("--calibration", type=Path, help="Отложенный размеченный CSV для обучения слияния оценок.")
        else:
            hybrid.add_argument("--stack-folds", type=int, default=5, help="Число фолдов слияния оценок. 0 отключает сравнение.")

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
    rubert.add_argument("--max-length", type=int, help="Лимит токенов. По умолчанию 512 для verifier, 320 для span и 192 для остальных.")
    rubert.add_argument("--epochs", type=int, help="По умолчанию 3 при обучении и 1 при дообучении.")
    rubert.add_argument("--learning-rate", type=float, help="По умолчанию 2e-5 при обучении и 5e-6 при дообучении.")
    rubert.add_argument("--folds", type=int, default=5, help="Количество фолдов для выбора порога на train.")
    rubert.add_argument("--lexical", action="store_true", help="Подбирать смесь с CatBoost на фолдах train для Max-Aware и Hierarchical.")
    rubert.add_argument("--train-proposals", type=Path, help="JSONL с вариантами из отложенных фолдов для rubert-verifier.")

    check = commands.add_parser("check-rubert", help="Проверить импорты, устройство, веса и один проход RuBERT.")
    check.add_argument("--model", type=_canonical_model, choices=_RUBERT_MODELS, default="rubert-candidate")
    check.add_argument("--backbone", help="Идентификатор или локальный каталог базовой модели.")
    check.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    check.add_argument("--max-length", type=int)
    check.add_argument("--batch-size", type=int, default=1, help="Размер пробного батча обучения span и verifier.")
    check.add_argument("--lexical", action="store_true", help="Дополнительно проверить импорт CatBoost.")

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
            elif name == "rubert-max-aware":
                from src.models.rubert.max_aware import MaximumAwareRubertPriceModel as model_type
            elif name == "rubert-hierarchical":
                from src.models.rubert.hierarchical import HierarchicalRubertPriceModel as model_type
            elif name == "rubert-span":
                from src.models.rubert.span import SpanRubertPriceModel as model_type
            elif name == "rubert-verifier":
                from src.models.rubert.verifier import RubertVerifier as model_type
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
    if model_name == "rubert-max-aware":
        from src.training.rubert.max_aware import MaximumAwareRubertTrainer

        return MaximumAwareRubertTrainer
    if model_name == "rubert-hierarchical":
        from src.training.rubert.hierarchical import HierarchicalRubertTrainer

        return HierarchicalRubertTrainer
    if model_name == "rubert-span":
        from src.training.rubert.span import SpanRubertTrainer

        return SpanRubertTrainer
    if model_name == "rubert-verifier":
        from src.training.rubert.verifier import VerifierTrainer

        return VerifierTrainer
    return RubertTrainer


def _train_rubert(args: argparse.Namespace) -> None:
    if args.output.exists():
        raise FileExistsError(f"Каталог чекпойнта уже существует: {args.output}")

    with startup_step("Импорт зависимостей обучения RuBERT"):
        from src.models.rubert.candidate import DEFAULT_BACKBONE

        trainer_type = _rubert_trainer_type(args.model)
    default_epochs = 1 if args.warm_start else 3
    default_rate = 5e-6 if args.warm_start else 2e-5
    trainer_options = {"lexical": True} if args.lexical else {}
    if args.train_proposals is not None:
        trainer_options["train_proposals"] = args.train_proposals
    trainer = trainer_type(
        backbone=args.backbone or DEFAULT_BACKBONE, device=args.device,
        max_length=args.max_length, batch_size=args.batch_size, folds=args.folds,
        epochs=args.epochs if args.epochs is not None else default_epochs,
        learning_rate=args.learning_rate if args.learning_rate is not None else default_rate,
        **trainer_options,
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
    if args.lexical:
        try:
            with startup_step("Импорт CatBoost"):
                from catboost import __version__ as catboost_version
        except ImportError as error:
            raise ValueError("Для проверки CatBoost установите requirements-catboost.txt") from error

        logger.info("CatBoost %s", catboost_version)
    trainer = trainer_type(
        backbone=args.backbone or DEFAULT_BACKBONE, device=args.device, max_length=args.max_length,
        batch_size=args.batch_size, epochs=1,
    )
    encoder = trainer._make_encoder()
    model = trainer._fresh_model(encoder, 0.5)
    if args.model in ("rubert-span", "rubert-verifier"):
        trainer.check_training(model)
    dialogue = Dialogue("check", "Goods", (Message("Готов заплатить 500 рублей", False),))
    candidates = CandidateExtractor().extract(dialogue)
    with startup_step("Тестовый проход модели"):
        model.predict(dialogue, candidates)
    logger.info("Проверка RuBERT завершилась успешно")


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    is_hybrid = args.command in ("evaluate-hybrid", "predict-hybrid")
    if is_hybrid and args.top_k < 1:
        parser.error("--top-k должен быть положительным")
    if args.command == "evaluate-hybrid" and (args.stack_folds < 0 or args.stack_folds == 1):
        parser.error("--stack-folds должен быть 0 или не меньше 2")
    if args.command == "predict-hybrid":
        output = args.output.resolve()
        checkpoints = (args.max_aware_path, args.span_path, args.verifier_path)
        if output == args.input.resolve() or any(output.is_relative_to(path.resolve()) for path in checkpoints):
            parser.error("--output должен указывать на отдельный файл вне каталогов чекпойнтов")
        if args.calibration is not None and args.calibration.resolve() in (args.input.resolve(), output):
            parser.error("--calibration должен указывать на отдельный размеченный CSV")
    if args.command == "train-rubert" and args.train_proposals is not None and args.model != "rubert-verifier":
        parser.error("--train-proposals применяется к rubert-verifier")
    if args.command == "train-rubert" and args.lexical and (args.model not in ("rubert-max-aware", "rubert-hierarchical") or args.warm_start):
        parser.error("--lexical применяется при первичном обучении rubert-max-aware и rubert-hierarchical")
    if args.command in ("predict", "train") and args.input.resolve() == args.output.resolve():
        parser.error("--input и --output должны указывать на разные файлы")
    if args.command == "evaluate-top3":
        output = args.output.resolve()
        if output == args.input.resolve() or any(output.is_relative_to(path.resolve()) for path in (args.max_aware_path, args.span_path)):
            parser.error("--output должен указывать на отдельный файл вне каталогов чекпойнтов")
    if args.command == "compare-rubert":
        if (args.predict_input is None) != (args.output is None):
            parser.error("--predict-input и --output задаются вместе")
        if args.output is not None:
            output = args.output.resolve()
            if output in (args.input.resolve(), args.predict_input.resolve()) or output.is_relative_to(args.model_path.resolve()):
                parser.error("--output должен указывать на отдельный файл вне каталога чекпойнта")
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
    model_name = "rubert-max-aware + rubert-span" if args.command == "evaluate-top3" or is_hybrid else args.model
    logger.info("Модель: %s", model_name)
    try:
        if is_hybrid:
            from src.ensemble.hybrid import report_hybrid, run_hybrid
            from src.ensemble.stacking import HybridStack, crossfit_stack

            max_aware = _load_model("rubert-max-aware", args.max_aware_path, device=args.device, batch_size=args.batch_size)
            span = _load_model("rubert-span", args.span_path, device=args.device, batch_size=args.batch_size)
            verifier = _load_model("rubert-verifier", args.verifier_path, device=args.device, batch_size=args.batch_size)
            evaluating = args.command == "evaluate-hybrid"
            results = run_hybrid(max_aware, span, verifier, args.input, top_k=args.top_k, require_target=evaluating)
            if evaluating:
                if args.stack_folds:
                    examples = list(results)
                    print(report_hybrid(iter(examples), crossfit_stack(examples, args.stack_folds)))
                else:
                    print(report_hybrid(results))
            else:
                if args.calibration is not None:
                    calibration = list(run_hybrid(max_aware, span, verifier, args.calibration, top_k=args.top_k, require_target=True))
                    stack = HybridStack()
                    stack.fit(calibration)
                    calibration_ids = {item.example.dialogue.chat_id for item in calibration}
                    examples = list(results)
                    if any(item.example.dialogue.chat_id in calibration_ids for item in examples):
                        raise DatasetError("--input и --calibration содержат общие chat_id")
                    rows = ((item.example.dialogue.chat_id, answer) for item, answer in zip(examples, stack.predict(examples), strict=True))
                else:
                    rows = ((item.example.dialogue.chat_id, item.answer) for item in results)
                count = write_predictions(args.output, rows)
                logger.info("Записано %d предсказаний в %s", count, args.output)
            return 0
        if args.command == "evaluate-top3":
            from src.evaluation.top3 import evaluate_top3

            max_aware = _load_model("rubert-max-aware", args.max_aware_path, device=args.device, batch_size=args.batch_size)
            span = _load_model("rubert-span", args.span_path, device=args.device, batch_size=args.batch_size)
            print(evaluate_top3(max_aware, span, args.input, args.output))
            logger.info("Топ-3 записан в %s", args.output)
            return 0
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
        if args.command == "compare-rubert":
            from src.evaluation.compare_rubert import compare_rubert

            compare_rubert(
                model, args.input, lengths=args.max_length, folds=args.folds,
                predict_input=args.predict_input, output=args.output,
            )
            return 0
        inference = Inference(model, CandidateExtractor())
        if args.command == "predict":
            rows = (
                (example.dialogue.chat_id, prediction)
                for example, prediction, _ in inference.run(args.input)
            )
            count = write_predictions(args.output, rows)
            logger.info("Записано %d предсказаний в %s", count, args.output)
        else:
            if model_name == "rubert-span":
                from src.training.rubert.span import evaluate_span

                evaluation = evaluate_span(model, args.input)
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
