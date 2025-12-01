# main.py

"""
Point d'entrée en ligne de commande pour le projet.

Commandes principales :
- prepare : préparer les données (juste vérifier / inspecter)
- train   : entraîner le modèle (Gradient Boosting) et le sauvegarder
- predict : faire des prédictions avec le modèle entraîné
"""

import argparse

from data_preprocessing import prepare_train_test
from train import train_model
from predict import predict_from_file


def cli_prepare(data_path: str):
    X_train, X_test, y_train, y_test = prepare_train_test(data_path)
    print("✅ Données préparées :")
    print(f"   X_train : {X_train.shape}")
    print(f"   X_test  : {X_test.shape}")
    print(f"   y_train : {y_train.shape}")
    print(f"   y_test  : {y_test.shape}")


def cli_train(data_path: str):
    metrics = train_model(data_path)
    print("\n📊 Résumé des métriques (Gradient Boosting) :")
    print(f"   Accuracy : {metrics['accuracy'] * 100:.2f}%")
    print(f"   F1-score : {metrics['f1'] * 100:.2f}%")


def cli_predict(data_path: str, output_path: str):
    df_result = predict_from_file(data_path, output_path=output_path)
    print("🔍 Aperçu des premières lignes prédictes :")
    print(df_result.head())


def build_parser():
    parser = argparse.ArgumentParser(
        description="CLI pour le projet de classification de médicaments (Gradient Boosting)"
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # prepare
    p_prepare = subparsers.add_parser("prepare", help="Préparer les données")
    p_prepare.add_argument("--data", required=True, help="Chemin vers le CSV")

    # train (toujours Gradient Boosting)
    p_train = subparsers.add_parser("train", help="Entraîner le modèle (Gradient Boosting)")
    p_train.add_argument("--data", required=True, help="Chemin vers le CSV")

    # predict
    p_predict = subparsers.add_parser(
        "predict", help="Prédire depuis un fichier CSV avec le modèle entraîné"
    )
    p_predict.add_argument("--data", required=True, help="Chemin vers le CSV")
    p_predict.add_argument(
        "--output",
        default="outputs/predictions.csv",
        help="Chemin de sortie pour les prédictions",
    )

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "prepare":
        cli_prepare(args.data)
    elif args.command == "train":
        cli_train(args.data)
    elif args.command == "predict":
        cli_predict(args.data, args.output)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
