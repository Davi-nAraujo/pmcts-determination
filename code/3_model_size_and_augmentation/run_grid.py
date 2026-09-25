"""Stage 3 — model size x augmentation policy, and binary vs quaternary.

Executa os 18 modelos num dataset com splits fixos (train/val/test).
Realiza a materialização (flattening) dinâmica da estrutura aninhada do dataset 
para o formato esperado pelo YOLO de acordo com a tarefa (binária ou quaternária).
Avalia o modelo estritamente no split de teste, calculando métricas absolutas,
e limpa os datasets temporários gerados para economizar espaço em disco.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
from ultralytics import YOLO

# Importações do seu ecossistema
from protocol import paths, runner, units

sys.path.insert(0, str(Path(__file__).resolve().parent))

STAGE = 3

SCALES = {
    "nano": "yolo26n-cls.pt",
    "small": "yolo26s-cls.pt",
    "medium": "yolo26m-cls.pt",
}

CONDITIONS = {
    "onlyours": {"offline": True, "online": False},
    "augyolo": {"offline": False, "online": True},
    "bothaug": {"offline": True, "online": True},
}
assert list(SCALES) == units.SCALES and list(CONDITIONS) == units.CONDITIONS

ONLINE_OFF = {
    "scale": 0.0,
    "fliplr": 0.0,
    "flipud": 0.0,
    "erasing": 0.0,
    "auto_augment": None,
    "hsv_h": 0.0,
    "hsv_s": 0.0,
    "hsv_v": 0.0,
}


def hyp_for(condition: str) -> dict:
    hyp = dict(runner.load_hyp())
    if not CONDITIONS[condition]["online"]:
        hyp.update(ONLINE_OFF)
    return hyp


def flatten_split(source_split: Path, target_split: Path, task: str):
    """Mapeia a hierarquia split/Sexo/Paciente/Regiao para split/Classe no YOLO via symlinks."""
    target_split.mkdir(parents=True, exist_ok=True)
    
    # Itera sobre Sexo (Feminino / Masculino)
    for sex_dir in [d for d in source_split.iterdir() if d.is_dir()]:
        sex = sex_dir.name
        
        # Itera sobre Pacientes (2F, 3F, etc.)
        for patient_dir in [d for d in sex_dir.iterdir() if d.is_dir()]:
            
            # Itera sobre Região (Crânio / Pelve)
            for region_dir in [d for d in patient_dir.iterdir() if d.is_dir()]:
                region = region_dir.name
                
                # Define a classe alvo baseada na tarefa
                if task == "binary":
                    class_name = sex
                else:  # quaternary
                    class_name = f"{sex}_{region}"
                    
                class_target_dir = target_split / class_name
                class_target_dir.mkdir(parents=True, exist_ok=True)
                
                # Cria os symlinks das imagens
                for img in region_dir.iterdir():
                    if img.is_file():
                        # Previne colisão de nomes prefixando o ID do paciente
                        symlink_path = class_target_dir / f"{patient_dir.name}_{img.name}"
                        if not symlink_path.exists():
                            symlink_path.symlink_to(img.resolve())


def prepare_dataset(base_dataset: Path, work_dir: Path, condition: str, task: str, n_aug: int, seed: int) -> Path:
    """Prepara o dataset do YOLO traduzindo a hierarquia e aplicando augmentation no treino se necessário."""
    augmented_dir = work_dir / f"dataset_{condition}"
    if augmented_dir.exists():
        shutil.rmtree(augmented_dir)
    augmented_dir.mkdir(parents=True, exist_ok=True)

    # 1. Mapear splits de Validação e Teste (somente symlinks)
    for split in ["val", "test"]:
        split_source = base_dataset / split
        split_target = augmented_dir / split
        if split_source.exists():
            flatten_split(split_source, split_target, task)

    # 2. Mapear e/ou aumentar o split de Treino
    train_source = base_dataset / "train"
    
    if CONDITIONS[condition]["offline"]:
        # Cria um diretório temporário achatado para alimentar a função augment_tree
        train_plain = work_dir / "train_plain_temp"
        if train_plain.exists():
            shutil.rmtree(train_plain)
        flatten_split(train_source, train_plain, task)
        
        from augment import augment_tree
        manifest = augment_tree(train_plain, augmented_dir / "train", n_aug=n_aug, seed=seed)
        shutil.rmtree(train_plain) # Limpa o temporário
        
        print(f"    [Offline Augmentation] {manifest['total_originals']} -> "
              f"{manifest['total_images']} imagens de treino ({manifest['expansion_factor']}x)")
    else:
        # Apenas achata a estrutura com symlinks
        flatten_split(train_source, augmented_dir / "train", task)
        print("    [Offline Augmentation] Desativada. Usando treino original mapeado.")

    return augmented_dir


def run_cell(scale: str, condition: str, task: str, args) -> dict:
    """Executa o treino num dataset fixo e avalia no split de teste."""
    name = units.grid_cell(scale, condition, task)
    unit = units.begin_unit(STAGE, name)
    print(f"\n--- {name} ---")

    base_dataset = Path("/home/nexus/Desktop/pmcts-determination/data/dataset_final_140pacientes")
    if not base_dataset.exists():
        raise FileNotFoundError(f"Pasta raiz não encontrada: {base_dataset}")

    work_dir = Path(f"/home/nexus/Desktop/pmcts-determination/results/3_model_size_and_augmentation/{name}")
    work_dir.mkdir(parents=True, exist_ok=True)
    
    dataset_path = prepare_dataset(base_dataset, work_dir, condition, task, args.n_aug, args.seed)
    hyp = hyp_for(condition)
    
    model = YOLO(SCALES[scale])
    model.train(
        data=str(dataset_path), 
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        patience=args.patience,
        project=str(work_dir),
        name="train_run",
        seed=args.seed,
        **hyp
    )

    print(f"\n    Avaliando {name} estritamente no split de TESTE...")
    metrics = model.val(data=str(dataset_path), split="test")

    # Extrair a matriz de confusão absoluta em formato NumPy
    cm = metrics.confusion_matrix.matrix
    
    # Cálculos absolutos
    hits = int(np.trace(cm))
    total = int(np.sum(cm))
    misses = total - hits
    accuracy = hits / total if total > 0 else 0.0

    # Totais por linha (verdadeiros) e por coluna (previstos)
    true_totals = np.sum(cm, axis=1)
    pred_totals = np.sum(cm, axis=0)
    
    # Matriz de Confusão Normalizada (dividida pelos totais reais da classe)
    cm_norm = cm / (true_totals[:, np.newaxis] + 1e-15)

    # Cálculo por classe (Precision, Recall, F1)
    per_class = {}
    precisions, recalls, f1s = [], [], []
    
    # Mapeamento dos nomes das classes configurados pelo YOLO
    class_names = metrics.names if hasattr(metrics, 'names') else {i: f"class_{i}" for i in range(cm.shape[0])}
    
    for i in range(cm.shape[0]):
        tp = cm[i, i]
        p = tp / pred_totals[i] if pred_totals[i] > 0 else 0.0
        r = tp / true_totals[i] if true_totals[i] > 0 else 0.0
        f1 = 2 * (p * r) / (p + r) if (p + r) > 0 else 0.0
        
        class_name = class_names[i]
        per_class[class_name] = {
            "precision": float(p),
            "recall": float(r),
            "f1": float(f1)
        }
        
        precisions.append(p)
        recalls.append(r)
        f1s.append(f1)
        
    macro_precision = float(np.mean(precisions))
    macro_recall = float(np.mean(recalls))
    macro_f1 = float(np.mean(f1s))

    row = {
        "cell": name,
        "scale": scale,
        "condition": condition,
        "task": task,
        "test_correct": hits,
        "test_misses": misses,
        "test_total": total,
        "test_accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "per_class": per_class,
        "confusion_matrix_absolute": cm.tolist(),
        "confusion_matrix_normalized": cm_norm.tolist()
    }
    
    units.write_unit(STAGE, name, row, {
        "n_aug": args.n_aug,
        "offline_augmentation": CONDITIONS[condition]["offline"],
        "online_augmentation": CONDITIONS[condition]["online"]
    })
    
    print(f"  -> Resultado Teste: Acurácia {accuracy:.4f} | Acertos {hits}/{total} | Erros {misses}")

    # Limpeza do dataset efêmero para não acumular arquivos no HD
    print(f"    Limpando o dataset temporário de {name} para libertar espaço no disco...")
    if dataset_path.exists():
        shutil.rmtree(dataset_path)

    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scales", nargs="+", choices=list(SCALES), default=list(SCALES))
    parser.add_argument("--conditions", nargs="+", choices=list(CONDITIONS), default=list(CONDITIONS))
    parser.add_argument("--tasks", nargs="+", choices=["quaternary", "binary"], default=["quaternary"])
    parser.add_argument("--full", action="store_true", help="Ambas as tarefas para formar o grid")
    parser.add_argument("--n-aug", type=int, default=4, help="Cópias offline por imagem")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=100)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--seed", type=int, default=paths.seed())
    parser.add_argument("--smoke", action="store_true", help="Roda apenas 2 epochs")
    args = parser.parse_args()

    if args.full:
        args.tasks = ["quaternary", "binary"]
    if args.smoke:
        args.epochs = 2

    cells = [(s, c, t) for t in args.tasks for c in args.conditions for s in args.scales]
    print(f"Iniciando treino de {len(cells)} modelos com splits fixos e flattening dinâmico.")
    
    for s, c, t in cells:
        run_cell(s, c, t, args)

    print("\nA execução foi concluída. Pode gerar a tabela de resultados com:")
    print("    python code/protocol/aggregate.py --stage 3")
    return 0


if __name__ == "__main__":
    sys.exit(main())