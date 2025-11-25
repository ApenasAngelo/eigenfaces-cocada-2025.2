import sys
import os
from pathlib import Path
from PIL import Image


def convert_pgm_to_png(input_folder, output_folder):
    input_path = Path(input_folder)
    output_path = Path(output_folder)

    # Criar pasta de saída se não existir
    output_path.mkdir(parents=True, exist_ok=True)

    # Processar todos os arquivos .pgm
    pgm_files = list(input_path.glob("*.pgm"))

    if not pgm_files:
        print(f"Nenhum arquivo .pgm encontrado em {input_folder}")
        return

    for pgm_file in pgm_files:
        try:
            img = Image.open(pgm_file)
            output_file = output_path / (pgm_file.stem + ".png")
            img.save(output_file, "PNG")
            print(f"Convertido: {pgm_file.name} -> {output_file.name}")
        except Exception as e:
            print(f"Erro ao converter {pgm_file.name}: {e}")

    print(f"\nConversão concluída: {len(pgm_files)} arquivo(s) processado(s)")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Uso: python pgm2png.py <input_folder> <output_folder>")
        sys.exit(1)

    input_folder = sys.argv[1]
    output_folder = sys.argv[2]

    if not os.path.exists(input_folder):
        print(f"Erro: A pasta de entrada '{input_folder}' não existe")
        sys.exit(1)

    convert_pgm_to_png(input_folder, output_folder)
