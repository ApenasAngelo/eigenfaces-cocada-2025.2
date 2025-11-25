import sys
import os
from PIL import Image


def resize_images(input_folder, output_folder, width, height):
    output_path = os.path.abspath(output_folder)

    # Criar pasta de saída se não existir
    os.makedirs(output_path, exist_ok=True)

    # Extensões de imagem suportadas
    image_extensions = (".png", ".pgm")

    # Processar todos os arquivos de imagem
    image_files = [
        f for f in os.listdir(input_folder) if f.lower().endswith(image_extensions)
    ]

    if not image_files:
        print(f"Nenhuma imagem encontrada em {input_folder}")
        return

    for image_file in image_files:
        try:
            input_path = os.path.join(input_folder, image_file)
            img = Image.open(input_path)

            # Redimensionar sem manter proporção (esticando)
            resized_img = img.resize((width, height), Image.LANCZOS)

            output_file = os.path.join(output_path, image_file)
            resized_img.save(output_file)
            print(f"Redimensionado: {image_file} -> {width}x{height}")
        except Exception as e:
            print(f"Erro ao processar {image_file}: {e}")

    print(f"\nRedimensionamento concluído: {len(image_files)} arquivo(s) processado(s)")


if __name__ == "__main__":
    if len(sys.argv) != 5:
        print("Uso: python resize.py <input_folder> <output_folder> <width> <height>")
        sys.exit(1)

    input_folder = sys.argv[1]
    output_folder = sys.argv[2]

    try:
        width = int(sys.argv[3])
        height = int(sys.argv[4])
    except ValueError:
        print("Erro: width e height devem ser números inteiros")
        sys.exit(1)

    if not os.path.exists(input_folder):
        print(f"Erro: A pasta de entrada '{input_folder}' não existe")
        sys.exit(1)

    if width <= 0 or height <= 0:
        print("Erro: width e height devem ser maiores que zero")
        sys.exit(1)

    resize_images(input_folder, output_folder, width, height)
