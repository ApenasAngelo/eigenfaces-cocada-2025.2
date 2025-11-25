import sys
import os
import shutil


def move_files_to_root(root_folder):
    root_path = os.path.abspath(root_folder)

    if not os.path.exists(root_path):
        print(f"Erro: O diretório '{root_folder}' não existe")
        sys.exit(1)

    if not os.path.isdir(root_path):
        print(f"Erro: '{root_folder}' não é um diretório")
        sys.exit(1)

    moved_count = 0
    conflict_count = 0

    # Percorrer recursivamente todas as subpastas
    for dirpath, dirnames, filenames in os.walk(root_path, topdown=False):
        # Pular o diretório raiz
        if dirpath == root_path:
            continue

        for filename in filenames:
            source_path = os.path.join(dirpath, filename)
            dest_path = os.path.join(root_path, filename)

            try:
                # Verificar se já existe arquivo com mesmo nome no destino
                if os.path.exists(dest_path):
                    # Gerar nome único
                    base, ext = os.path.splitext(filename)
                    counter = 1
                    while os.path.exists(dest_path):
                        new_filename = f"{base}_{counter}{ext}"
                        dest_path = os.path.join(root_path, new_filename)
                        counter += 1
                    conflict_count += 1

                shutil.move(source_path, dest_path)
                print(
                    f"Movido: {os.path.relpath(source_path, root_path)} -> {os.path.basename(dest_path)}"
                )
                moved_count += 1
            except Exception as e:
                print(f"Erro ao mover {filename}: {e}")

    # Remover diretórios vazios
    for dirpath, dirnames, filenames in os.walk(root_path, topdown=False):
        if dirpath == root_path:
            continue

        try:
            if not os.listdir(dirpath):
                os.rmdir(dirpath)
                print(
                    f"Removido diretório vazio: {os.path.relpath(dirpath, root_path)}"
                )
        except Exception as e:
            print(f"Erro ao remover diretório {dirpath}: {e}")

    print(f"\nOperação concluída:")
    print(f"  Arquivos movidos: {moved_count}")
    if conflict_count > 0:
        print(f"  Conflitos resolvidos: {conflict_count}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Uso: python move.py <diretório>")
        sys.exit(1)

    root_folder = sys.argv[1]
    move_files_to_root(root_folder)
